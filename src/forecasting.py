"""Model-agnostic forecasters shared by the offline backtest, the API and the demo.

The same `Forecaster.predict()` call produces the numbers in the MLflow
backtest metrics and the numbers the API returns, so evaluation and serving
cannot silently diverge (training-serving skew).

Conventions
-----------
history : rows with columns HISTORY_COLS, strictly before `origin`
origin  : first date to forecast
planned : optional known-in-advance covariates (price, promotion_flag) for the
          forecast dates; defaults to recent regular price and no promotion.
Output  : DataFrame [sku_id, store_id, date, step, yhat] with step 1..horizon
"""

from __future__ import annotations

import io
import pickle
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features import MIN_HISTORY, MIN_LAG, FeatureStore, feature_matrix, from_target

KEYS = ["sku_id", "store_id"]
HISTORY_COLS = ["date", "sku_id", "store_id", "demand", "price", "promotion_flag"]
CONTEXT_DAYS = MIN_HISTORY + 35  # generous margin over the feature warm-up


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def future_frame(
    history: pd.DataFrame,
    origin: pd.Timestamp,
    horizon: int,
    planned: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rows to forecast for every series in history, with covariates filled in."""
    origin = pd.Timestamp(origin)
    recent = history[history["date"] >= origin - pd.Timedelta(days=28)]
    regular = recent[recent["promotion_flag"] == 0]
    base_price = regular.groupby(KEYS)["price"].median()
    fallback_price = history.groupby(KEYS)["price"].median()

    dates = pd.date_range(origin, periods=horizon, freq="D")
    series = history[KEYS].drop_duplicates()
    fut = series.merge(pd.DataFrame({"date": dates}), how="cross")
    fut["step"] = (fut["date"] - origin).dt.days + 1
    idx = pd.MultiIndex.from_frame(fut[KEYS])
    fut["price"] = base_price.reindex(idx).fillna(fallback_price.reindex(idx)).to_numpy()
    fut["promotion_flag"] = 0

    if planned is not None and not planned.empty:
        p = planned[[*KEYS, "date", "price", "promotion_flag"]].copy()
        p["date"] = pd.to_datetime(p["date"])
        fut = fut.merge(p, on=[*KEYS, "date"], how="left", suffixes=("", "_planned"))
        fut["price"] = fut["price_planned"].fillna(fut["price"])
        fut["promotion_flag"] = fut["promotion_flag_planned"].fillna(fut["promotion_flag"])
        fut = fut.drop(columns=["price_planned", "promotion_flag_planned"])
    fut["promotion_flag"] = fut["promotion_flag"].astype(int)
    fut["demand"] = np.nan
    return fut


def _as_of(history: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    h = history[pd.to_datetime(history["date"]) < pd.Timestamp(origin)].copy()
    h["date"] = pd.to_datetime(h["date"])
    return h


def inference_features(fs: FeatureStore, history: pd.DataFrame, origin, horizon: int,
                       planned: pd.DataFrame | None = None) -> pd.DataFrame:
    """Observed-input feature rows for the first MIN_LAG forecast days.

    Model-agnostic: used to log what the model "saw" for drift monitoring even
    when the champion is Prophet or the LSTM.
    """
    origin = pd.Timestamp(origin)
    hist = _as_of(history, origin)
    ctx = hist.groupby(KEYS, sort=False).tail(CONTEXT_DAYS)
    fut = future_frame(hist, origin, min(horizon, MIN_LAG), planned)
    frame = pd.concat([ctx[HISTORY_COLS], fut[HISTORY_COLS]], ignore_index=True)
    feats = fs.transform(frame)
    return feats[feats["date"] >= origin]


# ---------------------------------------------------------------------------
# Conformal prediction intervals
# ---------------------------------------------------------------------------

@dataclass
class ConformalIntervals:
    """Split-conformal intervals on log1p residuals, calibrated per horizon step.

    Working in log space makes the interval width scale with the level of
    demand (a 50-unit SKU and a 1,000-unit SKU get proportional bands), and
    calibrating per step lets the band widen with the forecast horizon.
    """

    coverage: float = 0.9
    q_by_step: dict[int, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, residuals: pd.DataFrame, coverage: float = 0.9) -> ConformalIntervals:
        """residuals: DataFrame [step, y, yhat]."""
        r = residuals.dropna(subset=["y", "yhat"]).copy()
        r["score"] = np.abs(np.log1p(r["y"].clip(lower=0)) - np.log1p(r["yhat"].clip(lower=0)))
        q = {}
        for step, g in r.groupby("step"):
            n = len(g)
            level = min(1.0, np.ceil((n + 1) * coverage) / n)
            q[int(step)] = float(np.quantile(g["score"], level, method="higher"))
        return cls(coverage=coverage, q_by_step=q)

    def q(self, step: int) -> float:
        if not self.q_by_step:
            return 0.0
        if step in self.q_by_step:
            return self.q_by_step[step]
        # Beyond the calibrated horizon: grow with sqrt of horizon (random-walk heuristic)
        last = max(self.q_by_step)
        return self.q_by_step[last] * float(np.sqrt(step / last))

    def apply(self, preds: pd.DataFrame) -> pd.DataFrame:
        out = preds.copy()
        q = out["step"].map(self.q).to_numpy()
        log_yhat = np.log1p(out["yhat"].clip(lower=0).to_numpy())
        out["lower"] = np.expm1(log_yhat - q).clip(min=0)
        out["upper"] = np.expm1(log_yhat + q)
        return out

    def coverage_of(self, residuals: pd.DataFrame) -> float:
        b = self.apply(residuals)
        inside = (b["y"] >= b["lower"]) & (b["y"] <= b["upper"])
        return float(inside.mean())

    def to_dict(self) -> dict:
        return {"coverage": self.coverage, "q_by_step": {str(k): v for k, v in self.q_by_step.items()}}

    @classmethod
    def from_dict(cls, d: dict | None) -> ConformalIntervals:
        if not d:
            return cls()
        return cls(coverage=d["coverage"], q_by_step={int(k): v for k, v in d["q_by_step"].items()})


# ---------------------------------------------------------------------------
# Forecasters
# ---------------------------------------------------------------------------

class Forecaster:
    model_type = "base"

    def predict(self, history: pd.DataFrame, origin, horizon: int,
                planned: pd.DataFrame | None = None) -> pd.DataFrame:
        raise NotImplementedError


class GBMForecaster(Forecaster):
    """XGBoost / LightGBM on FeatureStore features, predicting log demand relative to the 28-day level.

    Up to MIN_LAG (7) steps ahead every feature is observed, so the forecast is
    direct. Longer horizons are filled in 7-day blocks, each block feeding its
    predictions into the next block's lag features.
    """

    def __init__(self, model, feature_store: FeatureStore, model_type: str) -> None:
        self.model = model
        self.fs = feature_store
        self.model_type = model_type

    def predict(self, history, origin, horizon, planned=None) -> pd.DataFrame:
        origin = pd.Timestamp(origin)
        hist = _as_of(history, origin)
        ctx = hist.groupby(KEYS, sort=False).tail(CONTEXT_DAYS)
        fut = future_frame(hist, origin, horizon, planned)
        frame = pd.concat([ctx[HISTORY_COLS], fut[HISTORY_COLS]], ignore_index=True)
        frame = frame.set_index([*KEYS, "date"]).sort_index()

        results = []
        for block_start in range(0, horizon, MIN_LAG):
            lo = origin + pd.Timedelta(days=block_start)
            hi = origin + pd.Timedelta(days=min(block_start + MIN_LAG, horizon) - 1)
            feats = self.fs.transform(frame.reset_index())
            rows = feats[(feats["date"] >= lo) & (feats["date"] <= hi)]
            if rows.empty:
                break
            yhat = from_target(self.model.predict(feature_matrix(rows)), rows)
            block = rows[[*KEYS, "date"]].copy()
            block["yhat"] = yhat
            results.append(block)
            frame.loc[pd.MultiIndex.from_frame(block[[*KEYS, "date"]]), "demand"] = yhat

        if not results:
            return pd.DataFrame(columns=[*KEYS, "date", "step", "yhat"])
        out = pd.concat(results, ignore_index=True)
        out["step"] = (out["date"] - origin).dt.days + 1
        return out[[*KEYS, "date", "step", "yhat"]]


class ProphetBundle:
    """{(sku_id, store_id): Prophet} container. Pickled into the MLflow artifact."""

    def __init__(self, models: dict) -> None:
        self.models = models


class ProphetForecaster(Forecaster):
    """One Prophet model per series with retail events as holidays and promotion as regressor."""

    model_type = "prophet"

    def __init__(self, models: dict) -> None:
        self.models = models

    def predict(self, history, origin, horizon, planned=None) -> pd.DataFrame:
        origin = pd.Timestamp(origin)
        hist = _as_of(history, origin)
        fut = future_frame(hist, origin, horizon, planned)
        rows = []
        for (sku, store), g in fut.groupby(KEYS, sort=False):
            m = self.models.get((sku, store))
            if m is None:
                continue
            inp = pd.DataFrame({"ds": g["date"].values,
                                "promotion_flag": g["promotion_flag"].values})
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                fc = m.predict(inp)
            part = g[[*KEYS, "date", "step"]].copy()
            part["yhat"] = np.clip(fc["yhat"].to_numpy(), 0, None)
            rows.append(part)
        if not rows:
            return pd.DataFrame(columns=[*KEYS, "date", "step", "yhat"])
        return pd.concat(rows, ignore_index=True)


class LSTMForecaster(Forecaster):
    """Univariate seq2vec LSTM over the last 28 days, 7 days per pass."""

    model_type = "lstm"

    def __init__(self, model, seq_len: int = 28, block: int = 7) -> None:
        self.model = model.eval()
        self.seq_len = seq_len
        self.block = block

    def predict(self, history, origin, horizon, planned=None) -> pd.DataFrame:
        import torch

        origin = pd.Timestamp(origin)
        hist = _as_of(history, origin).sort_values("date")
        groups = [(k, g["demand"].to_numpy(dtype=np.float32)[-self.seq_len:])
                  for k, g in hist.groupby(KEYS, sort=False)]
        groups = [(k, v) for k, v in groups if len(v) == self.seq_len]
        if not groups:
            return pd.DataFrame(columns=[*KEYS, "date", "step", "yhat"])

        ctx = np.log1p(np.stack([v for _, v in groups]))
        preds = []
        while sum(p.shape[1] for p in preds) < horizon:
            with torch.no_grad():
                out = self.model(torch.tensor(ctx).unsqueeze(-1)).cpu().numpy()
            preds.append(out)
            ctx = np.concatenate([ctx[:, out.shape[1]:], out], axis=1)
        yhat = np.expm1(np.concatenate(preds, axis=1)[:, :horizon]).clip(min=0)

        dates = pd.date_range(origin, periods=horizon, freq="D")
        rows = [
            {"sku_id": k[0], "store_id": k[1], "date": d, "step": i + 1, "yhat": float(yhat[j, i])}
            for j, (k, _) in enumerate(groups)
            for i, d in enumerate(dates)
        ]
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Loading a registered model (used by the API and the monitor)
# ---------------------------------------------------------------------------

@dataclass
class LoadedModel:
    forecaster: Forecaster
    version: str
    model_type: str
    run_id: str
    metrics: dict
    intervals: ConformalIntervals
    feature_store: FeatureStore | None
    train_end: str | None = None


def load_registered(registry_name: str, alias: str) -> LoadedModel:
    """Load `models:/<registry_name>@<alias>` plus its forecast_config.json artifact."""
    import json

    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    mv = client.get_model_version_by_alias(registry_name, alias)
    run = client.get_run(mv.run_id)
    model_type = mv.tags.get("model_type") or run.data.params.get("model_type", "unknown")
    cfg_path = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path="forecast_config.json"
    )
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    fs = FeatureStore.from_state(cfg["feature_state"]) if cfg.get("feature_state") else None
    uri = f"models:/{registry_name}@{alias}"

    if model_type == "xgboost":
        import mlflow.xgboost
        forecaster: Forecaster = GBMForecaster(mlflow.xgboost.load_model(uri), fs, "xgboost")
    elif model_type == "lightgbm":
        import mlflow.lightgbm
        forecaster = GBMForecaster(mlflow.lightgbm.load_model(uri), fs, "lightgbm")
    elif model_type == "lstm":
        import mlflow.pytorch

        from src.lstm_model import DemandLSTM  # noqa: F401  (needed for unpickling)
        forecaster = LSTMForecaster(mlflow.pytorch.load_model(uri, map_location="cpu"))
    elif model_type == "prophet":
        path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="prophet_models.pkl")
        with open(path, "rb") as fh:
            forecaster = ProphetForecaster(pickle.load(fh).models)
    else:
        raise ValueError(f"Unknown model_type {model_type!r}")

    return LoadedModel(
        forecaster=forecaster,
        version=str(mv.version),
        model_type=model_type,
        run_id=mv.run_id,
        metrics=dict(run.data.metrics),
        intervals=ConformalIntervals.from_dict(cfg.get("conformal")),
        feature_store=fs,
        train_end=mv.tags.get("train_end") or cfg.get("train_end"),
    )
