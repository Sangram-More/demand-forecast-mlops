"""Train Prophet, XGBoost, LightGBM and LSTM forecasters, compare them with a
rolling-origin backtest, and register the winner in the MLflow Model Registry.

Evaluation protocol
-------------------
* The last HOLDOUT_WEEKS weeks are a holdout. Models are fitted on data before it.
* Forecast origins are placed every 7 days through the holdout. At every origin
  each model forecasts the next 7 days using only data observed before that
  origin (GBM/LSTM read the latest actuals through their inputs; Prophet is
  refitted per origin because it cannot otherwise see new data).
* All models are scored with the same `Forecaster.predict()` code the API uses.
* Split-conformal 90% intervals are calibrated on the first half of the origins
  and their empirical coverage is measured on the second half.
* The winner (lowest backtest MAPE) is refitted on all data and registered.
  The first model ever registered becomes `champion`; later ones get the
  `challenger` alias and are judged by src/promote.py.

Usage: python src/train.py [--fast] [--models xgboost,lightgbm] [--output-run-id FILE]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from contextlib import redirect_stderr, redirect_stdout  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.calendar_utils import retail_events  # noqa: E402
from src.features import (  # noqa: E402
    DRIFT_MONITORED_COLS,
    FEATURE_COLS,
    FeatureStore,
    feature_matrix,
    from_target,
    to_target,
)
from src.features import MIN_LAG as HORIZON  # noqa: E402  (direct 7-day horizon)
from src.forecasting import (  # noqa: E402
    KEYS,
    ConformalIntervals,
    Forecaster,
    GBMForecaster,
    LSTMForecaster,
    ProphetBundle,
    ProphetForecaster,
)

SEQ_LEN = 28  # LSTM input window (days). torch is imported only when the LSTM trains,
              # which keeps the fast GBM path within small-instance memory limits.

for _name in ("mlflow", "prophet", "cmdstanpy", "optuna", "lightgbm"):
    logging.getLogger(_name).setLevel(logging.ERROR)

STORES = ["S01", "S02", "S03"]
RAW_DIR = Path("data/raw")
FEATURES_DIR = Path("data/features")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "demand-forecast")
REGISTRY_NAME = os.getenv("MODEL_REGISTRY_NAME", "demand-forecast")
HOLDOUT_WEEKS = 8
INTERVAL_COVERAGE = 0.9
ALL_MODELS = ["prophet", "xgboost", "lightgbm", "lstm"]

__all__ = ["evaluate", "_build_sequences", "main"]


@dataclass
class TrainConfig:
    models: list[str] = field(default_factory=lambda: list(ALL_MODELS))
    holdout_weeks: int = HOLDOUT_WEEKS
    optuna_trials: int = 25
    lstm_epochs: int = 20
    sku_limit: int | None = None
    n_jobs: int = -1

    @classmethod
    def fast(cls, models: list[str] | None = None) -> TrainConfig:
        return cls(models=models or ["xgboost", "lightgbm"], holdout_weeks=4,
                   optuna_trials=4, lstm_epochs=2)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_raw(sku_limit: int | None = None) -> pd.DataFrame:
    frames = []
    for store_id in STORES:
        df = pd.read_parquet(RAW_DIR / f"store_{store_id}.parquet")
        df["date"] = pd.to_datetime(df["date"])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True).sort_values([*KEYS, "date"])
    if sku_limit:
        keep = sorted(raw["sku_id"].unique())[:sku_limit]
        raw = raw[raw["sku_id"].isin(keep)]
    return raw.reset_index(drop=True)


def holdout_origins(raw: pd.DataFrame, holdout_weeks: int) -> list[pd.Timestamp]:
    max_date = raw["date"].max()
    start = max_date - pd.Timedelta(weeks=holdout_weeks) + pd.Timedelta(days=1)
    return [start + pd.Timedelta(weeks=k) for k in range(holdout_weeks)]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate(y_true, y_pred) -> dict:
    """mape (on y>0), wape, rmse, mae, bias (pred - actual)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = y_true > 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))
    denom = np.abs(y_true).sum()
    wape = float(np.abs(y_true - y_pred).sum() / denom) if denom > 0 else float("nan")
    return {
        "mape": mape,
        "wape": wape,
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "bias": float(np.mean(y_pred - y_true)),
    }


def backtest_metrics(residuals: pd.DataFrame) -> dict:
    m = evaluate(residuals["y"], residuals["yhat"])
    for step, g in residuals.groupby("step"):
        m[f"mape_h{int(step)}"] = evaluate(g["y"], g["yhat"])["mape"]
    for store, g in residuals.groupby("store_id"):
        m[f"mape_{store}"] = evaluate(g["y"], g["yhat"])["mape"]
    return m


# ---------------------------------------------------------------------------
# Rolling-origin backtest
# ---------------------------------------------------------------------------

def backtest(
    forecaster_for_origin,
    raw: pd.DataFrame,
    origins: list[pd.Timestamp],
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """Run forecaster_for_origin(origin) -> Forecaster at every origin.

    Planned covariates (price, promotion) for the forecast window are taken
    from the data, i.e. promotions are treated as known in advance.
    Returns residual rows [sku_id, store_id, date, step, origin, y, yhat].
    """
    parts = []
    for origin in origins:
        fc: Forecaster = forecaster_for_origin(origin)
        window = raw[(raw["date"] >= origin) & (raw["date"] < origin + pd.Timedelta(days=horizon))]
        preds = fc.predict(raw, origin, horizon, planned=window)
        merged = preds.merge(
            window[[*KEYS, "date", "demand"]].rename(columns={"demand": "y"}),
            on=[*KEYS, "date"], how="inner",
        )
        merged["origin"] = origin
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Gradient boosting (XGBoost + LightGBM)
# ---------------------------------------------------------------------------

def _gbm_split(feat: pd.DataFrame, val_weeks: int = 8):
    cut = feat["date"].max() - pd.Timedelta(weeks=val_weeks)
    tr, va = feat[feat["date"] <= cut], feat[feat["date"] > cut]
    return feature_matrix(tr), to_target(tr), feature_matrix(va), to_target(va), va


def train_xgboost(feat_train: pd.DataFrame, params: dict | None = None):
    import xgboost as xgb

    params = params or {}
    X_tr, y_tr, X_va, y_va, _ = _gbm_split(feat_train)
    model = xgb.XGBRegressor(
        n_estimators=params.get("n_estimators", 1500),
        max_depth=params.get("max_depth", 7),
        learning_rate=params.get("learning_rate", 0.05),
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        early_stopping_rounds=50, eval_metric="mae", random_state=42,
        verbosity=0, n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    best = int(model.best_iteration) + 1
    return model, {"max_depth": 7, "learning_rate": 0.05, "best_iteration": best}


def refit_xgboost(feat_all: pd.DataFrame, info: dict):
    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=max(50, int(info["best_iteration"] * 1.1)),
        max_depth=info["max_depth"], learning_rate=info["learning_rate"],
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        random_state=42, verbosity=0, n_jobs=-1,
    )
    model.fit(feature_matrix(feat_all), to_target(feat_all))
    return model


def train_lightgbm(feat_train: pd.DataFrame, n_trials: int):
    """LightGBM tuned with Optuna (TPE) on a time-ordered validation window."""
    import lightgbm as lgb
    import optuna

    X_tr, y_tr, X_va, y_va, va = _gbm_split(feat_train)

    def make(params: dict) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(n_estimators=3000, random_state=42, verbose=-1, n_jobs=-1, **params)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        m = make(params)
        m.fit(X_tr, y_tr, eval_X=(X_va,), eval_y=(y_va,), eval_metric="l1",
              callbacks=[lgb.early_stopping(50, verbose=False)])
        trial.set_user_attr("best_iteration", int(m.best_iteration_ or 3000))
        return evaluate(va["demand"], from_target(m.predict(X_va), va))["mape"]

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params, bagging_freq=1)
    best_iter = study.best_trial.user_attrs["best_iteration"]
    print(f"  Optuna: {n_trials} trials, best val MAPE={study.best_value:.4f}  {best}")

    model = lgb.LGBMRegressor(n_estimators=best_iter, random_state=42, verbose=-1, n_jobs=-1, **best)
    model.fit(np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]))
    return model, {**best, "best_iteration": best_iter, "optuna_trials": n_trials,
                   "optuna_best_val_mape": study.best_value}


def refit_lightgbm(feat_all: pd.DataFrame, info: dict):
    import lightgbm as lgb

    params = {k: info[k] for k in ("learning_rate", "num_leaves", "min_child_samples",
                                   "feature_fraction", "bagging_fraction", "bagging_freq",
                                   "lambda_l2")}
    model = lgb.LGBMRegressor(n_estimators=max(50, int(info["best_iteration"] * 1.1)),
                              random_state=42, verbose=-1, n_jobs=-1, **params)
    model.fit(feature_matrix(feat_all), to_target(feat_all))
    return model


# ---------------------------------------------------------------------------
# Prophet
# ---------------------------------------------------------------------------

def _prophet_holidays(raw: pd.DataFrame) -> pd.DataFrame:
    ev = retail_events(raw["date"].dt.year.min(), raw["date"].dt.year.max() + 1)
    return ev.rename(columns={"date": "ds", "event": "holiday"})


def _fit_one_prophet(key, grp: pd.DataFrame, holidays_df: pd.DataFrame):
    from prophet import Prophet

    logging.getLogger("cmdstanpy").disabled = True
    logging.getLogger("prophet").disabled = True
    df = grp.rename(columns={"date": "ds", "demand": "y"})[["ds", "y", "promotion_flag"]]
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                seasonality_mode="multiplicative", holidays=holidays_df)
    m.add_regressor("promotion_flag", mode="multiplicative")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        m.fit(df)
    return key, m


def fit_prophet(train: pd.DataFrame, holidays_df: pd.DataFrame, n_jobs: int = -1) -> dict:
    from joblib import Parallel, delayed

    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_one_prophet)(k, g, holidays_df) for k, g in train.groupby(KEYS)
    )
    return dict(results)


# ---------------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------------

def _build_sequences(demand_df: pd.DataFrame, seq_len: int, horizon: int):
    """Sliding-window (X, y) arrays of log1p demand per series."""
    seqs, targets = [], []
    for _, grp in demand_df.groupby(KEYS):
        vals = np.log1p(grp.sort_values("date")["demand"].to_numpy(dtype=np.float32))
        if len(vals) < seq_len + horizon:
            continue
        for i in range(len(vals) - seq_len - horizon + 1):
            seqs.append(vals[i:i + seq_len])
            targets.append(vals[i + seq_len:i + seq_len + horizon])
    return np.array(seqs, dtype=np.float32), np.array(targets, dtype=np.float32)


def train_lstm(train: pd.DataFrame, epochs: int, batch_size: int = 256):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from src.lstm_model import DemandLSTM

    torch.manual_seed(42)
    seqs, targets = _build_sequences(train, SEQ_LEN, HORIZON)
    loader = DataLoader(TensorDataset(torch.tensor(seqs).unsqueeze(-1), torch.tensor(targets)),
                        batch_size=batch_size, shuffle=True)
    model = DemandLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item()
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(f"  LSTM epoch {epoch + 1:2d}/{epochs}  loss={total / len(loader):.4f}")
    return model.eval()


# ---------------------------------------------------------------------------
# MLflow logging
# ---------------------------------------------------------------------------

def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


def _data_hash(raw: pd.DataFrame) -> str:
    return str(pd.util.hash_pandas_object(raw[["date", *KEYS, "demand"]], index=False).sum())[-12:]


def _backtest_plot(residuals: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    agg = residuals.groupby("date")[["y", "yhat"]].sum()
    axes[0].plot(agg.index, agg["y"], label="actual", color="#222")
    axes[0].plot(agg.index, agg["yhat"], label="forecast", color="#2a7de1")
    axes[0].set_title(f"{title}: total daily demand, holdout")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=30)
    by_step = residuals.groupby("step").apply(
        lambda g: evaluate(g["y"], g["yhat"])["mape"], include_groups=False)
    axes[1].bar(by_step.index, by_step.values * 100, color="#2a7de1")
    axes[1].set_title("MAPE by horizon step (%)")
    axes[1].set_xlabel("days ahead")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@dataclass
class Candidate:
    model_type: str
    residuals: pd.DataFrame
    metrics: dict
    intervals: ConformalIntervals
    params: dict
    run_id: str = ""


def _calibrate(residuals: pd.DataFrame, origins: list[pd.Timestamp]):
    """Calibrate on the first half of origins, measure coverage on the second half,
    then recalibrate on everything for serving."""
    half = origins[: max(1, len(origins) // 2)]
    cal = residuals[residuals["origin"].isin(half)]
    test = residuals[~residuals["origin"].isin(half)]
    coverage = float("nan")
    if not test.empty:
        coverage = ConformalIntervals.fit(cal, INTERVAL_COVERAGE).coverage_of(test)
    return ConformalIntervals.fit(residuals, INTERVAL_COVERAGE), coverage


def _write_config(tmp: Path, model_type: str, fs: FeatureStore | None,
                  intervals: ConformalIntervals, extra: dict) -> Path:
    cfg = {
        "model_type": model_type,
        "feature_state": fs.to_state() if fs else None,
        "drift_monitored_cols": DRIFT_MONITORED_COLS,
        "conformal": intervals.to_dict(),
        "horizon": HORIZON,
        **extra,
    }
    p = tmp / "forecast_config.json"
    p.write_text(json.dumps(cfg, indent=2, default=str))
    return p


def log_candidate(cand: Candidate, raw_meta: dict, tags: dict | None = None,
                  model_obj=None, fs: FeatureStore | None = None, run_name: str | None = None) -> str:
    """Log one model run (params, backtest metrics, plots, config, model artifact)."""
    import mlflow

    with mlflow.start_run(run_name=run_name or f"{cand.model_type}_{datetime.now():%Y%m%d_%H%M%S}") as run:
        mlflow.log_params({"model_type": cand.model_type, **raw_meta,
                           **{k: v for k, v in cand.params.items() if not isinstance(v, (dict, list))}})
        mlflow.log_metrics({k: v for k, v in cand.metrics.items() if np.isfinite(v)})
        mlflow.set_tags({"model_type": cand.model_type, "git_commit": _git_hash(), **(tags or {})})
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            res_path = tmp / "backtest_residuals.parquet"
            cand.residuals.to_parquet(res_path, index=False)
            mlflow.log_artifact(str(res_path))
            plot = tmp / "backtest.png"
            _backtest_plot(cand.residuals, plot, cand.model_type)
            mlflow.log_artifact(str(plot))
            mlflow.log_artifact(str(_write_config(tmp, cand.model_type, fs, cand.intervals,
                                                  {"train_end": raw_meta.get("train_end")})))
            if model_obj is not None:
                _log_model(cand.model_type, model_obj, tmp)
        return run.info.run_id


def _log_model(model_type: str, model_obj, tmp: Path) -> None:
    """Log the model with explicit pip requirements.

    Without them MLflow infers requirements by loading the model in a child
    Python process, which roughly doubles peak memory during retraining and
    gets small containers (e.g. a 512 MB free instance) killed.
    """
    import mlflow

    if model_type == "xgboost":
        import mlflow.xgboost
        mlflow.xgboost.log_model(model_obj, name="model",
                                 pip_requirements=mlflow.xgboost.get_default_pip_requirements())
    elif model_type == "lightgbm":
        import mlflow.lightgbm
        mlflow.lightgbm.log_model(model_obj, name="model",
                                  pip_requirements=mlflow.lightgbm.get_default_pip_requirements())
    elif model_type == "lstm":
        import mlflow.pytorch
        mlflow.pytorch.log_model(model_obj, name="model",
                                 pip_requirements=mlflow.pytorch.get_default_pip_requirements())
    elif model_type == "prophet":
        pkl = tmp / "prophet_models.pkl"
        with open(pkl, "wb") as fh:
            pickle.dump(ProphetBundle(model_obj), fh)
        mlflow.log_artifact(str(pkl))
        import prophet
        mlflow.pyfunc.log_model(name="model", python_model=_ProphetPyfunc(),
                                artifacts={"prophet_models": str(pkl)},
                                pip_requirements=[f"prophet=={prophet.__version__}", "pandas"])


try:
    import mlflow.pyfunc as _pyfunc

    class _ProphetPyfunc(_pyfunc.PythonModel):
        """pyfunc view of the Prophet bundle: input [sku_id, store_id, ds, promotion_flag]."""

        def load_context(self, context):
            with open(context.artifacts["prophet_models"], "rb") as fh:
                self._models = pickle.load(fh).models

        def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
            out = []
            for (sku, store), g in model_input.groupby(KEYS, sort=False):
                m = self._models.get((sku, store))
                if m is None:
                    continue
                inp = g[["ds"]].assign(promotion_flag=g.get("promotion_flag", 0))
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    fc = m.predict(inp)
                out.append(pd.DataFrame({"sku_id": sku, "store_id": store,
                                         "ds": fc["ds"], "yhat": fc["yhat"].clip(lower=0)}))
            return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
except ImportError:  # pragma: no cover
    _ProphetPyfunc = None


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register(run_id: str, model_type: str, metrics: dict, train_end: str,
             force_champion: bool = False) -> tuple[str, str]:
    """Register runs:/<run_id>/model. Returns (version, alias_set)."""
    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    mv = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=REGISTRY_NAME)
    for k, v in {"model_type": model_type, "mape": f"{metrics['mape']:.4f}",
                 "train_end": train_end, "git_commit": _git_hash()}.items():
        client.set_model_version_tag(REGISTRY_NAME, mv.version, k, v)

    try:
        client.get_model_version_by_alias(REGISTRY_NAME, "champion")
        has_champion = True
    except Exception:
        has_champion = False

    alias = "champion" if (force_champion or not has_champion) else "challenger"
    client.set_registered_model_alias(REGISTRY_NAME, alias, mv.version)
    if alias == "champion":
        client.set_model_version_tag(REGISTRY_NAME, mv.version, "promoted_at",
                                     datetime.now(tz=UTC).isoformat())
    print(f"Registered {REGISTRY_NAME} v{mv.version} ({model_type}) with alias '{alias}'")
    return str(mv.version), alias


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_training(cfg: TrainConfig, force_champion: bool = False) -> dict:
    import mlflow

    mlflow.set_experiment(EXPERIMENT_NAME)
    t_start = time.time()
    raw = load_raw(cfg.sku_limit)
    origins = holdout_origins(raw, cfg.holdout_weeks)
    holdout_start = origins[0]
    train = raw[raw["date"] < holdout_start]
    print(f"Data: {len(raw):,} rows, {raw['date'].min().date()} -> {raw['date'].max().date()}")
    print(f"Backtest: {len(origins)} weekly origins from {holdout_start.date()}, horizon {HORIZON}d")

    fs = FeatureStore()
    fs.fit(raw)  # entity vocabulary only; no target statistics are learned
    feat_all = fs.transform(raw)
    feat_train = feat_all[feat_all["date"] < holdout_start]

    # Drift reference (training-period features) + empirically calibrated PSI threshold
    from monitoring.drift import calibrate_threshold

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    reference = feat_train[["date", "store_id", *DRIFT_MONITORED_COLS]].reset_index(drop=True)
    reference.to_parquet(FEATURES_DIR / "reference_distribution.parquet", index=False)
    calibration = calibrate_threshold(reference, DRIFT_MONITORED_COLS)
    (FEATURES_DIR / "drift_calibration.json").write_text(json.dumps(calibration, indent=2))
    print(f"Drift threshold: PSI > {calibration['threshold']:.2f} "
          f"(p{calibration['quantile'] * 100:.0f} of {calibration['n_windows']} historical windows)")

    raw_meta = {
        "data_rows": len(raw), "data_hash": _data_hash(raw),
        "train_end": str((holdout_start - pd.Timedelta(days=1)).date()),
        "holdout_start": str(holdout_start.date()), "n_origins": len(origins),
        "horizon": HORIZON, "n_features": len(FEATURE_COLS),
        "drift_psi_threshold": round(calibration["threshold"], 4),
    }
    candidates: dict[str, Candidate] = {}
    fitted: dict[str, tuple] = {}

    def finish(mtype: str, residuals: pd.DataFrame, params: dict) -> None:
        intervals, cov = _calibrate(residuals, origins)
        metrics = backtest_metrics(residuals)
        metrics["interval_coverage_90"] = cov
        candidates[mtype] = Candidate(mtype, residuals, metrics, intervals, params)
        print(f"  => {mtype:<8} backtest MAPE={metrics['mape']:.4f}  WAPE={metrics['wape']:.4f}  "
              f"90% interval coverage={cov:.1%}")

    if "xgboost" in cfg.models:
        print("\n=== XGBoost ===")
        model, info = train_xgboost(feat_train)
        fc = GBMForecaster(model, fs, "xgboost")
        finish("xgboost", backtest(lambda o: fc, raw, origins), info)
        fitted["xgboost"] = (model, info)

    if "lightgbm" in cfg.models:
        print("\n=== LightGBM + Optuna ===")
        model, info = train_lightgbm(feat_train, cfg.optuna_trials)
        fc = GBMForecaster(model, fs, "lightgbm")
        finish("lightgbm", backtest(lambda o: fc, raw, origins), info)
        fitted["lightgbm"] = (model, info)

    if "lstm" in cfg.models:
        print("\n=== LSTM ===")
        model = train_lstm(train, cfg.lstm_epochs)
        fc = LSTMForecaster(model)
        info = {"seq_len": SEQ_LEN, "hidden_size": 64, "num_layers": 2, "epochs": cfg.lstm_epochs}
        finish("lstm", backtest(lambda o: fc, raw, origins), info)
        fitted["lstm"] = (model, info)

    if "prophet" in cfg.models:
        print(f"\n=== Prophet (refit at each of {len(origins)} origins, parallel) ===")
        hol = _prophet_holidays(raw)
        cache: dict = {}

        def prophet_at(origin):
            cache["models"] = fit_prophet(raw[raw["date"] < origin], hol, cfg.n_jobs)
            return ProphetForecaster(cache["models"])

        finish("prophet", backtest(prophet_at, raw, origins), {"seasonality_mode": "multiplicative",
                                                               "holidays": "retail_events"})
        fitted["prophet"] = (None, {})

    # Log every candidate (backtest model, no artifact needed except for comparison)
    print("\n--- Backtest leaderboard ---")
    for mtype, cand in sorted(candidates.items(), key=lambda kv: kv[1].metrics["mape"]):
        cand.run_id = log_candidate(cand, raw_meta, tags={"stage": "backtest"})
        print(f"  {mtype:<9} MAPE={cand.metrics['mape']:.4f}  WAPE={cand.metrics['wape']:.4f}  "
              f"bias={cand.metrics['bias']:+.2f}  cov90={cand.metrics['interval_coverage_90']:.1%}")

    best = min(candidates.values(), key=lambda c: c.metrics["mape"])
    print(f"\nWinner: {best.model_type}. Refitting on all data up to {raw['date'].max().date()} ...")

    model_obj, info = fitted[best.model_type]
    if best.model_type == "xgboost":
        final = refit_xgboost(feat_all, info)
    elif best.model_type == "lightgbm":
        final = refit_lightgbm(feat_all, info)
    elif best.model_type == "lstm":
        final = train_lstm(raw, cfg.lstm_epochs)
    else:
        final = fit_prophet(raw, _prophet_holidays(raw), cfg.n_jobs)

    final_meta = {**raw_meta, "train_end": str(raw["date"].max().date())}
    final_run = log_candidate(
        best, final_meta, model_obj=final,
        fs=fs if best.model_type in ("xgboost", "lightgbm") else None,
        tags={"stage": "production_candidate", "backtest_run_id": best.run_id},
        run_name=f"{best.model_type}_final_{datetime.now():%Y%m%d_%H%M%S}",
    )
    version, alias = register(final_run, best.model_type, best.metrics,
                              final_meta["train_end"], force_champion)
    print(f"Done in {time.time() - t_start:.0f}s")
    return {"run_id": final_run, "version": version, "alias": alias,
            "model_type": best.model_type, "metrics": best.metrics,
            "leaderboard": {k: v.metrics for k, v in candidates.items()}}


def main(argv: list[str] | None = None) -> dict:
    import mlflow

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true", help="Quick run for CI / demo (GBMs, fewer trials)")
    parser.add_argument("--models", help=f"Comma-separated subset of {ALL_MODELS}")
    parser.add_argument("--sku-limit", type=int, help="Use only the first N SKUs (smoke tests)")
    parser.add_argument("--optuna-trials", type=int)
    parser.add_argument("--force-champion", action="store_true",
                        help="Set the champion alias directly (skip champion/challenger)")
    parser.add_argument("--output-run-id", metavar="FILE",
                        help="Write the registered run ID to FILE (for CI pipelines)")
    args = parser.parse_args(argv)

    models = args.models.split(",") if args.models else None
    cfg = TrainConfig.fast(models) if args.fast else TrainConfig(models=models or list(ALL_MODELS))
    if args.sku_limit:
        cfg.sku_limit = args.sku_limit
    if args.optuna_trials:
        cfg.optuna_trials = args.optuna_trials

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    result = run_training(cfg, force_champion=args.force_champion)
    if args.output_run_id:
        p = Path(args.output_run_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(result["run_id"])
    return result


if __name__ == "__main__":
    main()
