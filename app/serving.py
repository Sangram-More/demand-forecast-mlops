"""Serving core, independent of FastAPI so the API, the demo and tests share it.

Responsibilities
* Load champion (and optional shadow challenger) from the MLflow registry and
  hot-swap them when the alias moves.
* Keep demand history in memory and refresh it when new actuals land.
* Turn a request into a forecast with conformal intervals, using the same
  Forecaster classes the offline backtest used.
* Log every forecast and the inputs it was based on for monitoring.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from app.schemas import ForecastPoint, ModelSummary, PredictRequest, PredictResponse
from monitoring import metrics as M
from monitoring.prediction_store import init_db, log_forecasts
from src.features import DRIFT_MONITORED_COLS, FeatureStore
from src.forecasting import KEYS, LoadedModel, inference_features, load_registered

log = logging.getLogger("serving")

REGISTRY_NAME = os.getenv("MODEL_REGISTRY_NAME", "demand-forecast")
RAW_DIR = Path(os.getenv("RAW_DIR", "data/raw"))
CHAMPION_STATE = Path("data/champion.json")
SHADOW_ENABLED = os.getenv("SHADOW_ENABLED", "true").lower() == "true"
MAX_GAP_DAYS = 28


class RequestError(ValueError):
    """Invalid request for the available data (mapped to HTTP 422)."""


@dataclass
class Prediction:
    response: PredictResponse
    points: pd.DataFrame
    features: pd.DataFrame | None


def summarize(m: LoadedModel | None) -> ModelSummary | None:
    if m is None:
        return None
    return ModelSummary(
        version=m.version, model_type=m.model_type, run_id=m.run_id,
        backtest_mape=m.metrics.get("mape"), backtest_wape=m.metrics.get("wape"),
        interval_coverage_90=m.metrics.get("interval_coverage_90"),
        mape_by_horizon={k.replace("mape_", ""): v for k, v in m.metrics.items()
                         if k.startswith("mape_h")},
    )


class ServingState:
    def __init__(self, raw_dir: Path = RAW_DIR, registry: str = REGISTRY_NAME,
                 shadow: bool = SHADOW_ENABLED) -> None:
        self.raw_dir = raw_dir
        self.registry = registry
        self.shadow_enabled = shadow
        self.champion: LoadedModel | None = None
        self.challenger: LoadedModel | None = None
        self.history: pd.DataFrame | None = None
        self._series: dict[tuple[str, str], pd.DataFrame] = {}
        self._raw_mtime = 0.0
        self.monitor_fs: FeatureStore | None = None
        self.started = datetime.now(tz=UTC)
        self._lock = threading.RLock()

    # ── Data ─────────────────────────────────────────────────────────────────
    def refresh_history(self, force: bool = False) -> bool:
        files = sorted(self.raw_dir.glob("store_*.parquet"))
        if not files:
            raise FileNotFoundError(f"No raw parquet files in {self.raw_dir}")
        mtime = max(f.stat().st_mtime for f in files)
        if not force and mtime == self._raw_mtime:
            return False
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values([*KEYS, "date"]).reset_index(drop=True)
        series = {k: g for k, g in df.groupby(KEYS, sort=False)}
        with self._lock:
            self.history, self._series, self._raw_mtime = df, series, mtime
            self.monitor_fs = FeatureStore().fit(df, persist=False)
        log.info("History loaded: %d rows up to %s", len(df), df["date"].max().date())
        return True

    @property
    def data_end(self) -> pd.Timestamp | None:
        return None if self.history is None else self.history["date"].max()

    # ── Models ───────────────────────────────────────────────────────────────
    def _current_version(self, alias: str) -> str | None:
        from mlflow import MlflowClient
        try:
            return str(MlflowClient().get_model_version_by_alias(self.registry, alias).version)
        except Exception:
            return None

    def refresh_models(self, force: bool = False) -> bool:
        """Reload champion/challenger only when their alias points at a new version."""
        changed = False
        champ_v = self._current_version("champion")
        if champ_v and (force or self.champion is None or self.champion.version != champ_v):
            model = load_registered(self.registry, "champion")
            with self._lock:
                self.champion = model
            self._publish_champion(model)
            changed = True
            log.info("Champion loaded: v%s (%s)", model.version, model.model_type)

        chal_v = self._current_version("challenger") if self.shadow_enabled else None
        if chal_v is None or chal_v == champ_v:
            if self.challenger is not None:
                with self._lock:
                    self.challenger = None
                changed = True
        elif force or self.challenger is None or self.challenger.version != chal_v:
            try:
                model = load_registered(self.registry, "challenger")
                with self._lock:
                    self.challenger = model
                M.model_backtest_mape.labels(role="shadow").set(model.metrics.get("mape", 0))
                changed = True
                log.info("Shadow challenger loaded: v%s (%s)", model.version, model.model_type)
            except Exception as exc:
                log.warning("Challenger not loaded: %s", exc)
        return changed

    def _publish_champion(self, m: LoadedModel) -> None:
        M.model_info.info({"version": m.version, "model_type": m.model_type, "run_id": m.run_id})
        M.model_backtest_mape.labels(role="champion").set(m.metrics.get("mape", 0))
        CHAMPION_STATE.parent.mkdir(parents=True, exist_ok=True)
        CHAMPION_STATE.write_text(json.dumps({
            "version": m.version, "model_type": m.model_type, "run_id": m.run_id,
            "backtest_mape": m.metrics.get("mape"),
            "train_end": m.train_end,
            "loaded_at": datetime.now(tz=UTC).isoformat(),
        }, indent=2))

    def start_background_refresh(self, interval: int) -> threading.Thread:
        def loop() -> None:
            while True:
                time.sleep(30 if self.champion is None else interval)
                try:
                    self.refresh_history()
                    self.refresh_models()
                except Exception as exc:
                    log.warning("Background refresh failed: %s", exc)

        t = threading.Thread(target=loop, daemon=True, name="model-refresh")
        t.start()
        return t

    def startup(self) -> None:
        init_db()
        self.refresh_history(force=True)
        try:
            self.refresh_models(force=True)
        except Exception as exc:
            log.warning("No champion at startup (%s); background refresh will retry.", exc)

    # ── Prediction ───────────────────────────────────────────────────────────
    def _planned(self, req: PredictRequest, origin: pd.Timestamp, horizon: int,
                 hist: pd.DataFrame) -> pd.DataFrame | None:
        if not req.planned_promotions and req.planned_price is None:
            return None
        dates = pd.date_range(origin, periods=horizon, freq="D")
        recent = hist[(hist["date"] >= origin - pd.Timedelta(days=28)) & (hist["promotion_flag"] == 0)]
        default_price = recent["price"].median() if len(recent) else hist["price"].median()
        price = req.planned_price or float(default_price)
        promos = {pd.Timestamp(d) for d in req.planned_promotions}
        return pd.DataFrame({
            "sku_id": req.sku_id, "store_id": req.store_id, "date": dates,
            "price": [price * (0.8 if d in promos and req.planned_price is None else 1.0) for d in dates],
            "promotion_flag": [int(d in promos) for d in dates],
        })

    def _resolve(self, req: PredictRequest, hist: pd.DataFrame | None):
        """Validate a request and return (origin, gap, total_horizon)."""
        if hist is None:
            raise RequestError(f"No history for {req.sku_id}/{req.store_id}")
        requested = pd.Timestamp(req.forecast_date)
        last = hist["date"].max()
        origin = min(requested, last + pd.Timedelta(days=1))
        gap = (requested - origin).days
        if gap > MAX_GAP_DAYS:
            raise RequestError(
                f"forecast_date is {gap} days after the last observed date "
                f"({last.date()}); at most {MAX_GAP_DAYS} days are supported.")
        if (hist["date"] < origin).sum() < 63:
            raise RequestError("Not enough history before forecast_date (need 63 days).")
        return origin, gap, gap + req.horizon_days

    def _response(self, req: PredictRequest, model: LoadedModel, preds: pd.DataFrame,
                  gap: int, latency_ms: float) -> PredictResponse:
        return PredictResponse(
            sku_id=req.sku_id, store_id=req.store_id,
            model_version=model.version, model_type=model.model_type,
            interval_coverage=model.intervals.coverage,
            forecast=[ForecastPoint(date=r.date.date(), predicted_demand=round(float(r.yhat), 2),
                                    lower_bound=round(float(r.lower), 2),
                                    upper_bound=round(float(r.upper), 2))
                      for r in preds.itertuples()],
            prediction_latency_ms=latency_ms,
        )

    def predict_many(self, reqs: list[PredictRequest], model: LoadedModel | None = None,
                     with_features: bool = True) -> list[Prediction]:
        """Forecast many series with one model call per (origin, horizon) group.

        Requests with what-if inputs are handled individually; the rest are
        vectorised, which makes /batch roughly constant-time in batch size.
        """
        t0 = time.perf_counter()
        with self._lock:
            model = model or self.champion
            series = self._series
            fs = self.monitor_fs
        if model is None:
            raise RuntimeError("Model not loaded yet")

        resolved = [(i, r, *self._resolve(r, series.get((r.sku_id, r.store_id))))
                    for i, r in enumerate(reqs)]
        groups: dict[tuple, list] = {}
        for item in resolved:
            i, r, origin, gap, horizon = item
            key = (origin, gap, horizon, i if (r.planned_promotions or r.planned_price) else None)
            groups.setdefault(key, []).append(item)

        out: list[Prediction | None] = [None] * len(reqs)
        for (origin, gap, horizon, _), items in groups.items():
            hist = pd.concat([series[(r.sku_id, r.store_id)] for _, r, *_ in items], ignore_index=True)
            planned = None
            if len(items) == 1 and (items[0][1].planned_promotions or items[0][1].planned_price):
                planned = self._planned(items[0][1], origin, horizon, hist)
            preds = model.forecaster.predict(hist, origin, horizon, planned)
            if preds.empty:
                raise RequestError("Model produced no forecast for these series")
            preds = model.intervals.apply(preds)
            requested = origin + pd.Timedelta(days=gap)
            preds = preds[preds["date"] >= requested].copy()
            preds["step"] = preds["step"] - gap
            feats = None
            if with_features and fs is not None and gap == 0:
                feats = inference_features(fs, hist, origin, horizon, planned)
            by_series = {k: g for k, g in preds.groupby(KEYS, sort=False)}
            feats_by = {k: g for k, g in feats.groupby(KEYS, sort=False)} if feats is not None else {}
            latency_ms = (time.perf_counter() - t0) * 1000
            for i, r, *_ in items:
                k = (r.sku_id, r.store_id)
                p = by_series.get(k)
                if p is None:
                    raise RequestError(f"Model produced no forecast for {r.sku_id}/{r.store_id}")
                p = p.sort_values("date")
                out[i] = Prediction(self._response(r, model, p, gap, latency_ms), p, feats_by.get(k))
        return out  # type: ignore[return-value]

    def predict(self, req: PredictRequest, model: LoadedModel | None = None,
                with_features: bool = True) -> Prediction:
        return self.predict_many([req], model, with_features)[0]

    def log(self, reqs: list[PredictRequest], preds: list[Prediction], role: str = "champion") -> None:
        log_forecasts([
            {"sku_id": r.sku_id, "store_id": r.store_id, "origin_date": str(r.forecast_date),
             "horizon": r.horizon_days, "model_version": p.response.model_version,
             "model_type": p.response.model_type, "role": role,
             "latency_ms": p.response.prediction_latency_ms,
             "points": p.points[["date", "step", "yhat", "lower", "upper"]],
             "features": p.features, "feature_cols": DRIFT_MONITORED_COLS}
            for r, p in zip(reqs, preds)
        ])

    def shadow(self, reqs: list[PredictRequest]) -> None:
        """Score the challenger on the same requests and log it; never affects responses."""
        challenger = self.challenger
        if challenger is None:
            return
        try:
            self.log(reqs, self.predict_many(reqs, model=challenger, with_features=False), role="shadow")
        except Exception as exc:  # shadow failures must never surface to clients
            log.debug("Shadow prediction failed: %s", exc)
