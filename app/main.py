"""FastAPI serving layer: loads the MLflow champion model and exposes /predict, /batch, /health, and /metrics endpoints."""

import asyncio
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.pyfunc
import mlflow.pytorch
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from prometheus_fastapi_instrumentator import Instrumentator

# Ensure project root is importable when run from any directory
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ForecastPoint,
    PredictRequest,
    PredictResponse,
)
from src.features import FEATURE_COLS, FeatureStore

# ── Constants ─────────────────────────────────────────────────────────────────
REGISTRY_NAME = os.getenv("MODEL_REGISTRY_NAME", "demand-forecast")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
RAW_DIR = Path("data/raw")
PRED_LOG_DB = Path("data/prediction_log.db")
MODEL_RELOAD_INTERVAL = int(os.getenv("MODEL_RELOAD_INTERVAL", "300"))

logging.getLogger("mlflow").setLevel(logging.ERROR)

# ── Global mutable state ──────────────────────────────────────────────────────
_state: dict = {
    "model": None,
    "model_version": "unknown",
    "model_type": "unknown",
    "model_mae": 0.0,
    "feature_store": None,
    "raw_data": None,
    "start_time": None,
    "lock": threading.Lock(),
}


# ── Database ──────────────────────────────────────────────────────────────────
def _init_db() -> None:
    PRED_LOG_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(PRED_LOG_DB))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            sku_id TEXT NOT NULL,
            store_id TEXT NOT NULL,
            forecast_date TEXT NOT NULL,
            horizon_days INTEGER NOT NULL,
            model_version TEXT NOT NULL,
            model_type TEXT NOT NULL,
            predicted_demands TEXT NOT NULL,
            latency_ms REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def _log_prediction(req: PredictRequest, resp: PredictResponse) -> None:
    conn = sqlite3.connect(str(PRED_LOG_DB))
    conn.execute(
        "INSERT INTO predictions VALUES (NULL,?,?,?,?,?,?,?,?,?)",
        (
            datetime.now(tz=timezone.utc).isoformat(),
            req.sku_id,
            req.store_id,
            str(req.forecast_date),
            req.horizon_days,
            resp.model_version,
            resp.model_type,
            json.dumps([fp.predicted_demand for fp in resp.forecast]),
            resp.prediction_latency_ms,
        ),
    )
    conn.commit()
    conn.close()


# ── Model loading ─────────────────────────────────────────────────────────────
def _load_champion() -> None:
    """Load (or hot-swap) the champion model from MLflow registry. Thread-safe."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTRY_NAME, "champion")
    run = client.get_run(mv.run_id)
    mae = float(run.data.metrics.get("mae", 0.0))
    model_type = mv.tags.get("model_type") or run.data.params.get("model_type", "unknown")

    if model_type == "lstm":
        # DemandLSTM must be importable for pickle reconstruction
        from src.train import DemandLSTM  # noqa: F401
        model = mlflow.pytorch.load_model(f"models:/{REGISTRY_NAME}@champion")
        model.eval()
    else:
        model = mlflow.pyfunc.load_model(f"models:/{REGISTRY_NAME}@champion")

    with _state["lock"]:
        _state["model"] = model
        _state["model_version"] = str(mv.version)
        _state["model_type"] = model_type
        _state["model_mae"] = mae

    logging.info(
        "Champion loaded: v%s  type=%s  MAE=%.4f",
        mv.version, model_type, mae,
    )


def _reload_loop() -> None:
    """Background daemon: reload champion every MODEL_RELOAD_INTERVAL seconds.
    Retries every 30 s until the first successful load, then switches to the
    configured interval."""
    while True:
        interval = 30 if _state["model"] is None else MODEL_RELOAD_INTERVAL
        time.sleep(interval)
        try:
            _load_champion()
        except Exception as exc:
            logging.warning("Champion reload failed: %s", exc)


def _load_raw_data() -> pd.DataFrame:
    stores = ["S01", "S02", "S03"]
    frames = []
    for s in stores:
        path = RAW_DIR / f"store_{s}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            df["date"] = pd.to_datetime(df["date"])
            frames.append(df)
    if not frames:
        raise RuntimeError(f"No raw parquet files found in {RAW_DIR}")
    return pd.concat(frames, ignore_index=True)


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["start_time"] = datetime.now(tz=timezone.utc)
    _init_db()

    _state["raw_data"] = _load_raw_data()
    _state["feature_store"] = FeatureStore().load()
    try:
        _load_champion()
    except Exception as exc:
        logging.warning("Champion model not loaded at startup (%s). "
                        "Reload thread will retry every 30 s.", exc)

    reload_thread = threading.Thread(target=_reload_loop, daemon=True)
    reload_thread.start()

    yield


app = FastAPI(title="Demand Forecast API", lifespan=lifespan)
Instrumentator().instrument(app).expose(app)


# ── Prediction helpers ────────────────────────────────────────────────────────
def _predict_xgboost(
    model,
    fs: FeatureStore,
    raw_data: pd.DataFrame,
    req: PredictRequest,
    model_mae: float,
) -> list[ForecastPoint]:
    """Recursive multi-step XGBoost forecast.

    Each day is predicted using the previous day's prediction as demand
    for lag/rolling feature computation.
    """
    hist = (
        raw_data[
            (raw_data["sku_id"] == req.sku_id)
            & (raw_data["store_id"] == req.store_id)
        ]
        .sort_values("date")
        .copy()
    )
    if hist.empty:
        raise HTTPException(status_code=422, detail=f"No history for {req.sku_id}/{req.store_id}")

    avg_price = float(hist["price"].mean())
    forecast_dates = pd.date_range(req.forecast_date, periods=req.horizon_days, freq="D")
    points: list[ForecastPoint] = []

    current_hist = hist.tail(60).copy()

    for fd in forecast_dates:
        candidate = pd.concat(
            [
                current_hist,
                pd.DataFrame(
                    [
                        {
                            "date": fd,
                            "sku_id": req.sku_id,
                            "store_id": req.store_id,
                            "demand": np.nan,
                            "price": avg_price,
                            "promotion_flag": 0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        feat_df = fs.transform(candidate)
        feat_row = feat_df[feat_df["date"] == fd]
        if feat_row.empty:
            break

        pred = float(model.predict(feat_row[FEATURE_COLS])[0])
        pred = max(0.0, pred)

        points.append(
            ForecastPoint(
                date=fd.date(),
                predicted_demand=pred,
                lower_bound=max(0.0, pred - model_mae),
                upper_bound=pred + model_mae,
            )
        )

        new_row = pd.DataFrame(
            [
                {
                    "date": fd,
                    "sku_id": req.sku_id,
                    "store_id": req.store_id,
                    "demand": pred,
                    "price": avg_price,
                    "promotion_flag": 0,
                }
            ]
        )
        current_hist = pd.concat([current_hist, new_row], ignore_index=True).tail(60)

    return points


def _predict_prophet(
    model,
    req: PredictRequest,
    model_mae: float,
) -> list[ForecastPoint]:
    """Batch Prophet forecast via the _ProphetPyfunc pyfunc wrapper."""
    forecast_dates = pd.date_range(req.forecast_date, periods=req.horizon_days, freq="D")
    input_df = pd.DataFrame(
        {
            "sku_id": [req.sku_id] * len(forecast_dates),
            "store_id": [req.store_id] * len(forecast_dates),
            "ds": forecast_dates,
        }
    )
    result = model.predict(input_df)
    yhats = np.maximum(result["yhat"].values, 0.0)

    return [
        ForecastPoint(
            date=fd.date(),
            predicted_demand=float(y),
            lower_bound=max(0.0, float(y) - model_mae),
            upper_bound=float(y) + model_mae,
        )
        for fd, y in zip(forecast_dates, yhats)
    ]


def _predict_lstm(
    model,
    raw_data: pd.DataFrame,
    req: PredictRequest,
    model_mae: float,
) -> list[ForecastPoint]:
    """Single-pass LSTM forecast from 28-day history window."""
    import torch

    SEQ_LEN = 28
    hist = (
        raw_data[
            (raw_data["sku_id"] == req.sku_id)
            & (raw_data["store_id"] == req.store_id)
        ]
        .sort_values("date")
        .tail(SEQ_LEN)
    )
    if len(hist) < SEQ_LEN:
        raise HTTPException(
            status_code=422,
            detail=f"Need {SEQ_LEN} days of history for LSTM; found {len(hist)}.",
        )

    seq = np.log1p(hist["demand"].values.astype(np.float32))
    x = torch.tensor(seq).unsqueeze(0).unsqueeze(-1)  # (1, 28, 1)

    with torch.no_grad():
        pred_log = model(x).squeeze().cpu().numpy()

    preds = np.maximum(np.expm1(pred_log), 0.0)
    forecast_dates = pd.date_range(req.forecast_date, periods=req.horizon_days, freq="D")

    return [
        ForecastPoint(
            date=fd.date(),
            predicted_demand=float(p),
            lower_bound=max(0.0, float(p) - model_mae),
            upper_bound=float(p) + model_mae,
        )
        for fd, p in zip(forecast_dates, preds[: req.horizon_days])
    ]


def _predict_single(req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()

    with _state["lock"]:
        model = _state["model"]
        model_version = _state["model_version"]
        model_type = _state["model_type"]
        model_mae = _state["model_mae"]
        raw_data = _state["raw_data"]
        fs = _state["feature_store"]

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    if model_type == "xgboost":
        forecast = _predict_xgboost(model, fs, raw_data, req, model_mae)
    elif model_type == "prophet":
        forecast = _predict_prophet(model, req, model_mae)
    elif model_type == "lstm":
        forecast = _predict_lstm(model, raw_data, req, model_mae)
    else:
        raise HTTPException(status_code=500, detail=f"Unknown model_type: {model_type}")

    latency_ms = (time.perf_counter() - t0) * 1000
    return PredictResponse(
        sku_id=req.sku_id,
        store_id=req.store_id,
        model_version=model_version,
        model_type=model_type,
        forecast=forecast,
        prediction_latency_ms=latency_ms,
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(None, _predict_single, req)
    await loop.run_in_executor(None, _log_prediction, req, resp)
    return resp


@app.post("/batch", response_model=BatchPredictResponse)
async def batch_predict(batch: BatchPredictRequest) -> BatchPredictResponse:
    t0 = time.perf_counter()
    loop = asyncio.get_event_loop()
    tasks = [loop.run_in_executor(None, _predict_single, r) for r in batch.requests]
    results = await asyncio.gather(*tasks)

    log_tasks = [loop.run_in_executor(None, _log_prediction, r, resp)
                 for r, resp in zip(batch.requests, results)]
    await asyncio.gather(*log_tasks)

    total_ms = (time.perf_counter() - t0) * 1000
    return BatchPredictResponse(results=list(results), total_latency_ms=total_ms)


@app.get("/health")
async def health() -> dict:
    start = _state["start_time"]
    uptime = (datetime.now(tz=timezone.utc) - start).total_seconds() if start else 0.0
    return {
        "status": "ok",
        "model_version": _state["model_version"],
        "model_type": _state["model_type"],
        "uptime_seconds": uptime,
    }
