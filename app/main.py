"""FastAPI serving layer for the demand forecast champion model.

Endpoints
  POST /predict      one series, up to 28 days, conformal intervals, what-if promotions
  POST /batch        up to 200 series in one call
  GET  /model-info   champion + shadow challenger, backtest metrics, data range
  POST /admin/reload force a model/data refresh
  GET  /health       liveness + loaded model
  GET  /metrics      Prometheus

Set API_KEY to require an `X-API-Key` header on the POST endpoints.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.schemas import (  # noqa: E402
    BatchPredictRequest,
    BatchPredictResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from app.serving import RequestError, ServingState, summarize  # noqa: E402
from monitoring import metrics as M  # noqa: E402

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_RELOAD_INTERVAL = int(os.getenv("MODEL_RELOAD_INTERVAL", "60"))
API_KEY = os.getenv("API_KEY")

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s")
logging.getLogger("mlflow").setLevel(logging.ERROR)

state = ServingState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)
    state.startup()
    state.start_background_refresh(MODEL_RELOAD_INTERVAL)
    yield


app = FastAPI(
    title="Demand Forecast API",
    version="2.0.0",
    description="Champion/challenger demand forecasting with conformal prediction intervals.",
    lifespan=lifespan,
)
Instrumentator(excluded_handlers=["/metrics", "/health"]).instrument(app).expose(app)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and not (x_api_key and secrets.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")


def _serve(reqs: list[PredictRequest]):
    try:
        preds = state.predict_many(reqs)
    except RequestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    state.log(reqs, preds)
    return preds


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
async def predict(req: PredictRequest, background: BackgroundTasks) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        (pred,) = await asyncio.to_thread(_serve, [req])
    except HTTPException as exc:
        M.prediction_requests_total.labels("predict", str(exc.status_code)).inc()
        raise
    M.prediction_latency.labels("predict").observe(time.perf_counter() - t0)
    M.prediction_requests_total.labels("predict", "200").inc()
    background.add_task(state.shadow, [req])
    return pred.response


@app.post("/batch", response_model=BatchPredictResponse, dependencies=[Depends(require_api_key)])
async def batch_predict(batch: BatchPredictRequest, background: BackgroundTasks) -> BatchPredictResponse:
    t0 = time.perf_counter()
    M.batch_size.observe(len(batch.requests))
    try:
        preds = await asyncio.to_thread(_serve, batch.requests)
    except HTTPException as exc:
        M.prediction_requests_total.labels("batch", str(exc.status_code)).inc()
        raise
    M.prediction_latency.labels("batch").observe(time.perf_counter() - t0)
    M.prediction_requests_total.labels("batch", "200").inc()
    background.add_task(state.shadow, batch.requests)
    return BatchPredictResponse(results=[p.response for p in preds],
                                total_latency_ms=(time.perf_counter() - t0) * 1000)


@app.get("/model-info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    h = state.history
    return ModelInfoResponse(
        champion=summarize(state.champion),
        challenger=summarize(state.challenger),
        shadow_enabled=state.shadow_enabled,
        data_start=None if h is None else h["date"].min().date(),
        data_end=None if h is None else h["date"].max().date(),
        n_series=0 if h is None else int(h.groupby(["sku_id", "store_id"]).ngroups),
    )


@app.post("/admin/reload", dependencies=[Depends(require_api_key)])
async def reload_models() -> dict:
    data_changed = await asyncio.to_thread(state.refresh_history)
    models_changed = await asyncio.to_thread(state.refresh_models)
    return {"data_changed": data_changed, "models_changed": models_changed,
            "champion": state.champion.version if state.champion else None,
            "challenger": state.challenger.version if state.challenger else None}


@app.get("/health")
async def health() -> dict:
    c = state.champion
    return {
        "status": "ok" if c else "degraded",
        "model_version": c.version if c else None,
        "model_type": c.model_type if c else None,
        "shadow_version": state.challenger.version if state.challenger else None,
        "data_end": str(state.data_end.date()) if state.data_end is not None else None,
        "uptime_seconds": (datetime.now(tz=UTC) - state.started).total_seconds(),
    }
