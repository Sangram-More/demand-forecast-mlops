"""Live demo server: the production API plus a simulation sandbox and a web UI.

Run locally:
    python demo/build_state.py      # once: simulate data, train, warm up, snapshot
    uvicorn demo.app:app --port 7860

Everything runs in one process: the same FastAPI app as production (/predict,
/batch, /model-info, /docs, /metrics) with extra /demo/api routes and static UI.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_HOME = Path(os.getenv("DEMO_HOME", ROOT / "demo" / "runtime")).resolve()
SNAPSHOT = Path(os.getenv("DEMO_SNAPSHOT", DEMO_HOME.parent / f"{DEMO_HOME.name}_snapshot")).resolve()

# All project code uses paths relative to the working directory (data/...).
DEMO_HOME.mkdir(parents=True, exist_ok=True)
os.chdir(DEMO_HOME)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(DEMO_HOME / 'mlflow.db').as_posix()}")
os.environ.setdefault("MODEL_RELOAD_INTERVAL", "3600")
os.environ.setdefault("SHADOW_ENABLED", "true")
os.environ.setdefault("MIN_PERF_POINTS", "300")

from fastapi import APIRouter, HTTPException  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.main import app, state  # noqa: E402
from demo.engine import DemoEngine  # noqa: E402

engine = DemoEngine(state, snapshot_dir=SNAPSHOT)
router = APIRouter(prefix="/demo/api", tags=["demo sandbox"])


class AdvanceBody(BaseModel):
    weeks: int = Field(default=1, ge=1, le=4)


class ShockBody(BaseModel):
    store_id: str = "S02"
    multiplier: float = Field(default=1.8, ge=0.2, le=4.0)


def _guard(fn, *args):
    try:
        return fn(*args)
    except (RuntimeError, ValueError, AssertionError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/state")
def get_state() -> dict:
    return engine.status()


@router.get("/weekly")
def get_weekly() -> list[dict]:
    return engine.weekly()


@router.get("/series")
def get_series(sku_id: str = "SKU_001", store_id: str = "S02", promo: str = "") -> dict:
    days = [d for d in promo.split(",") if d]
    return _guard(engine.series, sku_id, store_id, days)


@router.post("/advance")
def post_advance(body: AdvanceBody) -> dict:
    _guard(engine.advance, body.weeks)
    return engine.status()


@router.post("/shock")
def post_shock(body: ShockBody) -> dict:
    _guard(engine.inject_shock, body.store_id, body.multiplier)
    return engine.status()


@router.post("/retrain")
def post_retrain() -> dict:
    _guard(engine.start_retrain)
    return engine.status()


@router.post("/promote")
def post_promote() -> dict:
    _guard(engine.promote_now)
    return engine.status()


@router.post("/reset")
def post_reset() -> dict:
    _guard(engine.reset)
    return engine.status()


app.include_router(router)


@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse("/ui/")


app.mount("/ui", StaticFiles(directory=ROOT / "demo" / "static", html=True), name="ui")
