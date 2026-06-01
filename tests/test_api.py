"""Integration tests for the FastAPI prediction endpoints in app/main.py."""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Point MLflow at the local server before importing the app
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

from fastapi.testclient import TestClient


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_fake_model():
    """Return a mock pyfunc model that always predicts 100.0."""
    m = MagicMock()
    m.predict.return_value = np.array([100.0])
    return m


def _make_fake_raw_data() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=90, freq="D")
    rows = []
    for store in ["S01", "S02", "S03"]:
        for sku in [f"SKU_{i:03d}" for i in range(1, 6)]:
            for d in dates:
                rows.append({"date": d, "sku_id": sku, "store_id": store,
                              "demand": 100.0, "price": 9.99, "promotion_flag": 0})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def client():
    """TestClient with mocked champion model and raw data."""
    from src.features import FeatureStore

    fake_model = _make_fake_model()
    fake_raw = _make_fake_raw_data()
    # FeatureStore must be fitted before the app loads it
    fs = FeatureStore(state_path=Path("tests/.test_feature_state.json"))
    fs.fit(fake_raw)

    with (
        patch("app.main._load_champion", return_value=None),
        patch("app.main._load_raw_data", return_value=fake_raw),
    ):
        # Pre-populate state so we don't need a real MLflow
        from app import main as app_module
        from datetime import datetime, timezone

        app_module._state["model"] = fake_model
        app_module._state["model_version"] = "99"
        app_module._state["model_type"] = "xgboost"
        app_module._state["model_mae"] = 10.0
        app_module._state["feature_store"] = fs
        app_module._state["raw_data"] = fake_raw
        app_module._state["start_time"] = datetime.now(tz=timezone.utc)

        from app.main import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_version" in data
    assert "uptime_seconds" in data


def test_predict_returns_7_days(client):
    resp = client.post("/predict", json={
        "sku_id": "SKU_001",
        "store_id": "S01",
        "forecast_date": "2023-04-01",
        "horizon_days": 7,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["forecast"]) == 7
    assert body["model_version"] == "99"
    assert body["model_type"] == "xgboost"


def test_predict_forecast_fields(client):
    resp = client.post("/predict", json={
        "sku_id": "SKU_001",
        "store_id": "S01",
        "forecast_date": "2023-04-01",
        "horizon_days": 3,
    })
    assert resp.status_code == 200
    for point in resp.json()["forecast"]:
        assert "date" in point
        assert "predicted_demand" in point
        assert point["lower_bound"] <= point["predicted_demand"]
        assert point["upper_bound"] >= point["predicted_demand"]


def test_predict_latency_field(client):
    resp = client.post("/predict", json={
        "sku_id": "SKU_001",
        "store_id": "S01",
        "forecast_date": "2023-04-01",
    })
    assert resp.status_code == 200
    assert resp.json()["prediction_latency_ms"] > 0


def test_batch_predict(client):
    resp = client.post("/batch", json={"requests": [
        {"sku_id": "SKU_001", "store_id": "S01", "forecast_date": "2023-04-01"},
        {"sku_id": "SKU_002", "store_id": "S02", "forecast_date": "2023-04-01"},
    ]})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 2
    assert "total_latency_ms" in body


def test_horizon_days_validation(client):
    resp = client.post("/predict", json={
        "sku_id": "SKU_001",
        "store_id": "S01",
        "forecast_date": "2023-04-01",
        "horizon_days": 0,  # below minimum of 1
    })
    assert resp.status_code == 422


def test_unknown_sku_returns_422(client):
    resp = client.post("/predict", json={
        "sku_id": "DOES_NOT_EXIST",
        "store_id": "S01",
        "forecast_date": "2023-04-01",
    })
    assert resp.status_code == 422
