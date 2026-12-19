"""API tests with an in-memory model (no MLflow server needed)."""

import importlib

import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def api(tmp_path, monkeypatch, raw_df, loaded_model, feature_store):
    from monitoring import prediction_store

    monkeypatch.setattr(prediction_store, "DB_PATH", tmp_path / "pred.db")
    import app.main as main

    main = importlib.reload(main)
    st = main.state
    monkeypatch.setattr(st, "startup", lambda: prediction_store.init_db())
    monkeypatch.setattr(st, "start_background_refresh", lambda interval: None)
    df = raw_df.sort_values(["sku_id", "store_id", "date"]).reset_index(drop=True)
    st.history = df
    st._series = {k: g for k, g in df.groupby(["sku_id", "store_id"], sort=False)}
    st.monitor_fs = feature_store
    st.champion = loaded_model
    st.challenger = None
    with TestClient(main.app) as client:
        yield client, main, tmp_path / "pred.db"


def _next_day(raw_df):
    return str((raw_df["date"].max() + pd.Timedelta(days=1)).date())


def test_health_and_model_info(api, raw_df):
    client, _, _ = api
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_version"] == "7"
    info = client.get("/model-info").json()
    assert info["champion"]["model_type"] == "xgboost"
    assert info["data_end"] == str(raw_df["date"].max().date())
    assert info["n_series"] == 6


def test_predict_returns_intervals(api, raw_df):
    client, _, db = api
    r = client.post("/predict", json={"sku_id": "SKU_001", "store_id": "S01",
                                      "forecast_date": _next_day(raw_df), "horizon_days": 7})
    assert r.status_code == 200
    body = r.json()
    assert len(body["forecast"]) == 7 and body["interval_coverage"] == 0.9
    for p in body["forecast"]:
        assert p["lower_bound"] <= p["predicted_demand"] <= p["upper_bound"]

    import sqlite3
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM forecast_points").fetchone()[0] == 7
    assert con.execute("SELECT COUNT(*) FROM feature_log").fetchone()[0] == 7


def test_historical_forecast_uses_as_of_data(api, raw_df):
    client, _, _ = api
    r = client.post("/predict", json={"sku_id": "SKU_002", "store_id": "S02",
                                      "forecast_date": "2022-10-01", "horizon_days": 3})
    assert r.status_code == 200
    assert r.json()["forecast"][0]["date"] == "2022-10-01"


def test_gap_after_last_observation(api, raw_df):
    client, _, _ = api
    start = raw_df["date"].max() + pd.Timedelta(days=10)
    r = client.post("/predict", json={"sku_id": "SKU_001", "store_id": "S01",
                                      "forecast_date": str(start.date()), "horizon_days": 5})
    assert r.status_code == 200
    assert r.json()["forecast"][0]["date"] == str(start.date())
    too_far = raw_df["date"].max() + pd.Timedelta(days=60)
    r = client.post("/predict", json={"sku_id": "SKU_001", "store_id": "S01",
                                      "forecast_date": str(too_far.date())})
    assert r.status_code == 422


def test_batch(api, raw_df):
    client, _, _ = api
    reqs = [{"sku_id": s, "store_id": st, "forecast_date": _next_day(raw_df)}
            for s in ["SKU_001", "SKU_002", "SKU_003"] for st in ["S01", "S02"]]
    reqs.append({"sku_id": "SKU_001", "store_id": "S01", "forecast_date": _next_day(raw_df),
                 "planned_promotions": [_next_day(raw_df)]})
    r = client.post("/batch", json={"requests": reqs})
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 7
    assert [x["sku_id"] for x in results] == [q["sku_id"] for q in reqs]


def test_validation_errors(api, raw_df):
    client, _, _ = api
    assert client.post("/predict", json={"sku_id": "SKU_001", "store_id": "S01",
                                         "forecast_date": _next_day(raw_df),
                                         "horizon_days": 0}).status_code == 422
    assert client.post("/predict", json={"sku_id": "NOPE", "store_id": "S01",
                                         "forecast_date": _next_day(raw_df)}).status_code == 422


def test_api_key_enforced(api, raw_df, monkeypatch):
    client, main, _ = api
    monkeypatch.setattr(main, "API_KEY", "secret")
    payload = {"sku_id": "SKU_001", "store_id": "S01", "forecast_date": _next_day(raw_df)}
    assert client.post("/predict", json=payload).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "secret"}).status_code == 200


def test_shadow_challenger_logged(api, raw_df, loaded_model):
    from dataclasses import replace

    client, main, db = api
    main.state.challenger = replace(loaded_model, version="8")
    client.post("/predict", json={"sku_id": "SKU_003", "store_id": "S02",
                                  "forecast_date": _next_day(raw_df)})
    import sqlite3
    roles = dict(sqlite3.connect(db).execute(
        "SELECT role, model_version FROM requests").fetchall())
    assert roles == {"champion": "7", "shadow": "8"}
