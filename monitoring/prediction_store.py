"""SQLite prediction log shared by the API (writer) and the monitor (reader).

Three tables:
* requests        one row per served forecast (champion or shadow challenger)
* forecast_points one row per forecast day, with its conformal interval
* feature_log     the exact model inputs used for the first forecast block,
                  so drift is measured on real inference features
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(os.getenv("PREDICTION_DB", "data/prediction_log.db"))
_write_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    sku_id        TEXT NOT NULL,
    store_id      TEXT NOT NULL,
    origin_date   TEXT NOT NULL,
    horizon       INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    model_type    TEXT NOT NULL,
    role          TEXT NOT NULL,
    latency_ms    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS forecast_points (
    request_id  INTEGER NOT NULL REFERENCES requests(id),
    target_date TEXT NOT NULL,
    step        INTEGER NOT NULL,
    yhat        REAL NOT NULL,
    lower       REAL,
    upper       REAL
);
CREATE TABLE IF NOT EXISTS feature_log (
    request_id  INTEGER NOT NULL REFERENCES requests(id),
    store_id    TEXT NOT NULL,
    target_date TEXT NOT NULL,
    features    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_req_ts ON requests(ts);
CREATE INDEX IF NOT EXISTS idx_fp_target ON forecast_points(target_date);
CREATE INDEX IF NOT EXISTS idx_fl_req ON feature_log(request_id);
"""


@contextmanager
def connect(db_path: Path | None = None):
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def _insert(conn, rec: dict) -> int:
    cur = conn.execute(
        "INSERT INTO requests (ts, sku_id, store_id, origin_date, horizon, model_version,"
        " model_type, role, latency_ms) VALUES (?,?,?,?,?,?,?,?,?)",
        (datetime.now(tz=UTC).isoformat(), rec["sku_id"], rec["store_id"],
         rec["origin_date"], rec["horizon"], rec["model_version"], rec["model_type"],
         rec["role"], rec["latency_ms"]),
    )
    rid = cur.lastrowid
    points = rec["points"]
    conn.executemany(
        "INSERT INTO forecast_points VALUES (?,?,?,?,?,?)",
        [(rid, str(pd.Timestamp(d).date()), int(st), float(y), float(lo), float(hi))
         for d, st, y, lo, hi in zip(points["date"], points["step"], points["yhat"],
                                     points["lower"], points["upper"])],
    )
    feats, cols = rec.get("features"), rec.get("feature_cols")
    if feats is not None and cols and not feats.empty:
        conn.executemany(
            "INSERT INTO feature_log VALUES (?,?,?,?)",
            [(rid, rec["store_id"], str(pd.Timestamp(d).date()),
              json.dumps({c: float(v) for c, v in zip(cols, vals)}))
             for d, vals in zip(feats["date"], feats[cols].to_numpy())],
        )
    return int(rid)


def log_forecasts(records: list[dict], db_path: Path | None = None) -> list[int]:
    """Persist many forecasts in one transaction.

    Each record: sku_id, store_id, origin_date, horizon, model_version,
    model_type, role, latency_ms, points [date, step, yhat, lower, upper],
    optional features + feature_cols.
    """
    with _write_lock, connect(db_path) as conn:
        return [_insert(conn, r) for r in records]


def log_forecast(db_path: Path | None = None, **record) -> int:
    return log_forecasts([record], db_path)[0]


def recent_features(window_days: int = 14, db_path: Path | None = None) -> pd.DataFrame:
    """Champion inference features for the latest `window_days` of forecast target dates.

    Windowing on target date (not wall-clock time) makes the same code work for
    live traffic and for the replayed simulation in the demo.
    """
    with connect(db_path) as conn:
        (max_target,) = conn.execute("SELECT MAX(target_date) FROM feature_log").fetchone()
        if max_target is None:
            return pd.DataFrame()
        start = (pd.Timestamp(max_target) - pd.Timedelta(days=window_days - 1)).date().isoformat()
        rows = conn.execute(
            "SELECT f.store_id, f.target_date, f.features FROM feature_log f "
            "JOIN requests r ON r.id = f.request_id "
            "WHERE f.target_date >= ? AND r.role = 'champion'",
            (start,),
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    feats = pd.DataFrame([json.loads(r[2]) for r in rows])
    feats["store_id"] = [r[0] for r in rows]
    feats["target_date"] = pd.to_datetime([r[1] for r in rows])
    return feats


def forecast_points(min_target: str | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Every logged forecast point with its request metadata."""
    q = ("SELECT r.id AS request_id, r.ts, r.sku_id, r.store_id, r.origin_date, r.model_version,"
         " r.model_type, r.role, p.target_date, p.step, p.yhat, p.lower, p.upper "
         "FROM forecast_points p JOIN requests r ON r.id = p.request_id")
    params: tuple = ()
    if min_target:
        q += " WHERE p.target_date >= ?"
        params = (min_target,)
    with connect(db_path) as conn:
        df = pd.read_sql_query(q, conn, params=params)
    if not df.empty:
        df["target_date"] = pd.to_datetime(df["target_date"])
        df["origin_date"] = pd.to_datetime(df["origin_date"])
    return df
