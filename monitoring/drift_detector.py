"""Evidently-based drift detection sidecar: compares recent predictions to the training reference distribution and triggers retraining."""

import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from prometheus_client import start_http_server

# Ensure project root is importable
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from monitoring.metrics import (
    dataset_drift_detected,
    feature_drift_score,
    input_psi,
    retrain_triggered,
)
from src.features import FEATURE_COLS

# ── Constants ─────────────────────────────────────────────────────────────────
REFERENCE_PARQUET = Path("data/features/reference_distribution.parquet")
PRED_LOG_DB = Path("data/prediction_log.db")
RETRAIN_FLAG = Path("data/retrain_flag.json")
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.25"))
PROMETHEUS_PORT = int(os.getenv("PROMETHEUS_PORT", "8001"))
CHECK_INTERVAL = int(os.getenv("DRIFT_CHECK_INTERVAL", "3600"))  # seconds

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Data loading ──────────────────────────────────────────────────────────────
def load_reference_distribution() -> pd.DataFrame:
    if not REFERENCE_PARQUET.exists():
        raise FileNotFoundError(
            f"Reference distribution not found at {REFERENCE_PARQUET}. "
            "Run src/train.py first."
        )
    return pd.read_parquet(REFERENCE_PARQUET)


def load_recent_predictions(hours: int = 24) -> pd.DataFrame:
    """Read predictions from the last `hours` hours out of the SQLite log.

    Returns a DataFrame with the same feature columns as the reference, or
    an empty DataFrame if the log is missing / has insufficient data.
    """
    if not PRED_LOG_DB.exists():
        return pd.DataFrame()

    cutoff = (datetime.now(tz=timezone.utc) - timedelta(hours=hours)).isoformat()
    conn = sqlite3.connect(str(PRED_LOG_DB))
    try:
        rows = conn.execute(
            "SELECT sku_id, store_id, forecast_date FROM predictions WHERE timestamp >= ?",
            (cutoff,),
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return pd.DataFrame()

    # Reconstruct a feature-like DataFrame from the logged fields.
    # In production this would join back to the actual feature values; here we
    # derive calendar features from the stored forecast_date as a proxy.
    records = []
    for sku_id, store_id, forecast_date in rows:
        dt = pd.Timestamp(forecast_date)
        records.append(
            {
                "day_of_week": dt.dayofweek,
                "week_of_year": dt.isocalendar()[1],
                "month": dt.month,
                "is_weekend": int(dt.dayofweek >= 5),
                "is_month_end": int(dt.is_month_end),
                # Remaining lag/rolling features not available post-hoc;
                # fill with 0 so drift detector can still flag distribution
                # shifts on the calendar dimensions.
                **{c: 0.0 for c in FEATURE_COLS if c not in
                   ["day_of_week", "week_of_year", "month", "is_weekend", "is_month_end"]},
            }
        )
    return pd.DataFrame(records)


# ── Drift computation ─────────────────────────────────────────────────────────
def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Run an Evidently DataDriftReport and return a summary dict.

    Uses Evidently's legacy stable API (evidently.legacy.*).
    Drift scores are K-S test p-values: lower p-value → more drift.

    Returns:
        {
            "dataset_drift": bool,
            "drift_share": float,        # fraction of drifted features
            "feature_scores": {col: drift_score, ...},  # K-S p-values
            "psi": float,                # max drift_score across features
        }
    """
    from evidently.legacy.metric_preset import DataDriftPreset
    from evidently.legacy.report import Report

    # Align to shared columns only
    cols = [c for c in FEATURE_COLS if c in reference.columns and c in current.columns]
    ref = reference[cols].copy()
    cur = current[cols].copy()

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)
    result = report.as_dict()

    dataset_drift = False
    drift_share = 0.0
    feature_scores: dict[str, float] = {}

    for m in result.get("metrics", []):
        mtype = m.get("metric", "")
        val = m.get("result", {})

        if mtype == "DatasetDriftMetric":
            dataset_drift = bool(val.get("dataset_drift", False))
            drift_share = float(val.get("share_of_drifted_columns", 0.0))

        if mtype == "DataDriftTable":
            for col, info in val.get("drift_by_columns", {}).items():
                if isinstance(info, dict):
                    feature_scores[col] = float(info.get("drift_score", 0.0))

    psi_val = max(feature_scores.values(), default=0.0)

    return {
        "dataset_drift": dataset_drift,
        "drift_share": drift_share,
        "feature_scores": feature_scores,
        "psi": psi_val,
    }


# ── Prometheus push ───────────────────────────────────────────────────────────
def push_metrics(drift_summary: dict) -> None:
    dataset_drift_detected.set(1.0 if drift_summary["dataset_drift"] else 0.0)
    input_psi.set(drift_summary["psi"])

    for feat, score in drift_summary["feature_scores"].items():
        feature_drift_score.labels(feature_name=feat).set(score)


# ── Retrain flag ──────────────────────────────────────────────────────────────
def check_retrain_trigger(drift_summary: dict) -> bool:
    """Write retrain_flag.json and increment counter if drift exceeds threshold."""
    max_score = max(drift_summary["feature_scores"].values(), default=0.0)
    needs_retrain = drift_summary["dataset_drift"] or max_score > DRIFT_THRESHOLD

    if needs_retrain:
        flag = {
            "retrain_needed": True,
            "triggered_at": datetime.now(tz=timezone.utc).isoformat(),
            "max_drift_score": max_score,
            "dataset_drift": drift_summary["dataset_drift"],
        }
        RETRAIN_FLAG.parent.mkdir(parents=True, exist_ok=True)
        RETRAIN_FLAG.write_text(json.dumps(flag, indent=2))
        retrain_triggered.inc()
        log.warning(
            "Retrain triggered! max_drift=%.3f  dataset_drift=%s",
            max_score,
            drift_summary["dataset_drift"],
        )
    return needs_retrain


# ── Main loop ─────────────────────────────────────────────────────────────────
def run_once() -> None:
    reference = load_reference_distribution()
    current = load_recent_predictions(hours=24)

    if current.empty:
        log.info("No recent predictions to evaluate drift against.")
        return

    log.info(
        "Comparing %d reference rows vs %d current rows ...",
        len(reference),
        len(current),
    )
    drift_summary = compute_drift(reference, current)
    push_metrics(drift_summary)

    log.info(
        "Drift result: dataset_drift=%s  share=%.1f%%  psi=%.4f",
        drift_summary["dataset_drift"],
        drift_summary["drift_share"] * 100,
        drift_summary["psi"],
    )
    for feat, score in sorted(drift_summary["feature_scores"].items(), key=lambda x: -x[1]):
        log.info("  %-30s  drift_score=%.4f", feat, score)

    triggered = check_retrain_trigger(drift_summary)
    if not triggered:
        log.info("No retrain needed (max drift below threshold %.2f).", DRIFT_THRESHOLD)


def main() -> None:
    log.info("Starting drift detector on Prometheus port %d", PROMETHEUS_PORT)
    start_http_server(PROMETHEUS_PORT)
    log.info("Prometheus metrics available at http://0.0.0.0:%d/metrics", PROMETHEUS_PORT)

    while True:
        try:
            run_once()
        except Exception as exc:
            log.error("Drift check failed: %s", exc, exc_info=True)
        log.info("Next check in %d seconds.", CHECK_INTERVAL)
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
