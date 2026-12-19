"""Monitoring sidecar: input drift (PSI) + live accuracy against actuals.

Every check:
1. PSI of each data feature the champion actually received (feature_log)
   against the training reference distribution.
2. Live MAPE / bias / interval coverage of matured forecasts, champion and
   shadow challenger scored on identical points.
3. Writes data/retrain_flag.json when drift > DRIFT_THRESHOLD or live MAPE has
   degraded by more than PERF_DEGRADATION relative to the champion's backtest.
4. Exposes everything as Prometheus metrics on PROMETHEUS_PORT.

Run: python monitoring/monitor.py            (loop)
     python monitoring/monitor.py --once     (single check, prints JSON)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from monitoring import metrics as M  # noqa: E402
from monitoring.drift import windowed_psi  # noqa: E402
from monitoring.performance import live_performance  # noqa: E402
from monitoring.prediction_store import forecast_points, init_db, recent_features  # noqa: E402
from src.features import DRIFT_MONITORED_COLS  # noqa: E402

REFERENCE_PARQUET = Path("data/features/reference_distribution.parquet")
CALIBRATION_FILE = Path("data/features/drift_calibration.json")
RAW_DIR = Path("data/raw")
RETRAIN_FLAG = Path("data/retrain_flag.json")
CHAMPION_STATE = Path("data/champion.json")
DRIFT_HISTORY = Path("data/drift_history.json")

DRIFT_THRESHOLD_OVERRIDE = os.getenv("DRIFT_THRESHOLD")  # default: calibrated at training time
PERF_DEGRADATION = float(os.getenv("PERF_DEGRADATION", "0.5"))  # live MAPE > 1.5x backtest
MIN_DRIFT_ROWS = int(os.getenv("MIN_DRIFT_ROWS", "200"))
MIN_PERF_POINTS = int(os.getenv("MIN_PERF_POINTS", "200"))
DRIFT_WINDOW_DAYS = int(os.getenv("DRIFT_WINDOW_DAYS", "14"))
PERF_WINDOW_DAYS = int(os.getenv("PERF_WINDOW_DAYS", "28"))
CHECK_INTERVAL = int(os.getenv("MONITOR_INTERVAL", os.getenv("DRIFT_CHECK_INTERVAL", "900")))
PROMETHEUS_PORT = int(os.getenv("PROMETHEUS_PORT", "8001"))

log = logging.getLogger("monitor")


def load_actuals(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted(raw_dir.glob("store_*.parquet"))]
    if not frames:
        return pd.DataFrame(columns=["sku_id", "store_id", "date", "demand"])
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _champion_state() -> dict:
    return json.loads(CHAMPION_STATE.read_text()) if CHAMPION_STATE.exists() else {}


def drift_threshold() -> tuple[float, str]:
    if DRIFT_THRESHOLD_OVERRIDE:
        return float(DRIFT_THRESHOLD_OVERRIDE), "env"
    if CALIBRATION_FILE.exists():
        return float(json.loads(CALIBRATION_FILE.read_text())["threshold"]), "calibrated"
    return 0.25, "default"


def _confirm_drift(hist: list[dict], window_end: str, above: list[str],
                   train_end: str | None) -> tuple[list[str], list[str]]:
    """Split stores above threshold into (confirmed, already_learned).

    A store is confirmed when it was also above threshold in the latest earlier
    weekly window (>= 7 days before this one): one noisy week should not
    trigger a retrain. A drift episode that began on or before the champion's
    training cut-off is already in its training data, so the retrain it caused
    has handled it: it is reported, but does not request another retrain.
    The level-relative features take ~28 days to settle after a level shift.
    """
    cutoff = pd.Timestamp(window_end) - pd.Timedelta(days=7)
    earlier = [h for h in hist if pd.Timestamp(h["window_end"]) <= cutoff]
    previous = set(earlier[-1]["drifted"]) if earlier else set()
    confirmed, learned = [], []
    for store in above:
        if store not in previous:
            continue
        # Walk back to the first window of this store's current episode.
        start = window_end
        for h in reversed(earlier):
            if store not in h["drifted"]:
                break
            start = h["window_end"]
        if train_end and pd.Timestamp(start) <= pd.Timestamp(train_end) + pd.Timedelta(days=7):
            learned.append(store)
        else:
            confirmed.append(store)
    return sorted(confirmed), sorted(learned)


def check_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Per-store PSI of the latest inference features vs a same-season reference.

    A store only counts as drifted when it exceeds the threshold in two
    distinct weekly windows in a row: one noisy week (a holiday shifting
    weekday, a promotion cluster) should not trigger a retrain.
    """
    if current.empty or len(current) < MIN_DRIFT_ROWS:
        return {"status": "insufficient_data", "rows": int(len(current))}
    threshold, source = drift_threshold()
    cur = current.rename(columns={"target_date": "date"})
    by_store = windowed_psi(reference, cur, DRIFT_MONITORED_COLS)
    if not by_store:
        return {"status": "insufficient_data", "rows": int(len(current))}
    worst = max(by_store, key=lambda s: by_store[s]["max"])
    window_end = str(cur["date"].max().date())
    above = sorted(s for s, v in by_store.items() if v["max"] > threshold)
    hist = json.loads(DRIFT_HISTORY.read_text()) if DRIFT_HISTORY.exists() else []
    hist = [h for h in hist if h["window_end"] != window_end]
    confirmed, learned = _confirm_drift(hist, window_end, above, _champion_state().get("train_end"))
    hist.append({"window_end": window_end, "drifted": above})
    DRIFT_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    DRIFT_HISTORY.write_text(json.dumps(hist[-60:], indent=1))
    feature_max = {c: max(v["scores"][c] for v in by_store.values()) for c in DRIFT_MONITORED_COLS}
    return {
        "status": "ok",
        "rows": int(len(current)),
        "window": f"{cur['date'].min().date()}..{cur['date'].max().date()}",
        "psi": feature_max,
        "psi_by_store": {s: v["max"] for s, v in by_store.items()},
        "max_psi": by_store[worst]["max"],
        "max_feature": by_store[worst]["feature"],
        "max_store": worst,
        "stores_above_threshold": above,
        "drifted_stores": confirmed,
        "drift_already_learned": learned,
        "drift": bool(confirmed),
        "threshold": threshold,
        "threshold_source": source,
    }


def check_performance(points: pd.DataFrame, actuals: pd.DataFrame, baseline: float | None) -> dict:
    """Degraded if live MAPE overall, or in any single store, exceeds the backtest by PERF_DEGRADATION."""
    perf = live_performance(points, actuals, PERF_WINDOW_DAYS)
    champ = perf.get("champion", {"n": 0})
    limit = baseline * (1 + PERF_DEGRADATION) if baseline else None
    degraded_stores: list[str] = []
    if limit and champ.get("n", 0) >= MIN_PERF_POINTS:
        degraded_stores = [s for s, v in champ.get("mape_by_store", {}).items() if v > limit]
        if champ["mape"] > limit:
            degraded_stores = degraded_stores or ["all"]
    perf.update(baseline_mape=baseline, degradation_limit=limit,
                degraded_stores=degraded_stores, degraded=bool(degraded_stores))
    return perf


def push_metrics(drift: dict, perf: dict) -> None:
    M.drift_rows_evaluated.set(drift.get("rows", 0))
    if drift.get("status") == "ok":
        for feat, score in drift["psi"].items():
            M.feature_psi.labels(feature_name=feat).set(score)
        M.drift_max_psi.set(drift["max_psi"])
        M.drift_detected.set(1.0 if drift["drift"] else 0.0)
    for role in ("champion", "shadow"):
        s = perf.get(role)
        if not s or not s.get("n"):
            continue
        M.live_points_evaluated.labels(role=role).set(s["n"])
        M.live_bias.labels(role=role).set(s["bias"])
        M.live_interval_coverage.labels(role=role).set(s["coverage"])
        M.live_mape.labels(role=role, store_id="all").set(s["mape"])
        for store, v in s.get("mape_by_store", {}).items():
            M.live_mape.labels(role=role, store_id=store).set(v)


def update_retrain_flag(drift: dict, perf: dict) -> dict:
    reasons = []
    if drift.get("drift"):
        reasons.append("drift")
    if perf.get("degraded"):
        reasons.append("performance")
    if reasons:
        flag = {
            "retrain_needed": True,
            "reasons": reasons,
            "triggered_at": datetime.now(tz=UTC).isoformat(),
            "max_psi": drift.get("max_psi"),
            "max_psi_feature": drift.get("max_feature"),
            "drifted_stores": drift.get("drifted_stores"),
            "psi_by_store": drift.get("psi_by_store"),
            "live_mape": perf.get("champion", {}).get("mape"),
            "degraded_stores": perf.get("degraded_stores"),
            "baseline_mape": perf.get("baseline_mape"),
        }
        already = RETRAIN_FLAG.exists() and json.loads(RETRAIN_FLAG.read_text()).get("retrain_needed")
        RETRAIN_FLAG.parent.mkdir(parents=True, exist_ok=True)
        RETRAIN_FLAG.write_text(json.dumps(flag, indent=2))
        if not already:
            for r in reasons:
                M.retrain_triggered.labels(reason=r).inc()
            log.warning("Retrain requested: %s", ", ".join(reasons))
        return flag
    return {"retrain_needed": False}


def run_check() -> dict:
    init_db()
    reference = pd.read_parquet(REFERENCE_PARQUET)
    reference["date"] = pd.to_datetime(reference["date"])
    drift = check_drift(reference, recent_features(DRIFT_WINDOW_DAYS))
    champ = _champion_state()
    points = forecast_points()
    if champ.get("version") and not points.empty:
        # Judge the champion we serve now, not forecasts made by a model it replaced.
        stale = (points["role"] == "champion") & (points["model_version"].astype(str) != str(champ["version"]))
        points = points[~stale]
    perf = check_performance(points, load_actuals(), champ.get("backtest_mape"))
    push_metrics(drift, perf)
    flag = update_retrain_flag(drift, perf)
    result = {"checked_at": datetime.now(tz=UTC).isoformat(),
              "drift": drift, "performance": perf, "retrain": flag}
    if drift.get("status") == "ok":
        state = "DRIFT" if drift["drift"] else ("watch" if drift["stores_above_threshold"] else "stable")
        log.info("Drift: max PSI %.2f (%s, %s) vs threshold %.2f -> %s", drift["max_psi"],
                 drift["max_store"], drift["max_feature"], drift["threshold"], state)
    else:
        log.info("Drift: %s (%d rows)", drift["status"], drift.get("rows", 0))
    champ = perf.get("champion", {})
    if champ.get("n"):
        log.info("Live MAPE %.2f%% on %d points (backtest %.2f%%)", champ["mape"] * 100,
                 champ["n"], (perf["baseline_mape"] or 0) * 100)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift + live performance monitor")
    parser.add_argument("--once", action="store_true", help="Run one check, print JSON, exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s")

    if args.once:
        print(json.dumps(run_check(), indent=2, default=str))
        return

    from prometheus_client import start_http_server

    start_http_server(PROMETHEUS_PORT)
    log.info("Monitor metrics on :%d/metrics, checking every %ds", PROMETHEUS_PORT, CHECK_INTERVAL)
    while True:
        try:
            run_check()
        except FileNotFoundError as exc:
            log.info("Waiting for prerequisites: %s", exc)
        except Exception:
            log.exception("Monitor check failed")
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
