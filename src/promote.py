"""Champion/challenger promotion, compared on the same data neither model has seen.

Comparing the challenger's fresh backtest MAPE with the MAPE the champion
recorded months ago is apples to oranges: different weeks, different
difficulty. Instead this script:

1. Reads the challenger's rolling-origin backtest residuals (MLflow artifact).
2. Keeps only origins *after* the champion's training cut-off (`train_end`
   tag), i.e. weeks that are out-of-sample for both models.
3. Re-runs the champion on exactly those origins with today's data.
4. Promotes if the challenger's MAPE on the paired points is better by more
   than the relative threshold.
5. Otherwise looks at online evidence: if the challenger has been running in
   shadow mode and beat the champion on enough matured live forecasts (same
   series, same days), it is promoted on that basis. If neither holds, the
   challenger keeps its alias and keeps collecting shadow evidence.

Every decision is appended to data/promotion_log.jsonl and tagged on the
model versions in the registry.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

REGISTRY_NAME = os.getenv("MODEL_REGISTRY_NAME", "demand-forecast")
PROMOTION_LOG = Path("data/promotion_log.jsonl")
DEFAULT_THRESHOLD = float(os.getenv("MAPE_IMPROVEMENT_THRESHOLD", "0.02"))
MIN_SHADOW_POINTS = int(os.getenv("MIN_SHADOW_POINTS", "300"))
KEY = ["sku_id", "store_id", "date"]

logging.getLogger("mlflow").setLevel(logging.ERROR)


def _mape(df: pd.DataFrame) -> float:
    d = df[df["y"] > 0]
    return float(((d["y"] - d["yhat"]).abs() / d["y"]).mean())


def _version_for_run(client, run_id: str) -> str | None:
    for v in client.search_model_versions(f"name='{REGISTRY_NAME}'"):
        if v.run_id == run_id:
            return str(v.version)
    return None


def _residuals_for_version(client, version) -> tuple[pd.DataFrame, dict]:
    import mlflow

    run = client.get_run(version.run_id)
    path = mlflow.artifacts.download_artifacts(run_id=version.run_id,
                                               artifact_path="backtest_residuals.parquet")
    res = pd.read_parquet(path)
    res["date"] = pd.to_datetime(res["date"])
    res["origin"] = pd.to_datetime(res["origin"])
    return res, dict(run.data.metrics)


def shadow_evidence(challenger_version: str) -> dict | None:
    """Live champion-vs-shadow MAPE on identical matured forecasts, if available."""
    try:
        from monitoring.monitor import load_actuals
        from monitoring.performance import live_performance
        from monitoring.prediction_store import forecast_points

        perf = live_performance(forecast_points(), load_actuals(), window_days=28)
    except Exception:
        return None
    shadow, champ = perf.get("shadow"), perf.get("champion_paired")
    if not shadow or not champ or perf.get("shadow_version") != str(challenger_version):
        return None
    rel = (champ["mape"] - shadow["mape"]) / champ["mape"] if champ["mape"] > 0 else 0.0
    return {"n": shadow["n"], "champion_mape": champ["mape"], "shadow_mape": shadow["mape"],
            "relative_improvement": rel}


def log_promotion_event(event: dict) -> None:
    PROMOTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": datetime.now(tz=UTC).isoformat(),
             "registry_name": REGISTRY_NAME, **event}
    with open(PROMOTION_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


def promote_if_better(challenger_version: str | None = None,
                      challenger_run_id: str | None = None,
                      improvement_threshold: float = DEFAULT_THRESHOLD) -> dict:
    from mlflow import MlflowClient

    from src.forecasting import load_registered
    from src.train import backtest, load_raw

    client = MlflowClient()
    if challenger_version is None and challenger_run_id:
        challenger_version = _version_for_run(client, challenger_run_id)
    if challenger_version is None:
        try:
            challenger_version = str(client.get_model_version_by_alias(REGISTRY_NAME, "challenger").version)
        except Exception:
            print("No challenger to evaluate.")
            return {"decision": "none"}
    chal = client.get_model_version(REGISTRY_NAME, challenger_version)

    def promote(reason: str, extra: dict) -> dict:
        client.set_registered_model_alias(REGISTRY_NAME, "champion", challenger_version)
        with contextlib.suppress(Exception):
            client.delete_registered_model_alias(REGISTRY_NAME, "challenger")
        client.set_model_version_tag(REGISTRY_NAME, challenger_version, "promoted_at",
                                     datetime.now(tz=UTC).isoformat())
        event = {"decision": "promote", "reason": reason, "new_version": challenger_version, **extra}
        log_promotion_event(event)
        print(f"PROMOTED v{challenger_version} to champion ({reason})")
        return event

    try:
        champ_mv = client.get_model_version_by_alias(REGISTRY_NAME, "champion")
    except Exception:
        return promote("no_existing_champion", {"old_version": None})
    if str(champ_mv.version) == challenger_version:
        print("Challenger is already the champion.")
        return {"decision": "none"}

    try:
        champion = load_registered(REGISTRY_NAME, "champion")
    except Exception as exc:
        return promote("champion_incompatible", {"old_version": str(champ_mv.version), "error": str(exc)})

    chal_res, chal_metrics = _residuals_for_version(client, chal)
    champ_train_end = pd.Timestamp(champ_mv.tags.get("train_end", "1900-01-01"))
    origins = sorted(o for o in chal_res["origin"].unique() if pd.Timestamp(o) > champ_train_end)

    if origins:
        raw = load_raw()
        champ_res = backtest(lambda o: champion.forecaster, raw, list(pd.to_datetime(origins)))
        chal_sub = chal_res[chal_res["origin"].isin(origins)]
        paired = chal_sub[KEY + ["y", "yhat"]].merge(
            champ_res[KEY + ["yhat"]], on=KEY, suffixes=("_chal", "_champ"))
        new_mape = _mape(paired.rename(columns={"yhat_chal": "yhat"}))
        old_mape = _mape(paired.rename(columns={"yhat_champ": "yhat"}))
        method = "paired_out_of_sample"
        n_points = len(paired)
        last_day = pd.Timestamp(origins[-1]) + pd.Timedelta(days=6)
        window = f"{pd.Timestamp(origins[0]).date()}..{last_day.date()}"
    else:
        # Champion has already seen every holdout week: fall back to recorded backtests
        new_mape = chal_metrics["mape"]
        old_mape = champion.metrics.get("mape", float("inf"))
        method = "recorded_backtest"
        n_points = None
        window = None

    rel = (old_mape - new_mape) / old_mape if old_mape > 0 else 0.0
    extra = {"old_version": champion.version, "old_model_type": champion.model_type,
             "new_model_type": chal.tags.get("model_type"), "old_mape": old_mape,
             "new_mape": new_mape, "relative_improvement": rel,
             "improvement_threshold": improvement_threshold, "method": method,
             "n_points": n_points, "window": window}
    print(f"  Champion   v{champion.version} ({champion.model_type})  MAPE={old_mape:.4f}")
    print(f"  Challenger v{challenger_version} ({chal.tags.get('model_type')})  MAPE={new_mape:.4f}")
    print(f"  Method: {method}  window={window}  points={n_points}  "
          f"rel. improvement={rel:+.2%} (threshold {improvement_threshold:.0%})")

    shadow = shadow_evidence(challenger_version)
    extra["shadow"] = shadow
    if shadow:
        print(f"  Shadow evidence: {shadow['n']} live points, champion {shadow['champion_mape']:.4f} "
              f"vs challenger {shadow['shadow_mape']:.4f} ({shadow['relative_improvement']:+.2%})")

    if rel > improvement_threshold:
        return promote("better_out_of_sample" if origins else "better_recorded_backtest", extra)
    if shadow and shadow["n"] >= MIN_SHADOW_POINTS and shadow["relative_improvement"] > improvement_threshold:
        return promote("better_in_shadow", extra)

    event = {"decision": "reject", "reason": "insufficient_improvement",
             "new_version": challenger_version, **extra}
    log_promotion_event(event)
    client.set_model_version_tag(REGISTRY_NAME, challenger_version, "promotion_decision", "rejected")
    print(f"REJECTED: champion v{champion.version} stays; v{challenger_version} remains in shadow mode")
    return event


def main(argv: list[str] | None = None) -> dict:
    import mlflow

    p = argparse.ArgumentParser(description="Champion/challenger promotion")
    p.add_argument("--challenger-run-id", help="MLflow run id of the registered challenger")
    p.add_argument("--challenger-version", help="Registry version (default: @challenger alias)")
    p.add_argument("--improvement-threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="Minimum relative MAPE improvement (default 0.02 = 2%%)")
    a = p.parse_args(argv)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    return promote_if_better(a.challenger_version, a.challenger_run_id, a.improvement_threshold)


if __name__ == "__main__":
    main()
