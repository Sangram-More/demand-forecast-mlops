"""Champion/challenger promotion logic: compare holdout MAPE and transition the better model to the champion alias."""

# Ensure project root is importable when run as script
import sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REGISTRY_NAME = os.getenv("MODEL_REGISTRY_NAME", "demand-forecast")
PROMOTION_LOG = Path("data/promotion_log.jsonl")
CHAMPION_ALIAS = "champion"

logging.getLogger("mlflow").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def get_champion_mape() -> tuple[float, str] | None:
    """Return (mape, version_number) for the current champion, or None if none exists."""
    try:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(REGISTRY_NAME, CHAMPION_ALIAS)
        run = client.get_run(mv.run_id)
        return float(run.data.metrics["mape"]), str(mv.version)
    except Exception:
        return None


def evaluate_challenger(challenger_run_id: str) -> float:
    """Return the holdout MAPE logged by the challenger's MLflow run."""
    client = MlflowClient()
    run = client.get_run(challenger_run_id)
    if "mape" not in run.data.metrics:
        raise ValueError(
            f"Run {challenger_run_id} has no 'mape' metric. "
            "Ensure it was produced by src/train.py."
        )
    return float(run.data.metrics["mape"])


def _find_registered_version(challenger_run_id: str) -> str | None:
    """Return the registered model version number for a given run_id, or None."""
    client = MlflowClient()
    # Search with run_id filter (MLflow 3.x supports this)
    try:
        versions = client.search_model_versions(
            f"name='{REGISTRY_NAME}' and run_id='{challenger_run_id}'"
        )
        if versions:
            return str(versions[0].version)
    except Exception:
        pass
    # Fallback: scan all versions
    for v in client.search_model_versions(f"name='{REGISTRY_NAME}'"):
        if v.run_id == challenger_run_id:
            return str(v.version)
    return None


def _register_challenger(challenger_run_id: str) -> str:
    """Register the challenger run's model artifact; return the new version number."""
    mv = mlflow.register_model(
        model_uri=f"runs:/{challenger_run_id}/model",
        name=REGISTRY_NAME,
    )
    return str(mv.version)


def _apply_champion_tags(version: str, run_id: str, mape: float) -> None:
    """Stamp standard tags on a newly promoted champion version."""
    client = MlflowClient()
    run = client.get_run(run_id)
    model_type = (
        run.data.params.get("model_type")
        or run.data.tags.get("model_type", "unknown")
    )
    client.set_model_version_tag(REGISTRY_NAME, version, "model_type", model_type)
    client.set_model_version_tag(REGISTRY_NAME, version, "mape", f"{mape:.4f}")
    client.set_model_version_tag(
        REGISTRY_NAME, version, "promoted_at",
        datetime.now(tz=timezone.utc).isoformat(),
    )
    client.set_model_version_tag(REGISTRY_NAME, version, "data_version", _git_hash())


def log_promotion_event(
    old_version: str,
    new_version: str,
    old_mape: float,
    new_mape: float,
    delta_mape: float,
    decision: str,
    relative_improvement: float,
    improvement_threshold: float,
) -> None:
    """Append one promotion/rejection record to data/promotion_log.jsonl."""
    PROMOTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "decision": decision,                          # "promote" | "reject"
        "old_version": old_version,
        "new_version": new_version,
        "old_mape": old_mape,
        "new_mape": new_mape,
        "delta_mape": delta_mape,                      # positive = challenger is better
        "relative_improvement": relative_improvement,  # (old - new) / old
        "improvement_threshold": improvement_threshold,
        "registry_name": REGISTRY_NAME,
    }
    with open(PROMOTION_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    print(f"  Logged '{decision}' to {PROMOTION_LOG}")


def promote_if_better(
    challenger_run_id: str,
    improvement_threshold: float = 0.02,
) -> bool:
    """Promote the challenger to 'champion' if its MAPE is threshold% better (relatively).

    Improvement condition:
        (champion_mape - challenger_mape) / champion_mape > improvement_threshold

    Returns True if promoted, False if rejected.
    Every call appends a record to data/promotion_log.jsonl regardless of outcome.
    """
    challenger_mape = evaluate_challenger(challenger_run_id)
    champion_result = get_champion_mape()

    # ── No existing champion: promote unconditionally ──────────────────────
    if champion_result is None:
        print("No current champion found — promoting challenger unconditionally.")
        challenger_version = (
            _find_registered_version(challenger_run_id)
            or _register_challenger(challenger_run_id)
        )
        client = MlflowClient()
        client.set_registered_model_alias(REGISTRY_NAME, CHAMPION_ALIAS, challenger_version)
        _apply_champion_tags(challenger_version, challenger_run_id, challenger_mape)

        log_promotion_event(
            old_version="none",
            new_version=challenger_version,
            old_mape=float("inf"),
            new_mape=challenger_mape,
            delta_mape=float("inf"),
            decision="promote",
            relative_improvement=float("inf"),
            improvement_threshold=improvement_threshold,
        )
        print(
            f"PROMOTED: v{challenger_version} is now champion  "
            f"(MAPE={challenger_mape:.4f})"
        )
        return True

    # ── Compare against existing champion ──────────────────────────────────
    champion_mape, champion_version = champion_result
    delta = champion_mape - challenger_mape
    relative_improvement = delta / champion_mape if champion_mape > 0 else 0.0

    print(f"  Champion  v{champion_version:>3}  MAPE={champion_mape:.4f}")
    print(
        f"  Challenger        MAPE={challenger_mape:.4f}  "
        f"(rel. improvement={relative_improvement:+.2%}  threshold={improvement_threshold:.2%})"
    )

    if relative_improvement > improvement_threshold:
        # ── Promote ────────────────────────────────────────────────────────
        challenger_version = (
            _find_registered_version(challenger_run_id)
            or _register_challenger(challenger_run_id)
        )
        client = MlflowClient()
        client.set_registered_model_alias(REGISTRY_NAME, CHAMPION_ALIAS, challenger_version)
        _apply_champion_tags(challenger_version, challenger_run_id, challenger_mape)

        log_promotion_event(
            old_version=champion_version,
            new_version=challenger_version,
            old_mape=champion_mape,
            new_mape=challenger_mape,
            delta_mape=delta,
            decision="promote",
            relative_improvement=relative_improvement,
            improvement_threshold=improvement_threshold,
        )
        print(
            f"PROMOTED: v{challenger_version} replaces v{champion_version}  "
            f"(MAPE {champion_mape:.4f} -> {challenger_mape:.4f}, "
            f"{relative_improvement:+.2%} improvement)"
        )
        return True

    else:
        # ── Reject ─────────────────────────────────────────────────────────
        challenger_version = _find_registered_version(challenger_run_id) or "unregistered"

        log_promotion_event(
            old_version=champion_version,
            new_version=challenger_version,
            old_mape=champion_mape,
            new_mape=challenger_mape,
            delta_mape=delta,
            decision="reject",
            relative_improvement=relative_improvement,
            improvement_threshold=improvement_threshold,
        )
        print(
            f"REJECTED: champion v{champion_version} unchanged  "
            f"(improvement {relative_improvement:+.2%} < threshold {improvement_threshold:.2%})"
        )
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "no-git"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(challenger_run_id: str, improvement_threshold: float = 0.02) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    print(f"Evaluating challenger run: {challenger_run_id}")
    promote_if_better(challenger_run_id, improvement_threshold)
    # Exit 0 always — rejection is a normal outcome, not a CI failure.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Promote challenger to champion if holdout MAPE improves by threshold."
    )
    parser.add_argument("--challenger-run-id", required=True,
                        help="MLflow run ID of the challenger model.")
    parser.add_argument("--improvement-threshold", type=float, default=0.02,
                        help="Minimum relative MAPE improvement to trigger promotion (default 0.02 = 2%%).")
    args = parser.parse_args()
    main(args.challenger_run_id, args.improvement_threshold)
