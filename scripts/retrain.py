"""Retraining cycle: (optionally) ingest new actuals, retrain, champion/challenger, clear flag.

  python scripts/retrain.py                       # retrain only if data/retrain_flag.json says so
  python scripts/retrain.py --force               # retrain regardless
  python scripts/retrain.py --append-weeks 1      # simulate a new week of actuals first
  python scripts/retrain.py --append-weeks 2 --shock S02:1.8 --force

Exit code 0 for both "promoted" and "rejected": rejection is a normal outcome.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FLAG = Path("data/retrain_flag.json")


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--append-weeks", type=int, default=0)
    p.add_argument("--shock", help="STORE:MULT regime change for the appended weeks")
    p.add_argument("--force", action="store_true", help="Retrain even without a retrain flag")
    p.add_argument("--fast", action="store_true", help="Gradient-boosting models only, few trials")
    p.add_argument("--models", help="Comma-separated model subset")
    p.add_argument("--optuna-trials", type=int, help="Override the number of Optuna trials")
    a = p.parse_args(argv)

    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    from src import promote, simulate_data, train

    if a.append_weeks:
        simulate_data.main(append=True, weeks=a.append_weeks, shock=a.shock)

    flag = json.loads(FLAG.read_text()) if FLAG.exists() else {}
    if not (a.force or flag.get("retrain_needed")):
        print("No retrain flag set and --force not given: skipping retraining.")
        return {"decision": "skipped"}
    print(f"Retraining (reason: {', '.join(flag.get('reasons', [])) or 'forced'})")

    train_args = ((["--fast"] if a.fast else []) + (["--models", a.models] if a.models else [])
                  + (["--optuna-trials", str(a.optuna_trials)] if a.optuna_trials else []))
    result = train.main(train_args)
    decision = (promote.main(["--challenger-version", result["version"]])
                if result["alias"] == "challenger" else {"decision": "promote", "reason": "first_model"})

    FLAG.parent.mkdir(parents=True, exist_ok=True)
    FLAG.write_text(json.dumps({"retrain_needed": False, "cleared_at": datetime.now(tz=UTC).isoformat(),
                                "last_decision": decision.get("decision"),
                                "last_reason": decision.get("reason")}, indent=2))
    print(json.dumps({k: decision.get(k) for k in ("decision", "reason", "old_mape", "new_mape",
                                                   "relative_improvement", "method")}, default=str))
    return decision


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
