"""First-run setup for the Docker stack: data if missing, first champion if none.

Idempotent: safe to run on every `docker compose up`.
Env: BOOTSTRAP_FAST=1 trains only the gradient-boosting models with few trials.
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def has_champion() -> bool:
    """True/False from the registry; raises if MLflow itself is unreachable."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    try:
        MlflowClient().get_model_version_by_alias(os.getenv("MODEL_REGISTRY_NAME", "demand-forecast"),
                                                  "champion")
        return True
    except MlflowException as exc:
        if exc.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE", "NOT_FOUND"):
            return False
        raise


def main() -> None:
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    from src import simulate_data, train

    if not list(Path("data/raw").glob("store_*.parquet")):
        print("No data found: simulating 730 days ...")
        simulate_data.main()

    for _attempt in range(30):
        try:
            champion = has_champion()
            break
        except Exception as exc:  # MLflow still starting
            print(f"Waiting for MLflow ({exc}) ...")
            time.sleep(5)
    else:
        raise SystemExit("MLflow not reachable")

    if champion and Path("data/features/reference_distribution.parquet").exists():
        print("Champion already registered: nothing to do.")
        return

    args = ["--fast"] if os.getenv("BOOTSTRAP_FAST") == "1" else []
    print(f"Training the first champion {args or '(all models, ~5-10 min)'} ...")
    train.main(args + ["--force-champion"])


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
