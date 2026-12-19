"""Build the demo's starting state (run once, e.g. during the Docker build).

1. Simulate history (default 540 days: Jan 2022 -> late Jun 2023, which keeps
   the replayed weeks out of the noisy holiday season).
2. Train and register the first champion with the real training pipeline.
3. Warm up: replay a few weeks so the dashboard has live accuracy history.
4. Snapshot everything so visitors can reset the sandbox.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DAYS = int(os.getenv("DEMO_DAYS", "540"))
WARMUP_WEEKS = int(os.getenv("DEMO_WARMUP_WEEKS", "4"))


def main() -> None:
    home = Path(os.getenv("DEMO_HOME", ROOT / "demo" / "runtime")).resolve()
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True)
    os.environ["DEMO_HOME"] = str(home)

    import demo.app as demo_app  # chdir()s into DEMO_HOME and configures MLflow
    from src import simulate_data, train

    simulate_data.main(n_days=DAYS)
    train.main(["--fast", "--force-champion", "--optuna-trials", "10"])

    eng = demo_app.engine
    eng.state.startup()
    eng.event("start", f"Sandbox created: {DAYS} days of simulated history, first champion trained.")
    eng.advance(WARMUP_WEEKS)
    eng.snapshot()
    print(f"Demo state ready in {home} (snapshot: {eng.snapshot_dir})")


if __name__ == "__main__":
    main()
