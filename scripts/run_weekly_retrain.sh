#!/usr/bin/env bash
# Weekly cycle: one new week of actuals, then retrain if the monitor asked for it.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/retrain.py --append-weeks 1 "$@"
