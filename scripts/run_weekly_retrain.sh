#!/bin/bash
# Placeholder: local end-to-end retraining script (simulate data → train → promote)
set -e
echo "=== Weekly retraining started at $(date) ==="
python src/simulate_data.py --append --weeks 1
python src/train.py --output-run-id /tmp/run_id.txt
python src/promote.py --challenger-run-id $(cat /tmp/run_id.txt)
echo "=== Retraining complete ==="
