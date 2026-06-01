"""Test promote_if_better() against the live MLflow registry."""
import os, sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:5000"

import mlflow
from mlflow import MlflowClient
from src.promote import get_champion_mape, evaluate_challenger, promote_if_better

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

# ── 1. Inspect current champion ──────────────────────────────────────────
result = get_champion_mape()
assert result is not None, "No champion found — run src/train.py first"
champion_mape, champion_version = result
print(f"Current champion: v{champion_version}  MAPE={champion_mape:.4f}")

# ── 2. Find a non-champion version for the challenger ────────────────────
versions = client.search_model_versions("name='demand-forecast'")
mv_champ = client.get_model_version_by_alias("demand-forecast", "champion")
other = next(
    (v for v in sorted(versions, key=lambda x: int(x.version))
     if v.version != mv_champ.version),
    None,
)
assert other is not None, "Need >= 2 registered versions"
challenger_run_id = other.run_id
challenger_mape = evaluate_challenger(challenger_run_id)
print(f"Challenger v{other.version}: run={challenger_run_id[:12]}  MAPE={challenger_mape:.4f}")

# ── 3. REJECT path: identical MAPE, standard 2% threshold ────────────────
print("\n--- Test 1: REJECT (same MAPE, threshold=2%) ---")
promoted = promote_if_better(challenger_run_id, improvement_threshold=0.02)
assert not promoted, "Expected rejection"
print("PASS: correctly rejected")

# ── 4. REJECT path: challenger slightly worse ─────────────────────────────
# Inject a fake run with higher MAPE to simulate a bad challenger
print("\n--- Test 2: REJECT (challenger is worse) ---")
with mlflow.start_run(run_name="_test_worse_challenger") as bad_run:
    mlflow.log_metrics({"mape": champion_mape * 1.10, "rmse": 999, "mae": 999, "bias": 0})
    mlflow.log_params({"model_type": "test"})
    bad_run_id = bad_run.info.run_id

promoted = promote_if_better(bad_run_id, improvement_threshold=0.02)
assert not promoted, "Expected rejection for a worse challenger"
print("PASS: correctly rejected worse challenger")

# ── 5. PROMOTE path: force with threshold=-1.0 (always promotes) ─────────
print("\n--- Test 3: PROMOTE (threshold=-1.0, forces promotion) ---")
promoted = promote_if_better(challenger_run_id, improvement_threshold=-1.0)
assert promoted, "Expected promotion with threshold=-1.0"
print("PASS: promotion executed")

# Restore original champion
client.set_registered_model_alias("demand-forecast", "champion", mv_champ.version)
print(f"Restored champion to v{mv_champ.version}")

# ── 6. Inspect the promotion log ─────────────────────────────────────────
from pathlib import Path
log_path = Path("data/promotion_log.jsonl")
events = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"\nPromotion log — last {min(5, len(events))} of {len(events)} events:")
for e in events[-5:]:
    imp = e["relative_improvement"]
    imp_str = f"{imp:.2%}" if abs(imp) < 1e9 else "inf"
    print(f"  {e['timestamp'][:19]}  {e['decision']:7}  "
          f"v{e['old_version']:>3} -> v{e['new_version']:<3}  "
          f"old={e['old_mape']:.4f}  new={e['new_mape']:.4f}  "
          f"rel={imp_str}")

# Verify required fields present
required = {"timestamp","decision","old_version","new_version",
            "old_mape","new_mape","delta_mape","relative_improvement",
            "improvement_threshold","registry_name"}
missing = required - set(events[-1].keys())
assert not missing, f"Log missing fields: {missing}"
print("\nAll required log fields present. Tests PASSED.")
