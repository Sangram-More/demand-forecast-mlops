"""Quick smoke-test for drift_detector.py."""
import os, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:5000"

from monitoring.drift_detector import (
    load_reference_distribution,
    load_recent_predictions,
    compute_drift,
    push_metrics,
    check_retrain_trigger,
)

ref = load_reference_distribution()
cur = load_recent_predictions(hours=48)
print(f"reference={len(ref)}, current={len(cur)}")

drift = compute_drift(ref, cur)
print(f"dataset_drift={drift['dataset_drift']}  share={drift['drift_share']:.1%}  psi={drift['psi']:.4f}")
for feat, score in sorted(drift["feature_scores"].items(), key=lambda x: -x[1])[:6]:
    print(f"  {feat:<30} {score:.4f}")

push_metrics(drift)
triggered = check_retrain_trigger(drift)
print(f"retrain_triggered={triggered}")
print("PASS")
