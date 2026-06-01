"""Probe drift_by_columns structure in legacy Evidently API."""
import pandas as pd, numpy as np, json

from evidently.legacy.metric_preset import DataDriftPreset
from evidently.legacy.report import Report

ref = pd.DataFrame({"a": np.random.randn(200), "b": np.random.randn(200)*3, "c": np.random.randn(200)})
cur = pd.DataFrame({"a": np.random.randn(50)*0.5, "b": np.random.randn(50)*5, "c": np.random.randn(50)})

r = Report(metrics=[DataDriftPreset()])
r.run(reference_data=ref, current_data=cur)
d = r.as_dict()

for m in d["metrics"]:
    if m["metric"] == "DataDriftTable":
        by_col = m["result"]["drift_by_columns"]
        print("drift_by_columns sample:")
        for col, info in list(by_col.items())[:2]:
            print(f"  {col}: {json.dumps(info, default=str)[:300]}")

        dataset_drift = m["result"]["dataset_drift"]
        share = m["result"]["share_of_drifted_columns"]
        print(f"\ndataset_drift={dataset_drift}  share={share:.1%}")
