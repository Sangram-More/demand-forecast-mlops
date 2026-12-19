"""End-to-end: simulate -> train -> serve-free shock -> retrain -> promote, on a local MLflow.

Slow (~1 min). Run with: pytest -m integration
"""

import json

import pytest

pytestmark = pytest.mark.integration


def test_train_register_and_promote(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)
    tracking = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    mlflow.set_tracking_uri(tracking)

    from src import promote, simulate_data, train

    simulate_data.main(n_days=500)
    first = train.main(["--fast", "--models", "xgboost", "--sku-limit", "3", "--optuna-trials", "2"])
    assert first["alias"] == "champion"
    assert 0 < first["metrics"]["mape"] < 0.5
    assert (tmp_path / "data/features/drift_calibration.json").exists()

    simulate_data.main(append=True, weeks=2, shock="S02:1.8")
    second = train.main(["--fast", "--models", "xgboost", "--sku-limit", "3"])
    assert second["alias"] == "challenger"

    decision = promote.main([])
    assert decision["decision"] in {"promote", "reject"}
    assert decision["method"] == "paired_out_of_sample"
    with open("data/promotion_log.jsonl") as fh:
        log = [json.loads(line) for line in fh]
    assert log[-1]["new_version"] == second["version"]
