"""Shared fixtures: small synthetic dataset and a tiny trained GBM forecaster."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.simulate_data import _sku_seed, generate_sku_demand  # noqa: E402

SKUS = ["SKU_001", "SKU_002", "SKU_003"]
STORES = ["S01", "S02"]


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """400 days x 3 SKUs x 2 stores of simulated demand."""
    frames = [generate_sku_demand(s, st, 400, _sku_seed(s, st)) for s in SKUS for st in STORES]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def feature_store(raw_df):
    from src.features import FeatureStore

    return FeatureStore().fit(raw_df, persist=False)


@pytest.fixture(scope="session")
def gbm_forecaster(raw_df, feature_store):
    import xgboost as xgb

    from src.features import feature_matrix, to_target
    from src.forecasting import GBMForecaster

    feats = feature_store.transform(raw_df)
    model = xgb.XGBRegressor(n_estimators=60, max_depth=4, learning_rate=0.1, verbosity=0)
    model.fit(feature_matrix(feats), to_target(feats))
    return GBMForecaster(model, feature_store, "xgboost")


@pytest.fixture(scope="session")
def loaded_model(gbm_forecaster, feature_store):
    from src.forecasting import ConformalIntervals, LoadedModel

    intervals = ConformalIntervals(coverage=0.9, q_by_step={s: 0.1 + 0.01 * s for s in range(1, 8)})
    return LoadedModel(
        forecaster=gbm_forecaster, version="7", model_type="xgboost", run_id="run-test",
        metrics={"mape": 0.1, "wape": 0.1, "interval_coverage_90": 0.9, "mape_h1": 0.09},
        intervals=intervals, feature_store=feature_store,
    )


def rng():
    return np.random.default_rng(0)
