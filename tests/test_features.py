"""Unit tests for the FeatureStore class in src/features.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.features import FEATURE_COLS, FeatureStore


@pytest.fixture()
def small_df() -> pd.DataFrame:
    """60 days of synthetic demand for 1 SKU × 1 store."""
    dates = pd.date_range("2023-01-01", periods=60, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "date": dates,
            "sku_id": "SKU_001",
            "store_id": "S01",
            "demand": rng.integers(50, 200, size=60).astype(float),
            "price": 9.99,
            "promotion_flag": 0,
        }
    )


@pytest.fixture()
def fitted_store(small_df) -> FeatureStore:
    fs = FeatureStore(state_path=Path("tests/.test_feature_state.json"))
    fs.fit(small_df)
    return fs


def test_feature_cols_count():
    assert len(FEATURE_COLS) == 14


def test_fit_transform_shape(small_df, fitted_store):
    out = fitted_store.transform(small_df)
    # First 28 rows are warmup and dropped
    assert len(out) == 60 - 28
    assert set(FEATURE_COLS).issubset(out.columns)


def test_no_nulls_after_transform(small_df, fitted_store):
    out = fitted_store.transform(small_df)
    assert out[FEATURE_COLS].isnull().sum().sum() == 0


def test_inference_single_row(small_df, fitted_store):
    """Pass 29 rows (28 history + 1 target); exactly 1 row should survive."""
    inference_df = small_df.tail(29).copy()
    out = fitted_store.transform(inference_df)
    assert len(out) == 1


def test_entity_encoding_known(small_df, fitted_store):
    out = fitted_store.transform(small_df)
    assert (out["sku_id_encoded"] >= 0).all()
    assert (out["store_id_encoded"] >= 0).all()


def test_entity_encoding_unknown(small_df, fitted_store):
    unknown_df = small_df.copy()
    unknown_df["sku_id"] = "UNKNOWN_SKU"
    out = fitted_store.transform(unknown_df)
    assert (out["sku_id_encoded"] == -1).all()


def test_lag_7_values(small_df, fitted_store):
    out = fitted_store.transform(small_df).reset_index(drop=True)
    raw = small_df.reset_index(drop=True)
    # For the first surviving row (index 28), lag_7 should equal demand at index 28-7=21
    first_out = out.iloc[0]
    expected_lag7 = raw.loc[28 - 7, "demand"]
    assert abs(first_out["lag_7"] - expected_lag7) < 1e-6


def test_weekend_flag(small_df, fitted_store):
    out = fitted_store.transform(small_df)
    for _, row in out.iterrows():
        expected = int(pd.Timestamp(row["date"]).dayofweek >= 5)
        assert row["is_weekend"] == expected
