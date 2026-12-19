"""FeatureStore: shapes, leakage guarantees, encodings and target transform."""

import numpy as np
import pandas as pd

from src.features import (
    DRIFT_MONITORED_COLS,
    FEATURE_COLS,
    MIN_HISTORY,
    MIN_LAG,
    FeatureStore,
    from_target,
    to_target,
)


def _one_series(raw_df):
    return raw_df[(raw_df.sku_id == "SKU_001") & (raw_df.store_id == "S01")].reset_index(drop=True)


def test_all_feature_columns_present_without_nulls(raw_df, feature_store):
    out = feature_store.transform(raw_df)
    assert set(FEATURE_COLS).issubset(out.columns)
    assert out[FEATURE_COLS].isnull().sum().sum() == 0
    assert set(DRIFT_MONITORED_COLS).issubset(FEATURE_COLS)


def test_warmup_rows_dropped(raw_df, feature_store):
    s = _one_series(raw_df)
    assert len(feature_store.transform(s)) == len(s) - MIN_HISTORY


def test_lag_values(raw_df, feature_store):
    s = _one_series(raw_df)
    out = feature_store.transform(s)
    first = out.iloc[0]
    assert first["lag_7"] == s.loc[MIN_HISTORY - 7, "demand"]
    assert first["lag_28"] == s.loc[MIN_HISTORY - 28, "demand"]
    expected = s["demand"].shift(MIN_LAG).rolling(28).mean().iloc[MIN_HISTORY]
    assert np.isclose(first["roll_mean_28"], expected)


def test_direct_horizon_no_dependence_on_last_week(raw_df, feature_store):
    """Features for day t must not change when demand in (t-7, t) changes.

    This is what lets a 7-day forecast use only observed inputs.
    """
    s = _one_series(raw_df).iloc[:200].copy()
    target_date = s["date"].iloc[-1]
    base = feature_store.transform(s)
    tampered = s.copy()
    tampered.loc[tampered.index[-MIN_LAG:], "demand"] = 99999  # last 7 days incl. target
    alt = feature_store.transform(tampered)
    cols = [c for c in FEATURE_COLS if c not in ("price", "price_ratio", "promotion_flag")]
    a = base[base.date == target_date][cols].to_numpy()
    b = alt[alt.date == target_date][cols].to_numpy()
    np.testing.assert_allclose(a, b)


def test_unknown_entities_encode_to_minus_one(raw_df, feature_store):
    s = _one_series(raw_df).assign(sku_id="NEW_SKU")
    assert (feature_store.transform(s)["sku_id_encoded"] == -1).all()


def test_calendar_flags(raw_df, feature_store):
    out = feature_store.transform(raw_df)
    assert (out["is_weekend"] == (out["date"].dt.dayofweek >= 5)).all()
    christmas = out[(out.date.dt.month == 12) & (out.date.dt.day == 25)]
    assert (christmas["is_event"] == 1).all() and (christmas["days_to_event"] == 0).all()


def test_target_round_trip(raw_df, feature_store):
    out = feature_store.transform(raw_df)
    np.testing.assert_allclose(from_target(to_target(out), out), out["demand"], rtol=1e-9)


def test_state_round_trip(feature_store):
    fs2 = FeatureStore.from_state(feature_store.to_state())
    assert fs2._sku_map == feature_store._sku_map


def test_state_version_mismatch_rejected(feature_store):
    import pytest

    state = dict(feature_store.to_state(), feature_set_version="1")
    with pytest.raises(ValueError):
        FeatureStore.from_state(state)


def test_inference_context_matches_training(raw_df, feature_store):
    """Training-serving parity: features from a short context equal those from full history."""
    s = _one_series(raw_df)
    full = feature_store.transform(s).set_index("date")
    ctx = s.iloc[-(MIN_HISTORY + 5):]
    short = feature_store.transform(ctx).set_index("date")
    pd.testing.assert_frame_equal(short[FEATURE_COLS], full.loc[short.index, FEATURE_COLS])
