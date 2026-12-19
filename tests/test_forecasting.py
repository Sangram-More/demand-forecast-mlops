"""Shared forecasters: horizon handling, leakage, and conformal intervals."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting import ConformalIntervals, future_frame


def _origin(raw_df):
    return raw_df["date"].max() - pd.Timedelta(days=20)


@pytest.mark.parametrize("horizon", [1, 7, 10, 21])
def test_gbm_returns_every_step(raw_df, gbm_forecaster, horizon):
    preds = gbm_forecaster.predict(raw_df, _origin(raw_df), horizon)
    n_series = raw_df.groupby(["sku_id", "store_id"]).ngroups
    assert len(preds) == n_series * horizon
    assert sorted(preds["step"].unique()) == list(range(1, horizon + 1))
    assert (preds["yhat"] >= 0).all()


def test_no_leakage_from_future_rows(raw_df, gbm_forecaster):
    """Data on or after the origin must not influence the forecast."""
    origin = _origin(raw_df)
    base = gbm_forecaster.predict(raw_df, origin, 7)
    poisoned = raw_df.copy()
    poisoned.loc[poisoned["date"] >= origin, "demand"] = 10**6
    alt = gbm_forecaster.predict(poisoned, origin, 7)
    np.testing.assert_allclose(base["yhat"].to_numpy(), alt["yhat"].to_numpy())


def test_planned_promotion_changes_forecast(raw_df, gbm_forecaster):
    origin = _origin(raw_df)
    s = raw_df[(raw_df.sku_id == "SKU_001") & (raw_df.store_id == "S01")]
    plan = future_frame(s, origin, 7)[["sku_id", "store_id", "date", "price", "promotion_flag"]]
    plan["promotion_flag"] = 1
    plan["price"] *= 0.8
    base = gbm_forecaster.predict(s, origin, 7)
    promo = gbm_forecaster.predict(s, origin, 7, planned=plan)
    assert promo["yhat"].sum() != pytest.approx(base["yhat"].sum())


def test_future_frame_defaults(raw_df):
    origin = _origin(raw_df)
    fut = future_frame(raw_df[raw_df["date"] < origin], origin, 5)
    assert (fut["promotion_flag"] == 0).all()
    assert fut["price"].notna().all()
    assert fut["demand"].isna().all()


def test_conformal_coverage_close_to_nominal():
    rng = np.random.default_rng(1)
    n = 4000
    y = rng.uniform(50, 500, n)
    yhat = y * np.exp(rng.normal(0, 0.2, n))
    res = pd.DataFrame({"step": rng.integers(1, 8, n), "y": y, "yhat": yhat})
    cal, test = res.iloc[:2000], res.iloc[2000:]
    ci = ConformalIntervals.fit(cal, coverage=0.9)
    assert 0.87 <= ci.coverage_of(test) <= 0.93


def test_conformal_bands_and_extrapolation():
    ci = ConformalIntervals(coverage=0.9, q_by_step={1: 0.1, 7: 0.2})
    out = ci.apply(pd.DataFrame({"step": [1, 7, 14], "yhat": [100.0, 100.0, 100.0]}))
    assert (out["lower"] <= out["yhat"]).all() and (out["upper"] >= out["yhat"]).all()
    widths = (out["upper"] - out["lower"]).to_numpy()
    assert widths[0] < widths[1] < widths[2]
    assert ConformalIntervals.from_dict(ci.to_dict()).q_by_step == ci.q_by_step
