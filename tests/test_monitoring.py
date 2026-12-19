"""PSI drift scoring, threshold calibration, and live performance joins."""

import numpy as np
import pandas as pd

from monitoring.drift import calibrate_threshold, psi, seasonal_reference, windowed_psi
from monitoring.performance import live_performance, matured_points


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_psi_detects_shift_and_is_monotone():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    small = psi(ref, rng.normal(0.2, 1, 5000))
    large = psi(ref, rng.normal(1.5, 1, 5000))
    assert small < 0.1 < 0.25 < large


def test_psi_discrete_feature():
    ref = np.array([0] * 900 + [1] * 100)
    cur = np.array([0] * 500 + [1] * 500)
    assert psi(ref, cur) > 0.25


def _feature_history(days=800, shock_from=None):
    rng = np.random.default_rng(3)
    dates = pd.date_range("2022-01-01", periods=days)
    rows = []
    for store in ["S01", "S02"]:
        for d in dates:
            for _ in range(5):
                v = rng.normal(1.0, 0.1)
                if shock_from is not None and store == "S02" and d >= shock_from:
                    v *= 1.8
                rows.append({"date": d, "store_id": store, "f": v})
    return pd.DataFrame(rows)


def test_seasonal_reference_uses_previous_year():
    hist = _feature_history()
    ref = seasonal_reference(hist, pd.Timestamp("2023-06-01"), pd.Timestamp("2023-06-14"))
    assert ref["date"].min() >= pd.Timestamp("2022-05-12")
    assert ref["date"].max() <= pd.Timestamp("2022-07-06")


def test_calibrated_threshold_flags_only_the_shocked_store():
    hist = _feature_history(days=800)
    cal = calibrate_threshold(hist[hist["date"] < "2024-01-01"], ["f"])
    assert cal["method"] == "empirical_null" and cal["n_windows"] > 10
    shocked = _feature_history(days=800, shock_from=T("2024-02-20"))
    cur = shocked[(shocked["date"] >= "2024-02-20") & (shocked["date"] < "2024-03-05")]
    by_store = windowed_psi(shocked[shocked["date"] < "2024-02-20"], cur, ["f"])
    assert by_store["S02"]["max"] > cal["threshold"]
    assert by_store["S01"]["max"] < by_store["S02"]["max"]


T = pd.Timestamp


def _points():
    base = dict(sku_id="A", store_id="S01", model_type="xgboost", lower=80.0, upper=120.0)
    return pd.DataFrame([
        dict(base, request_id=1, origin_date=T("2024-01-01"), target_date=T("2024-01-03"),
             step=3, yhat=90.0, model_version="1", role="champion"),
        dict(base, request_id=2, origin_date=T("2024-01-02"), target_date=T("2024-01-03"),
             step=2, yhat=100.0, model_version="1", role="champion"),
        dict(base, request_id=3, origin_date=T("2024-01-02"), target_date=T("2024-01-03"),
             step=2, yhat=110.0, model_version="2", role="shadow"),
        dict(base, request_id=4, origin_date=T("2024-01-02"), target_date=T("2024-02-01"),
             step=30, yhat=50.0, model_version="1", role="champion"),
    ])


ACTUALS = pd.DataFrame({"sku_id": ["A"], "store_id": ["S01"],
                        "date": [T("2024-01-03")], "demand": [100.0]})


def test_matured_points_keep_latest_origin_and_skip_unmatured():
    m = matured_points(_points(), ACTUALS)
    champ = m[m["role"] == "champion"]
    assert len(champ) == 1 and champ["yhat"].iloc[0] == 100.0


def test_live_performance_pairs_champion_and_shadow():
    perf = live_performance(_points(), ACTUALS)
    assert perf["champion"]["mape"] == 0.0
    assert np.isclose(perf["shadow"]["mape"], 0.10)
    assert perf["shadow_version"] == "2"
    assert perf["champion"]["coverage"] == 1.0


def test_drift_needs_two_windows_and_ignores_episodes_the_champion_learned():
    from monitoring.monitor import _confirm_drift

    hist = [{"window_end": "2024-02-23", "drifted": []},
            {"window_end": "2024-03-01", "drifted": ["S02"]}]
    # S02 above twice in a row, episode started after training: confirmed.
    assert _confirm_drift(hist, "2024-03-08", ["S02", "S03"], "2024-01-31") == (["S02"], [])
    # Same episode, but the champion was retrained on data up to 2024-03-01.
    assert _confirm_drift(hist, "2024-03-08", ["S02"], "2024-03-01") == ([], ["S02"])
    # A single window above threshold is never enough.
    assert _confirm_drift(hist[:1], "2024-03-01", ["S02"], None) == ([], [])
