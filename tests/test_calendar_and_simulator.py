"""Retail calendar and simulator reproducibility."""

from datetime import date

import pandas as pd

from src.calendar_utils import days_to_nearest_event, event_dates, retail_events
from src.simulate_data import _sku_seed, generate_sku_demand


def test_moving_holidays_are_exact():
    ev = retail_events(2023, 2023).set_index("event")["date"]
    assert ev["thanksgiving"] == pd.Timestamp("2023-11-23")
    assert ev["black_friday"] == pd.Timestamp("2023-11-24")
    assert ev["labor_day"] == pd.Timestamp("2023-09-04")


def test_days_to_nearest_event_crosses_year_boundary():
    d = days_to_nearest_event(pd.Series(pd.to_datetime(["2023-12-30", "2024-01-02"])))
    assert list(d) == [1, 1]  # NYE 2023-12-31, New Year 2024-01-01


def test_seed_is_process_independent():
    import zlib
    assert _sku_seed("SKU_001", "S01") == zlib.crc32(b"SKU_001_S01")


def test_append_continuity():
    seed = _sku_seed("SKU_004", "S02")
    short = generate_sku_demand("SKU_004", "S02", 100, seed)
    long = generate_sku_demand("SKU_004", "S02", 107, seed)
    pd.testing.assert_frame_equal(short, long.iloc[:100])


def test_shock_applies_only_after_start():
    seed = _sku_seed("SKU_001", "S03")
    shock = [{"store_id": "S03", "multiplier": 2.0, "from_date": "2022-03-01"}]
    base = generate_sku_demand("SKU_001", "S03", 120, seed)
    shocked = generate_sku_demand("SKU_001", "S03", 120, seed, shock)
    before = base["date"] < "2022-03-01"
    assert (base.loc[before, "demand"] == shocked.loc[before, "demand"]).all()
    ratio = shocked.loc[~before, "demand"].sum() / base.loc[~before, "demand"].sum()
    assert 1.9 < ratio < 2.1


def test_events_drive_demand_spikes():
    seed = _sku_seed("SKU_002", "S02")
    df = generate_sku_demand("SKU_002", "S02", 365, seed)
    evs = event_dates(2022, 2022)
    is_ev = df["date"].dt.date.isin(evs)
    assert df.loc[is_ev, "demand"].mean() > df.loc[~is_ev, "demand"].mean()
    assert date(2022, 11, 24) in evs
