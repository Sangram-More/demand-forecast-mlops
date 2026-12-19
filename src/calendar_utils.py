"""Single source of truth for the retail event calendar.

Both the data simulator and the feature pipeline import from here, so the
holidays that create demand spikes are exactly the holidays the models see.
Moving dates (Labor Day, Thanksgiving, Black Friday) come from the `holidays`
package instead of fixed approximations.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

# Federal holidays that matter for retail demand (names as used by `holidays.US`)
_FEDERAL_EVENTS = {
    "New Year's Day": "new_year",
    "Independence Day": "independence_day",
    "Labor Day": "labor_day",
    "Thanksgiving Day": "thanksgiving",
    "Christmas Day": "christmas",
}

# Retail events that are not public holidays but drive demand
_FIXED_RETAIL_EVENTS = {
    (2, 14): "valentines_day",
    (10, 31): "halloween",
    (12, 31): "new_years_eve",
}


@lru_cache(maxsize=64)
def _events_for_year(year: int) -> tuple[tuple[date, str], ...]:
    events: dict[date, str] = {}
    for d, name in holidays.US(years=year).items():
        for federal_name, key in _FEDERAL_EVENTS.items():
            if name.startswith(federal_name):
                events[d] = key
    for (month, day), key in _FIXED_RETAIL_EVENTS.items():
        events[date(year, month, day)] = key
    thanksgiving = next((d for d, k in events.items() if k == "thanksgiving"), None)
    if thanksgiving is not None:
        events[thanksgiving + timedelta(days=1)] = "black_friday"
    return tuple(sorted(events.items()))


def retail_events(start_year: int, end_year: int) -> pd.DataFrame:
    """Return a DataFrame [date, event] for every retail event in the year range."""
    rows = [
        (pd.Timestamp(d), name)
        for year in range(start_year, end_year + 1)
        for d, name in _events_for_year(year)
    ]
    return pd.DataFrame(rows, columns=["date", "event"])


def event_dates(start_year: int, end_year: int) -> set[date]:
    """Set of calendar dates with a retail event."""
    return {
        d for year in range(start_year, end_year + 1) for d, _ in _events_for_year(year)
    }


def days_to_nearest_event(dates: pd.Series) -> np.ndarray:
    """Absolute distance in days from each date to the nearest retail event.

    Looks one year either side so late-December / early-January dates find
    the nearer event in the adjacent year.
    """
    if len(dates) == 0:
        return np.array([], dtype=np.int32)
    ts = pd.to_datetime(dates)
    years = ts.dt.year
    events = retail_events(int(years.min()) - 1, int(years.max()) + 1)["date"]
    ev = np.sort(events.values.astype("datetime64[D]").astype(np.int64))
    x = ts.values.astype("datetime64[D]").astype(np.int64)
    idx = np.searchsorted(ev, x)
    left = ev[np.clip(idx - 1, 0, len(ev) - 1)]
    right = ev[np.clip(idx, 0, len(ev) - 1)]
    return np.minimum(np.abs(x - left), np.abs(right - x)).astype(np.int32)


def is_event(dates: pd.Series) -> np.ndarray:
    ts = pd.to_datetime(dates)
    if len(ts) == 0:
        return np.array([], dtype=np.int8)
    evs = event_dates(int(ts.dt.year.min()), int(ts.dt.year.max()))
    return np.array([d.date() in evs for d in ts], dtype=np.int8)
