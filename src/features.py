"""FeatureStore class for consistent lag, rolling, and calendar feature generation at train and inference time."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES_DIR = Path("data/features")
STATE_FILE = FEATURES_DIR / "feature_store_state.json"

# Must stay in sync with simulate_data.py
US_HOLIDAYS: list[tuple[int, int]] = [
    (1, 1),   # New Year's Day
    (2, 14),  # Valentine's Day
    (7, 4),   # Independence Day
    (9, 2),   # Labor Day (approx)
    (10, 31), # Halloween
    (11, 28), # Thanksgiving (approx)
    (12, 25), # Christmas
    (12, 31), # New Year's Eve
]

LAG_DAYS = [7, 14, 28]
ROLLING_WINDOWS = [7, 28]

# Feature columns produced by transform() — used by downstream code
LAG_COLS = [f"lag_{l}" for l in LAG_DAYS]
ROLLING_COLS = ["rolling_mean_7", "rolling_mean_28", "rolling_std_7"]
CALENDAR_COLS = ["day_of_week", "week_of_year", "month", "is_weekend", "is_month_end", "days_to_holiday"]
ENTITY_COLS = ["sku_id_encoded", "store_id_encoded"]
FEATURE_COLS = LAG_COLS + ROLLING_COLS + CALENDAR_COLS + ENTITY_COLS


class FeatureStore:
    """Consistent feature generation for training and inference.

    fit() learns entity encodings from training data and saves state.
    transform() is deterministic: given the same input rows it always
    produces identical features, whether called on a 14 000-row training
    batch or a 29-row inference context (28 history rows + 1 target row).

    Lag / rolling features require at least 28 prior rows per SKU+store
    group.  Rows that lack sufficient history (warm-up rows) are dropped
    from the output.  For inference, pass 28+ history rows together with
    the target row; only the final row will survive the warm-up filter.
    """

    def __init__(self, state_path: Path = STATE_FILE) -> None:
        self.state_path = Path(state_path)
        self._sku_map: dict[str, int] = {}
        self._store_map: dict[str, int] = {}
        self._fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "FeatureStore":
        """Learn entity encodings from df and persist state to disk."""
        self._sku_map = {v: i for i, v in enumerate(sorted(df["sku_id"].unique()))}
        self._store_map = {v: i for i, v in enumerate(sorted(df["store_id"].unique()))}
        self._fitted = True
        self._save_state()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df with all feature columns appended.

        Warm-up rows (first 28 per SKU+store group) are dropped so every
        returned row has fully-populated lag and rolling features.
        Unknown sku_id / store_id values (unseen at fit time) are encoded as -1.
        """
        if not self._fitted:
            self._load_state()

        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        out = out.sort_values(["sku_id", "store_id", "date"]).reset_index(drop=True)

        grp = out.groupby(["sku_id", "store_id"])

        # --- Lag features -------------------------------------------
        for lag in LAG_DAYS:
            out[f"lag_{lag}"] = grp["demand"].shift(lag)

        # --- Rolling statistics (on lag-1 demand to avoid leakage) ---
        # shift(1) inside each group so the current row's demand is never
        # visible to the rolling window.
        out["_d_lag1"] = grp["demand"].shift(1)
        lag1_grp = out.groupby(["sku_id", "store_id"])["_d_lag1"]
        out["rolling_mean_7"] = lag1_grp.transform(
            lambda s: s.rolling(7, min_periods=7).mean()
        )
        out["rolling_mean_28"] = lag1_grp.transform(
            lambda s: s.rolling(28, min_periods=28).mean()
        )
        out["rolling_std_7"] = lag1_grp.transform(
            lambda s: s.rolling(7, min_periods=7).std()
        )
        out.drop(columns=["_d_lag1"], inplace=True)

        # --- Calendar features (no historical data needed) -----------
        dt = out["date"].dt
        out["day_of_week"] = dt.dayofweek.astype(int)
        out["week_of_year"] = dt.isocalendar().week.astype(int)
        out["month"] = dt.month.astype(int)
        out["is_weekend"] = (dt.dayofweek >= 5).astype(int)
        out["is_month_end"] = dt.is_month_end.astype(int)
        out["days_to_holiday"] = _days_to_nearest_holiday(out["date"])

        # --- Entity encodings ----------------------------------------
        out["sku_id_encoded"] = (
            out["sku_id"].map(self._sku_map).fillna(-1).astype(int)
        )
        out["store_id_encoded"] = (
            out["store_id"].map(self._store_map).fillna(-1).astype(int)
        )

        # --- Drop warm-up rows (NaN lags from start of each group) ---
        out = out.dropna(subset=LAG_COLS + ROLLING_COLS).reset_index(drop=True)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on df then transform df."""
        return self.fit(df).transform(df)

    def load(self) -> "FeatureStore":
        """Load persisted state for inference (no training data required)."""
        self._load_state()
        return self

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps({"sku_map": self._sku_map, "store_map": self._store_map}, indent=2)
        )

    def _load_state(self) -> None:
        if not self.state_path.exists():
            raise FileNotFoundError(
                f"FeatureStore state not found at {self.state_path}. "
                "Call fit() on training data first."
            )
        state = json.loads(self.state_path.read_text())
        self._sku_map = state["sku_map"]
        self._store_map = state["store_map"]
        self._fitted = True


# ------------------------------------------------------------------
# Module-level helper
# ------------------------------------------------------------------

def _days_to_nearest_holiday(dates: pd.Series) -> np.ndarray:
    """Return int array: days to the nearest US holiday for each date.

    Scans year-1 through year+1 relative to each row's year so dates near
    Jan 1 or Dec 31 correctly find the nearer adjacent-year holiday.
    """
    if len(dates) == 0:
        return np.array([], dtype=np.int32)

    ts = pd.to_datetime(dates).values.astype("datetime64[D]")
    min_dist = np.full(len(ts), np.iinfo(np.int32).max, dtype=np.int32)

    years = set(pd.to_datetime(dates).dt.year.tolist())
    for year in range(min(years) - 1, max(years) + 2):
        for month, day in US_HOLIDAYS:
            try:
                h = np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D")
                # timedelta64[D].astype(int32) gives signed day count
                dist = np.abs((ts - h).astype(np.int32))
                min_dist = np.minimum(min_dist, dist)
            except (ValueError, OverflowError):
                pass  # skip invalid calendar dates (e.g., Feb 30)

    return min_dist
