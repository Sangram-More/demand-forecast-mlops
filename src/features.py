"""FeatureStore: identical lag, rolling, price and calendar features at training and inference time.

Design choice: direct 7-day horizon
-----------------------------------
Every demand-derived feature looks back at least 7 days (lags 7/14/21/28 and
rolling windows computed on the 7-day-lagged series). For any forecast up to 7
days ahead, all inputs are therefore *observed* values, never the model's own
predictions. That removes recursive error compounding for the default horizon
and makes the offline backtest score exactly what production sees. Horizons
beyond 7 days are served recursively in 7-day blocks (see src/forecasting.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.calendar_utils import days_to_nearest_event, is_event

FEATURES_DIR = Path("data/features")
STATE_FILE = FEATURES_DIR / "feature_store_state.json"
FEATURE_SET_VERSION = "2"

MIN_LAG = 7  # direct-horizon length: no feature looks back less than this
LAG_DAYS = [7, 14, 21, 28]
LAG_COLS = [f"lag_{lag}" for lag in LAG_DAYS]
ROLLING_COLS = ["roll_mean_7", "roll_mean_28", "roll_std_7", "dow_mean_4w"]
# Level-relative versions: shape of recent demand independent of its scale
LEVEL_COL = "roll_mean_28"
REL_COLS = [f"{c}_rel" for c in LAG_COLS] + ["roll_mean_7_rel", "roll_cv_7"]
PRICE_COLS = ["price", "price_ratio", "promotion_flag"]
CALENDAR_COLS = [
    "day_of_week", "day_of_month", "week_of_year", "month",
    "is_weekend", "is_month_end", "days_to_event", "is_event",
]
ENTITY_COLS = ["sku_id_encoded", "store_id_encoded"]
FEATURE_COLS = LAG_COLS + ROLLING_COLS + REL_COLS + PRICE_COLS + CALENDAR_COLS + ENTITY_COLS

# Drift is measured on the level-relative lags: the *shape* of recent demand
# (e.g. "last week was 1.8x the 4-week level"). Absolute levels move with
# seasonality and would alarm every December; calendar/entity columns depend
# only on what was requested; price/promotion at inference are planned inputs.
DRIFT_MONITORED_COLS = [f"{c}_rel" for c in LAG_COLS]

# Rows of history a series needs before its first fully-featured row
MIN_HISTORY = MIN_LAG + 28 - 1


class FeatureStore:
    """Consistent feature generation for training and inference.

    fit() learns entity encodings. transform() is deterministic: given the same
    rows it produces identical features whether called on a 40k-row training
    frame or on a 63-row inference context. The fitted state is small and is
    logged inside every MLflow model run, so each model version carries the
    exact encodings it was trained with.
    """

    def __init__(self, state_path: Path = STATE_FILE) -> None:
        self.state_path = Path(state_path)
        self._sku_map: dict[str, int] = {}
        self._store_map: dict[str, int] = {}
        self._fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, persist: bool = True) -> FeatureStore:
        self._sku_map = {v: i for i, v in enumerate(sorted(df["sku_id"].unique()))}
        self._store_map = {v: i for i, v in enumerate(sorted(df["store_id"].unique()))}
        self._fitted = True
        if persist:
            self._save_state()
        return self

    def transform(self, df: pd.DataFrame, drop_warmup: bool = True) -> pd.DataFrame:
        """Return df with all FEATURE_COLS appended.

        Rows without enough history (NaN lag/rolling values) are dropped when
        drop_warmup is True. Unknown sku_id / store_id values encode as -1.
        """
        if not self._fitted:
            self._load_state()

        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        out = out.sort_values(["sku_id", "store_id", "date"]).reset_index(drop=True)
        keys = ["sku_id", "store_id"]
        grp = out.groupby(keys, sort=False)

        # --- Lags ------------------------------------------------------
        for lag in LAG_DAYS:
            out[f"lag_{lag}"] = grp["demand"].shift(lag)

        # --- Rolling stats on the MIN_LAG-shifted series ---------------
        out["_d_lag"] = grp["demand"].shift(MIN_LAG)
        lagged = out.groupby(keys, sort=False)["_d_lag"]

        def roll(window: int, how: str) -> np.ndarray:
            r = getattr(lagged.rolling(window, min_periods=window), how)()
            return r.reset_index(level=[0, 1], drop=True).sort_index().to_numpy()

        out["roll_mean_7"] = roll(7, "mean")
        out["roll_mean_28"] = roll(28, "mean")
        out["roll_std_7"] = roll(7, "std")
        out["dow_mean_4w"] = out[LAG_COLS].mean(axis=1, skipna=False)
        out.drop(columns=["_d_lag"], inplace=True)
        level = out[LEVEL_COL].clip(lower=1.0)
        for c in LAG_COLS + ["roll_mean_7"]:
            out[f"{c}_rel"] = out[c] / level
        out["roll_cv_7"] = out["roll_std_7"] / out["roll_mean_7"].clip(lower=1.0)

        # --- Price / promotion (planned values are known in advance) ----
        out["_p_lag"] = out.groupby(keys, sort=False)["price"].shift(1)
        trailing_price = (out.groupby(keys, sort=False)["_p_lag"].rolling(28, min_periods=7).mean()
                          .reset_index(level=[0, 1], drop=True).sort_index())
        out.drop(columns=["_p_lag"], inplace=True)
        out["price_ratio"] = (out["price"] / trailing_price).fillna(1.0)
        out["promotion_flag"] = out["promotion_flag"].astype(int)

        # --- Calendar --------------------------------------------------
        dt = out["date"].dt
        out["day_of_week"] = dt.dayofweek.astype(int)
        out["day_of_month"] = dt.day.astype(int)
        out["week_of_year"] = dt.isocalendar().week.astype(int).values
        out["month"] = dt.month.astype(int)
        out["is_weekend"] = (dt.dayofweek >= 5).astype(int)
        out["is_month_end"] = dt.is_month_end.astype(int)
        out["days_to_event"] = days_to_nearest_event(out["date"])
        out["is_event"] = is_event(out["date"])

        # --- Entities --------------------------------------------------
        out["sku_id_encoded"] = out["sku_id"].map(self._sku_map).fillna(-1).astype(int)
        out["store_id_encoded"] = out["store_id"].map(self._store_map).fillna(-1).astype(int)

        if drop_warmup:
            out = out.dropna(subset=LAG_COLS + ROLLING_COLS).reset_index(drop=True)
        return out

    def fit_transform(self, df: pd.DataFrame, persist: bool = True) -> pd.DataFrame:
        return self.fit(df, persist=persist).transform(df)

    def load(self) -> FeatureStore:
        self._load_state()
        return self

    # ------------------------------------------------------------------
    # State (embedded in model artifacts)
    # ------------------------------------------------------------------

    def to_state(self) -> dict:
        return {
            "feature_set_version": FEATURE_SET_VERSION,
            "feature_cols": FEATURE_COLS,
            "sku_map": self._sku_map,
            "store_map": self._store_map,
        }

    @classmethod
    def from_state(cls, state: dict) -> FeatureStore:
        if state.get("feature_set_version", "1") != FEATURE_SET_VERSION:
            raise ValueError(
                f"Model was trained with feature set v{state.get('feature_set_version', '1')}, "
                f"code provides v{FEATURE_SET_VERSION}. Retrain the model."
            )
        fs = cls()
        fs._sku_map = state["sku_map"]
        fs._store_map = state["store_map"]
        fs._fitted = True
        return fs

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.to_state(), indent=2))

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


def level(df: pd.DataFrame) -> np.ndarray:
    return np.log1p(df[LEVEL_COL].clip(lower=1.0).to_numpy(dtype=np.float64))


def to_target(df: pd.DataFrame) -> np.ndarray:
    """Model target: log demand relative to the 28-day level (scale-free across SKUs/stores).

    A global model trained on raw levels memorises "store S01 in January was
    low" and breaks when a store's level shifts; predicting the ratio to the
    recent level lets one model serve 60 series of very different scales.
    """
    return np.log1p(df["demand"].to_numpy(dtype=np.float64)) - level(df)


def from_target(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return np.expm1(np.asarray(pred, dtype=np.float64) + level(df)).clip(min=0)


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """FEATURE_COLS as a float32 matrix (column order is part of the model contract)."""
    return df[FEATURE_COLS].to_numpy(dtype=np.float32)
