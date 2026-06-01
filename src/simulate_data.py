"""Generate synthetic daily SKU-level demand data with seasonality and drift events."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

START_DATE = date(2022, 1, 1)
N_DAYS_DEFAULT = 730
N_SKUS = 20
STORES = ["S01", "S02", "S03"]
SKU_IDS = [f"SKU_{i:03d}" for i in range(1, N_SKUS + 1)]

# Absolute day index (from START_DATE) at which store S01 demand multiplies by 2.5
DRIFT_DAY = 500

# 8 fixed US holidays as (month, day) — matched by calendar date, not weekday rule
US_HOLIDAYS: frozenset[tuple[int, int]] = frozenset([
    (1, 1),   # New Year's Day
    (2, 14),  # Valentine's Day
    (7, 4),   # Independence Day
    (9, 2),   # Labor Day (approximate)
    (10, 31), # Halloween
    (11, 28), # Thanksgiving (approximate)
    (12, 25), # Christmas
    (12, 31), # New Year's Eve
])

RAW_DIR = Path("data/raw")


def _sku_seed(sku_id: str, store_id: str) -> int:
    """Deterministic seed derived from SKU + store identity."""
    return abs(hash(f"{sku_id}_{store_id}")) % (2**31)


def generate_sku_demand(
    sku_id: str,
    store_id: str,
    n_days: int,
    seed: int,
) -> pd.DataFrame:
    """Return a DataFrame with n_days rows of daily demand starting at START_DATE.

    Columns: date, sku_id, store_id, demand, price, promotion_flag.
    The drift event at day DRIFT_DAY is applied based on absolute calendar
    position from START_DATE, so partial series (append mode) are consistent.
    """
    rng = np.random.default_rng(seed)

    # Per-SKU constants drawn once so append calls regenerate identically
    base = rng.uniform(50, 500)
    base_price = rng.uniform(5.0, 50.0)

    # Mean-reverting random walk (Ornstein–Uhlenbeck approximation)
    theta = 0.05
    sigma = 0.03 * base
    raw = np.empty(n_days)
    raw[0] = base
    noise = rng.normal(0, sigma, n_days)
    for t in range(1, n_days):
        raw[t] = raw[t - 1] + theta * (base - raw[t - 1]) + noise[t]
    raw = np.clip(raw, 1.0, None)

    # Calendar dates and per-day seasonality multipliers
    dates = [START_DATE + timedelta(days=i) for i in range(n_days)]
    mult = np.ones(n_days)

    for i, d in enumerate(dates):
        # Weekly: sinusoidal bump, weekends +20–40% (mean +30%)
        if d.weekday() >= 5:
            mult[i] *= rng.uniform(1.20, 1.40)

        # Annual: December +80%, summer trough −20%
        if d.month == 12:
            mult[i] *= 1.80
        elif d.month in (6, 7, 8):
            mult[i] *= 0.80

        # Holiday spikes ×1.5–×2.5
        if (d.month, d.day) in US_HOLIDAYS:
            mult[i] *= rng.uniform(1.5, 2.5)

    demand = raw * mult

    # Concept drift: S01 demand × 2.5 from day DRIFT_DAY onward
    for i, d in enumerate(dates):
        if store_id == "S01" and (d - START_DATE).days >= DRIFT_DAY:
            demand[i] *= 2.5

    demand = np.clip(demand, 1, None).round().astype(int)

    # Promotions (~10% of days) with a modest price discount
    promo = (rng.random(n_days) < 0.10).astype(int)
    daily_noise = rng.uniform(0.95, 1.05, n_days)
    discount = rng.uniform(0.70, 0.90, n_days)
    price = np.where(
        promo == 1,
        base_price * daily_noise * discount,
        base_price * daily_noise,
    ).round(2)

    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "sku_id": sku_id,
        "store_id": store_id,
        "demand": demand,
        "price": price,
        "promotion_flag": promo,
    })


def _generate_store(store_id: str, n_days: int) -> pd.DataFrame:
    """Generate all 20 SKUs for one store."""
    frames = [
        generate_sku_demand(sku, store_id, n_days, _sku_seed(sku, store_id))
        for sku in SKU_IDS
    ]
    return pd.concat(frames, ignore_index=True)


def _existing_day_count(path: Path) -> int:
    """Return the number of unique dates already stored in a Parquet file."""
    df = pd.read_parquet(path, columns=["date"])
    return df["date"].nunique()


def main(append: bool = False, weeks: int = 1) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for store_id in STORES:
        path = RAW_DIR / f"store_{store_id}.parquet"

        if append and path.exists():
            existing_days = _existing_day_count(path)
            total_days = existing_days + weeks * 7

            # Regenerate the full series so the random walk is continuous,
            # then slice off only the new portion to append.
            full_df = _generate_store(store_id, total_days)
            new_rows = full_df[full_df["date"] >= pd.Timestamp(
                START_DATE + timedelta(days=existing_days)
            )].reset_index(drop=True)

            existing_df = pd.read_parquet(path)
            combined = pd.concat([existing_df, new_rows], ignore_index=True)
            combined.to_parquet(path, index=False)

            first_new = new_rows["date"].min().date()
            last_new = new_rows["date"].max().date()
            print(
                f"{store_id}: appended {len(new_rows):,} rows "
                f"({first_new} -> {last_new}) | total {len(combined):,} rows"
            )
        else:
            df = _generate_store(store_id, N_DAYS_DEFAULT)
            df.to_parquet(path, index=False)
            print(
                f"{store_id}: {len(df):,} rows | "
                f"{df['date'].min().date()} -> {df['date'].max().date()} | "
                f"SKUs {df['sku_id'].nunique()} | "
                f"demand range [{df['demand'].min()}, {df['demand'].max()}]"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate or extend synthetic demand data.")
    parser.add_argument("--append", action="store_true",
                        help="Append new weeks to existing Parquet files.")
    parser.add_argument("--weeks", type=int, default=1,
                        help="Number of weeks to append when --append is set.")
    args = parser.parse_args()
    main(append=args.append, weeks=args.weeks)
