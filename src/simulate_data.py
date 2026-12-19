"""Generate synthetic daily SKU-level demand data with seasonality, promotions and drift events.

Usage
-----
python src/simulate_data.py                          # 730 days of history
python src/simulate_data.py --append --weeks 1       # one more week of "actuals"
python src/simulate_data.py --append --weeks 2 --shock S02:1.8
                                                     # new regime: S02 demand x1.8 from now on

Every series is seeded from a stable CRC32 of its SKU/store id, so the data is
byte-for-byte reproducible across machines and Python processes (the built-in
``hash()`` is salted per process and would silently break append continuity).
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.calendar_utils import event_dates  # noqa: E402

START_DATE = date(2022, 1, 1)
N_DAYS_DEFAULT = 730
N_SKUS = 20
STORES = ["S01", "S02", "S03"]
SKU_IDS = [f"SKU_{i:03d}" for i in range(1, N_SKUS + 1)]

# Built-in historical regime change: store S01 demand x2.5 from this absolute day
DRIFT_DAY = 500
DRIFT_STORE = "S01"
DRIFT_MULTIPLIER = 2.5

MAX_DAYS = 4000  # length of the pre-drawn random streams
RAW_DIR = Path("data/raw")
SHOCKS_FILE = RAW_DIR / "_shocks.json"


def _sku_seed(sku_id: str, store_id: str) -> int:
    """Deterministic, process-independent seed derived from SKU + store identity."""
    return zlib.crc32(f"{sku_id}_{store_id}".encode())


def _load_shocks() -> list[dict]:
    if SHOCKS_FILE.exists():
        return json.loads(SHOCKS_FILE.read_text())
    return []


def generate_sku_demand(
    sku_id: str,
    store_id: str,
    n_days: int,
    seed: int,
    shocks: list[dict] | None = None,
) -> pd.DataFrame:
    """Return n_days rows of daily demand starting at START_DATE.

    Columns: date, sku_id, store_id, demand, price, promotion_flag.
    All random draws happen in a fixed order, so generating N+7 days yields the
    same first N days as generating N days (append mode relies on this).
    """
    if n_days > MAX_DAYS:
        raise ValueError(f"Simulator supports at most {MAX_DAYS} days per series")
    rng = np.random.default_rng(seed)

    base =rng.uniform(50, 500)
    base_price = rng.uniform(5.0, 50.0)
    promo_lift = rng.uniform(1.25, 1.60)  # per-SKU sensitivity to promotions
    weekend_lift = rng.uniform(1.20, 1.40)

    # Mean-reverting random walk (Ornstein-Uhlenbeck approximation)
    theta, sigma = 0.05, 0.03 * base
    noise_stream = np.random.default_rng(seed + 1).normal(0, sigma, MAX_DAYS)
    raw = np.empty(n_days)
    raw[0] = base
    for t in range(1, n_days):
        raw[t] = raw[t - 1] + theta * (base - raw[t - 1]) + noise_stream[t]
    raw = np.clip(raw, 1.0, None)

    dates = pd.date_range(START_DATE, periods=n_days, freq="D")
    dow = dates.dayofweek.values
    month = dates.month.values

    # Independent per-day streams of fixed length keep append mode continuous
    day_rng = np.random.default_rng(seed + 2)
    daily_noise = day_rng.uniform(0.92, 1.08, MAX_DAYS)[:n_days]
    event_mult = day_rng.uniform(1.5, 2.5, MAX_DAYS)[:n_days]
    promo = (day_rng.random(MAX_DAYS)[:n_days] < 0.10).astype(int)
    price_noise = day_rng.uniform(0.95, 1.05, MAX_DAYS)[:n_days]
    discount = day_rng.uniform(0.70, 0.90, MAX_DAYS)[:n_days]

    mult = np.ones(n_days)
    mult *= np.where(dow >= 5, weekend_lift, 1.0)
    mult *= np.where(month == 12, 1.80, np.where(np.isin(month, [6, 7, 8]), 0.80, 1.0))
    evs = event_dates(dates.year.min(), dates.year.max())
    is_ev = np.array([d.date() in evs for d in dates])
    mult *= np.where(is_ev, event_mult, 1.0)
    mult *= np.where(promo == 1, promo_lift, 1.0)

    demand = raw * mult * daily_noise

    day_index = np.arange(n_days)
    if store_id == DRIFT_STORE:
        demand = np.where(day_index >= DRIFT_DAY, demand * DRIFT_MULTIPLIER, demand)
    for shock in shocks or []:
        if shock["store_id"] == store_id:
            start = pd.Timestamp(shock["from_date"])
            demand = np.where(dates >= start, demand * shock["multiplier"], demand)

    demand = np.clip(demand, 1, None).round().astype(int)
    price = np.where(
        promo == 1, base_price * price_noise * discount, base_price * price_noise
    ).round(2)

    return pd.DataFrame({
        "date": dates,
        "sku_id": sku_id,
        "store_id": store_id,
        "demand": demand,
        "price": price,
        "promotion_flag": promo,
    })


def generate_store(store_id: str, n_days: int, shocks: list[dict] | None = None) -> pd.DataFrame:
    frames = [
        generate_sku_demand(sku, store_id, n_days, _sku_seed(sku, store_id), shocks)
        for sku in SKU_IDS
    ]
    return pd.concat(frames, ignore_index=True)


def _parse_shock(spec: str) -> tuple[str, float]:
    store, mult = spec.split(":")
    if store not in STORES:
        raise argparse.ArgumentTypeError(f"Unknown store {store!r}; expected one of {STORES}")
    return store, float(mult)


def main(append: bool = False, weeks: int = 1, shock: str | None = None,
         n_days: int = N_DAYS_DEFAULT) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    shocks = _load_shocks() if append else []

    if shock:
        if not append:
            raise SystemExit("--shock only makes sense together with --append")
        store, mult = _parse_shock(shock)
        existing = pd.read_parquet(RAW_DIR / f"store_{STORES[0]}.parquet", columns=["date"])
        from_date = (existing["date"].max() + pd.Timedelta(days=1)).date().isoformat()
        shocks.append({"store_id": store, "multiplier": mult, "from_date": from_date})
        SHOCKS_FILE.write_text(json.dumps(shocks, indent=2))
        print(f"Registered shock: {store} demand x{mult} from {from_date}")
    elif not append and SHOCKS_FILE.exists():
        SHOCKS_FILE.unlink()

    for store_id in STORES:
        path = RAW_DIR / f"store_{store_id}.parquet"
        if append and path.exists():
            existing_df = pd.read_parquet(path)
            existing_days = existing_df["date"].nunique()
            full_df = generate_store(store_id, existing_days + weeks * 7, shocks)
            cutoff = pd.Timestamp(START_DATE + timedelta(days=existing_days))
            new_rows = full_df[full_df["date"] >= cutoff].reset_index(drop=True)
            combined = pd.concat([existing_df, new_rows], ignore_index=True)
            combined.to_parquet(path, index=False)
            print(
                f"{store_id}: appended {len(new_rows):,} rows "
                f"({new_rows['date'].min().date()} -> {new_rows['date'].max().date()}) "
                f"| total {len(combined):,} rows"
            )
        else:
            df = generate_store(store_id, n_days)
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
    parser.add_argument("--shock", metavar="STORE:MULT",
                        help="With --append: start a persistent demand regime change, e.g. S02:1.8")
    parser.add_argument("--days", type=int, default=N_DAYS_DEFAULT,
                        help="History length for a fresh dataset (default 730).")
    args = parser.parse_args()
    main(append=args.append, weeks=args.weeks, shock=args.shock, n_days=args.days)
