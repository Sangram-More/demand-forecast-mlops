"""Population Stability Index (PSI) drift scoring.

PSI = sum_i (cur_i - ref_i) * ln(cur_i / ref_i) over bins of the reference
distribution. Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift,
> 0.25 significant shift (retrain).

Continuous features use decile bins of the reference; low-cardinality
features (e.g. promotion_flag) use their observed categories.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4
N_BINS = 10
DISCRETE_MAX_UNIQUE = 8


def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = N_BINS) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")

    uniq = np.unique(ref)
    if len(uniq) <= DISCRETE_MAX_UNIQUE:
        cats = np.union1d(uniq, np.unique(cur))
        ref_p = np.array([(ref == c).mean() for c in cats])
        cur_p = np.array([(cur == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_p = np.histogram(ref, edges)[0] / len(ref)
        cur_p = np.histogram(cur, edges)[0] / len(cur)

    ref_p = np.clip(ref_p, EPS, None)
    cur_p = np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_report(reference: pd.DataFrame, current: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    return {c: psi(reference[c].to_numpy(), current[c].to_numpy())
            for c in cols if c in reference.columns and c in current.columns}


# ---------------------------------------------------------------------------
# Seasonal reference + empirically calibrated threshold
# ---------------------------------------------------------------------------

YOY_DAYS = 364  # 52 weeks: same weekday alignment
REF_PAD_DAYS = 21


def seasonal_reference(reference: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                       min_rows: int = 100) -> pd.DataFrame:
    """Reference rows from the same season one year earlier (+/- 3 weeks).

    Falls back to the most recent 8 weeks of reference data when there is no
    full year of history yet.
    """
    lo = start - pd.Timedelta(days=YOY_DAYS + REF_PAD_DAYS)
    hi = end - pd.Timedelta(days=YOY_DAYS - REF_PAD_DAYS)
    ref = reference[(reference["date"] >= lo) & (reference["date"] <= hi)]
    if len(ref) >= min_rows:
        return ref
    recent = reference["date"].max() - pd.Timedelta(weeks=8)
    return reference[reference["date"] > recent]


def windowed_psi(reference: pd.DataFrame, current: pd.DataFrame, cols: list[str]) -> dict:
    """Per-store PSI of `current` against its seasonal reference.

    Returns {store: {"max": float, "feature": str, "scores": {col: psi}}}.
    """
    out = {}
    start, end = current["date"].min(), current["date"].max()
    ref_all = seasonal_reference(reference, start, end)
    for store, cur in current.groupby("store_id"):
        ref = ref_all[ref_all["store_id"] == store]
        if len(ref) == 0:
            continue
        scores = psi_report(ref, cur, cols)
        feat = max(scores, key=lambda k: scores[k])
        out[store] = {"max": scores[feat], "feature": feat, "scores": scores}
    return out


MIN_THRESHOLD = 0.75


def calibrate_threshold(features: pd.DataFrame, cols: list[str], window_days: int = 14,
                        step_days: int = 7, quantile: float = 0.95,
                        floor: float = MIN_THRESHOLD) -> dict:
    """Null distribution of windowed PSI on historical data -> alarm threshold.

    The textbook PSI > 0.25 rule assumes large, independent samples. A 14-day
    window of 20 SKUs is small and autocorrelated, so normal weeks routinely
    exceed 0.25. Replaying the same check over history and taking a high
    quantile gives a threshold with a known false-alarm rate instead. A floor
    guards against short histories whose null distribution is too narrow.
    """
    feats = features[["date", "store_id", *cols]].copy()
    first = feats["date"].min() + pd.Timedelta(days=YOY_DAYS + REF_PAD_DAYS)
    starts = pd.date_range(first, feats["date"].max() - pd.Timedelta(days=window_days - 1),
                           freq=f"{step_days}D")
    values = []
    for s in starts:
        cur = feats[(feats["date"] >= s) & (feats["date"] < s + pd.Timedelta(days=window_days))]
        values += [v["max"] for v in windowed_psi(feats, cur, cols).values()]
    if not values:
        return {"threshold": floor, "quantile": quantile, "n_windows": 0, "method": "default"}
    arr = np.array(values)
    q = float(np.quantile(arr, quantile))
    return {
        "threshold": max(q, floor),
        "empirical_quantile_value": q,
        "floor": floor,
        "quantile": quantile,
        "n_windows": int(len(arr)),
        "median_psi": float(np.median(arr)),
        "method": "empirical_null",
        "window_days": window_days,
    }
