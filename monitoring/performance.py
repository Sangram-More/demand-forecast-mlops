"""Live model performance: join logged forecasts with actual demand once it arrives.

This closes the ground-truth loop. Drift says "inputs look different";
live MAPE says "the model is actually getting worse". Both can trigger a
retrain, and the shadow challenger is scored on exactly the same points as
the champion, which gives an online A/B comparison for free.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def matured_points(points: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Forecast points whose target date now has an observed actual.

    If the same series/date was forecast several times by the same model and
    role, keep the forecast made from the latest origin (the one a planner
    would actually have acted on for that day).
    """
    if points.empty:
        return points.assign(y=pd.Series(dtype=float))
    act = actuals[["sku_id", "store_id", "date", "demand"]].rename(
        columns={"date": "target_date", "demand": "y"})
    m = points.merge(act, on=["sku_id", "store_id", "target_date"], how="inner")
    m = m.sort_values("origin_date").drop_duplicates(
        ["sku_id", "store_id", "target_date", "model_version", "role"], keep="last")
    return m


def summarize(m: pd.DataFrame) -> dict:
    if m.empty:
        return {"n": 0}
    pos = m[m["y"] > 0]
    out = {
        "n": int(len(m)),
        "mape": float(np.mean(np.abs(pos["y"] - pos["yhat"]) / pos["y"])),
        "wape": float(np.abs(m["y"] - m["yhat"]).sum() / max(m["y"].abs().sum(), 1e-9)),
        "bias": float(np.mean(m["yhat"] - m["y"])),
        "coverage": float(((m["y"] >= m["lower"]) & (m["y"] <= m["upper"])).mean()),
    }
    out["mape_by_store"] = {
        s: float(np.mean(np.abs(g["y"] - g["yhat"]) / g["y"])) for s, g in pos.groupby("store_id")
    }
    return out


def live_performance(points: pd.DataFrame, actuals: pd.DataFrame,
                     window_days: int = 28) -> dict[str, dict]:
    """Per-role summary over the last `window_days` of matured target dates.

    For the champion/shadow comparison only points that *both* roles forecast
    are used, so neither side gets an easier set of days.
    """
    m = matured_points(points, actuals)
    if m.empty:
        return {}
    start = m["target_date"].max() - pd.Timedelta(days=window_days - 1)
    m = m[m["target_date"] >= start]
    result = {"champion": summarize(m[m["role"] == "champion"])}
    shadow = m[m["role"] == "shadow"]
    if not shadow.empty:
        key = ["sku_id", "store_id", "target_date"]
        both = m[m["role"] == "champion"][key].merge(shadow[key].drop_duplicates(), on=key)
        result["shadow"] = summarize(shadow.merge(both, on=key))
        result["champion_paired"] = summarize(m[m["role"] == "champion"].merge(both, on=key))
        result["shadow_version"] = str(shadow["model_version"].iloc[-1])
    result["window_start"] = str(start.date())
    result["window_end"] = str(m["target_date"].max().date())
    return result


def weekly_history(points: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Live MAPE per week (Sunday start), role and store (for charts)."""
    m = matured_points(points, actuals)
    m = m[m["y"] > 0]
    if m.empty:
        return pd.DataFrame(columns=["week", "role", "store_id", "mape", "n"])
    # Weeks start on Sunday, matching the simulator's weekly batches of actuals
    m["week"] = m["target_date"] - pd.to_timedelta((m["target_date"].dt.dayofweek + 1) % 7, unit="D")
    m["ape"] = np.abs(m["y"] - m["yhat"]) / m["y"]
    g = m.groupby(["week", "role", "store_id"])["ape"].agg(["mean", "size"]).reset_index()
    return g.rename(columns={"mean": "mape", "size": "n"})
