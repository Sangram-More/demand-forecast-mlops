"""Simulation engine behind the live demo.

The demo replays *simulated* data: a clock that sits on the last observed day.
"Advance a week" does exactly what production would see in a week:

1. Traffic: the champion (and the shadow challenger) forecast the next 7 days
   for all 60 series through the real serving code, and the forecasts and the
   inputs they used are logged.
2. Actuals: the simulator appends the week that really happened (with any
   demand shock the visitor injected).
3. Monitoring: the real monitor scores drift (PSI) and live accuracy, and
   raises a retrain flag when either crosses its threshold.

Retraining runs the real training + champion/challenger code (fast settings).
Every number in the UI comes from the same modules the Docker stack runs.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from app.schemas import PredictRequest
from app.serving import ServingState, summarize
from monitoring import monitor
from monitoring.performance import live_performance, weekly_history
from monitoring.prediction_store import forecast_points
from src import simulate_data

STORES = simulate_data.STORES
SKUS = simulate_data.SKU_IDS
EVENTS = Path("data/demo_events.jsonl")
CHECKS = Path("data/demo_checks.jsonl")
SNAPSHOT_DIRS = ["data", "mlruns"]
SNAPSHOT_FILES = ["mlflow.db"]
MAX_WEEKS = 30


@dataclass
class Job:
    name: str = ""
    status: str = "idle"  # idle | running | done | failed
    started: float = 0.0
    message: str = ""
    result: dict = field(default_factory=dict)


def _release_memory() -> None:
    """Hand freed memory back to the OS after a retrain (small hosts have 512 MB)."""
    import contextlib
    import ctypes
    import gc

    gc.collect()
    with contextlib.suppress(OSError):  # not glibc (Windows, macOS)
        ctypes.CDLL("libc.so.6").malloc_trim(0)


class DemoEngine:
    def __init__(self, state: ServingState, snapshot_dir: Path | None = None) -> None:
        self.state = state
        self.snapshot_dir = snapshot_dir
        self.lock = threading.RLock()
        self.job = Job()
        self.pending_shock: dict | None = None

    # ── Events ───────────────────────────────────────────────────────────────
    def event(self, kind: str, text: str, **data) -> None:
        sim = self.state.data_end
        rec = {"ts": datetime.now(tz=UTC).isoformat(), "sim_date": str(sim.date()) if sim is not None else None,
               "kind": kind, "text": text, **data}
        EVENTS.parent.mkdir(parents=True, exist_ok=True)
        with open(EVENTS, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    @staticmethod
    def _read_jsonl(path: Path, last: int | None = None) -> list[dict]:
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(x) for x in lines if x.strip()]
        return rows[-last:] if last else rows

    # ── Simulation steps ─────────────────────────────────────────────────────
    def _all_series_requests(self) -> list[PredictRequest]:
        start = (self.state.data_end + pd.Timedelta(days=1)).date()
        return [PredictRequest(sku_id=s, store_id=st, forecast_date=start, horizon_days=7)
                for s in SKUS for st in STORES]

    def weeks_advanced(self) -> int:
        return len([e for e in self._read_jsonl(EVENTS) if e["kind"] == "advance"])

    def advance(self, weeks: int = 1) -> dict:
        with self.lock:
            if self.job.status == "running":
                raise RuntimeError("Retraining is running; wait for it to finish.")
            if self.weeks_advanced() + weeks > MAX_WEEKS:
                raise RuntimeError(f"Sandbox limit of {MAX_WEEKS} simulated weeks reached: press Reset.")
            result = {}
            for _ in range(weeks):
                reqs = self._all_series_requests()
                preds = self.state.predict_many(reqs)
                self.state.log(reqs, preds)
                self.state.shadow(reqs)
                shock = self.pending_shock
                self.pending_shock = None
                simulate_data.main(append=True, weeks=1,
                                   shock=f"{shock['store']}:{shock['multiplier']}" if shock else None)
                self.state.refresh_history(force=True)
                result = monitor.run_check()
                result["sim_date"] = str(self.state.data_end.date())
                with open(CHECKS, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(self._compact_check(result), default=str) + "\n")
                self._narrate(result, shock)
            return result

    @staticmethod
    def _compact_check(r: dict) -> dict:
        d, p = r["drift"], r["performance"]
        return {
            "sim_date": r["sim_date"],
            "psi_by_store": d.get("psi_by_store", {}),
            "psi_threshold": d.get("threshold"),
            "psi_watch": d.get("stores_above_threshold", []),
            "psi_learned": d.get("drift_already_learned", []),
            "max_psi": d.get("max_psi"),
            "live_mape": p.get("champion", {}).get("mape"),
            "live_mape_by_store": p.get("champion", {}).get("mape_by_store", {}),
            "shadow_mape": p.get("shadow", {}).get("mape") if p.get("shadow") else None,
            "champion_paired_mape": (p.get("champion_paired") or {}).get("mape"),
            "baseline_mape": p.get("baseline_mape"),
            "degradation_limit": p.get("degradation_limit"),
            "drifted_stores": d.get("drifted_stores", []),
            "degraded_stores": p.get("degraded_stores", []),
            "retrain": r["retrain"].get("retrain_needed", False),
            "reasons": r["retrain"].get("reasons", []),
        }

    def _narrate(self, r: dict, shock: dict | None) -> None:
        c = self._compact_check(r)
        week_end = r["sim_date"]
        txt = f"Week ending {week_end}: 60 series forecast, actuals arrived."
        if c["live_mape"] is not None:
            txt += f" Live MAPE {c['live_mape']:.1%} (backtest {c['baseline_mape']:.1%})."
        if shock:
            txt += f" Demand shock hit {shock['store']} (x{shock['multiplier']})."
        self.event("advance", txt)
        prev = self._read_jsonl(CHECKS, last=2)
        prev = prev[0] if len(prev) == 2 else {}
        alert_key = (c["reasons"], r["drift"].get("drifted_stores"), r["performance"].get("degraded_stores"))
        prev_key = (prev.get("reasons"), prev.get("drifted_stores"), prev.get("degraded_stores"))
        if c["retrain"] and alert_key != prev_key:
            details = []
            if "drift" in c["reasons"]:
                details.append(f"input drift (PSI {c['max_psi']:.2f} > {c['psi_threshold']:.2f} "
                               f"in {', '.join(r['drift'].get('drifted_stores', []))})")
            if "performance" in c["reasons"]:
                details.append(f"accuracy degraded in {', '.join(r['performance'].get('degraded_stores', []))}")
            self.event("alert", "Monitor requested retraining: " + "; ".join(details) + ".")

    def inject_shock(self, store: str, multiplier: float) -> None:
        if store not in STORES or not (0.2 <= multiplier <= 4.0):
            raise ValueError("Unknown store or multiplier outside 0.2-4.0")
        with self.lock:
            self.pending_shock = {"store": store, "multiplier": multiplier}
        self.event("shock", f"Scheduled a demand shock: {store} demand x{multiplier} from next week on.")

    # ── Retraining (background) ──────────────────────────────────────────────
    def start_retrain(self) -> None:
        with self.lock:
            if self.job.status == "running":
                raise RuntimeError("Retraining is already running")
            self.job = Job(name="retrain", status="running", started=time.time(),
                           message="Training challengers with rolling-origin backtests ...")
        self.event("retrain", f"Retraining started ({self.retrain_models()}, 4-week rolling-origin backtest).")
        threading.Thread(target=self._retrain, daemon=True).start()

    @staticmethod
    def retrain_models() -> str:
        extra = os.getenv("DEMO_RETRAIN_ARGS", "").split()
        names = {"xgboost": "XGBoost", "lightgbm": "LightGBM with Optuna", "prophet": "Prophet", "lstm": "LSTM"}
        models = extra[extra.index("--models") + 1].split(",") if "--models" in extra else ["xgboost", "lightgbm"]
        return " and ".join(names.get(m, m) for m in models)

    def _retrain(self) -> None:
        try:
            from scripts.retrain import main as retrain_main

            # DEMO_RETRAIN_ARGS lets small hosts (e.g. 0.1 CPU free tiers) train less.
            extra = os.getenv("DEMO_RETRAIN_ARGS", "").split()
            decision = retrain_main(["--force", "--fast", *extra])
            self.state.refresh_models(force=True)
            self.job.result = {k: decision.get(k) for k in
                               ("decision", "reason", "old_mape", "new_mape", "relative_improvement",
                                "method", "new_version", "old_version", "window", "n_points", "shadow")}
            self.job.status, self.job.message = "done", "Retraining finished"
            self.event("decision", self._decision_text(decision), decision=self.job.result)
        except Exception as exc:
            self.job.status, self.job.message = "failed", f"{exc}"
            self.event("error", f"Retraining failed: {exc}")
            traceback.print_exc()
        finally:
            _release_memory()

    @staticmethod
    def _decision_text(d: dict) -> str:
        if d.get("decision") == "promote":
            reason = {"better_out_of_sample": "it beat the champion on weeks neither model had seen",
                      "better_in_shadow": "it beat the champion on live shadow forecasts",
                      "no_existing_champion": "there was no champion"}.get(d.get("reason"), d.get("reason"))
            return f"Promoted v{d.get('new_version')} to champion because {reason}."
        if d.get("decision") == "reject":
            return (f"Kept champion v{d.get('old_version')}: challenger v{d.get('new_version')} improved MAPE by "
                    f"{(d.get('relative_improvement') or 0):+.1%}, below the 2% bar. It now runs in shadow mode "
                    f"and is re-evaluated at the next retrain.")
        return f"Decision: {d.get('decision')}"

    def promote_now(self) -> dict:
        """Re-run champion/challenger with the shadow evidence collected so far."""
        from src.promote import promote_if_better

        with self.lock:
            decision = promote_if_better()
            self.state.refresh_models(force=True)
            if decision.get("decision") == "promote":
                monitor.RETRAIN_FLAG.write_text(json.dumps(
                    {"retrain_needed": False, "last_decision": "promote", "last_reason": decision.get("reason")}))
        if decision.get("decision") in ("promote", "reject"):
            self.event("decision", self._decision_text(decision))
        return decision

    # ── Reset / snapshot ─────────────────────────────────────────────────────
    def snapshot(self) -> None:
        assert self.snapshot_dir
        if self.snapshot_dir.exists():
            shutil.rmtree(self.snapshot_dir)
        for d in SNAPSHOT_DIRS:
            if Path(d).exists():
                shutil.copytree(d, self.snapshot_dir / d)
        for f in SNAPSHOT_FILES:
            if Path(f).exists():
                shutil.copy2(f, self.snapshot_dir / f)

    def reset(self) -> None:
        with self.lock:
            if self.job.status == "running":
                raise RuntimeError("Wait for retraining to finish before resetting.")
            assert self.snapshot_dir and self.snapshot_dir.exists(), "No snapshot available"
            for d in SNAPSHOT_DIRS:
                if Path(d).exists():
                    shutil.rmtree(d)
                shutil.copytree(self.snapshot_dir / d, d)
            for f in SNAPSHOT_FILES:
                if (self.snapshot_dir / f).exists():
                    shutil.copy2(self.snapshot_dir / f, f)
            self.pending_shock = None
            self.job = Job()
            self.state.champion = self.state.challenger = None
            self.state.refresh_history(force=True)
            self.state.refresh_models(force=True)
        self.event("reset", "Sandbox reset to the initial state.")

    # ── Read models for the UI ───────────────────────────────────────────────
    def status(self) -> dict:
        flag = json.loads(monitor.RETRAIN_FLAG.read_text()) if monitor.RETRAIN_FLAG.exists() else {}
        h = self.state.history
        return {
            "sim_date": str(self.state.data_end.date()) if self.state.data_end is not None else None,
            "data_start": str(h["date"].min().date()) if h is not None else None,
            "weeks_advanced": self.weeks_advanced(),
            "max_weeks": MAX_WEEKS,
            "champion": summarize(self.state.champion).model_dump() if self.state.champion else None,
            "challenger": summarize(self.state.challenger).model_dump() if self.state.challenger else None,
            "retrain_flag": flag,
            "pending_shock": self.pending_shock,
            "retrain_models": self.retrain_models(),
            "job": {"name": self.job.name, "status": self.job.status, "message": self.job.message,
                    "elapsed": round(time.time() - self.job.started) if self.job.started else 0,
                    "result": self.job.result},
            "checks": self._read_jsonl(CHECKS, last=40),
            "events": list(reversed(self._read_jsonl(EVENTS, last=60))),
            "promotions": list(reversed(self._read_jsonl(Path("data/promotion_log.jsonl"), last=10))),
            "shocks": json.loads(simulate_data.SHOCKS_FILE.read_text()) if simulate_data.SHOCKS_FILE.exists()
            else [],
        }

    def weekly(self) -> list[dict]:
        hist = weekly_history(forecast_points(), monitor.load_actuals())
        if hist.empty:
            return []
        hist["week"] = hist["week"].dt.strftime("%Y-%m-%d")
        return hist.to_dict(orient="records")

    def series(self, sku: str, store: str, promo_days: list[str] | None = None) -> dict:
        hist = self.state._series.get((sku, store))
        if hist is None:
            raise ValueError("Unknown series")
        end = self.state.data_end
        recent = hist[hist["date"] > end - pd.Timedelta(days=84)]
        req = PredictRequest(sku_id=sku, store_id=store, forecast_date=(end + pd.Timedelta(days=1)).date(),
                             horizon_days=14, planned_promotions=promo_days or [])
        champ = self.state.predict(req, with_features=False).response
        chal = None
        if self.state.challenger is not None:
            chal = self.state.predict(req, model=self.state.challenger, with_features=False).response

        pts = forecast_points(min_target=str((end - pd.Timedelta(days=84)).date()))
        pts = pts[(pts["sku_id"] == sku) & (pts["store_id"] == store) & (pts["role"] == "champion")]
        pts = pts.sort_values("origin_date").drop_duplicates("target_date", keep="last")
        past = [{"date": str(r.target_date.date()), "yhat": r.yhat, "lower": r.lower, "upper": r.upper}
                for r in pts.itertuples() if r.target_date <= end]
        perf = live_performance(pts.assign(model_type="x"), monitor.load_actuals()
                                [lambda d: (d.sku_id == sku) & (d.store_id == store)], 84) if len(pts) else {}
        return {
            "sku_id": sku, "store_id": store,
            "history": [{"date": str(d.date()), "demand": float(v), "promo": int(p)}
                        for d, v, p in zip(recent["date"], recent["demand"], recent["promotion_flag"])],
            "past_forecasts": past,
            "forecast": champ.model_dump(mode="json"),
            "challenger_forecast": chal.model_dump(mode="json") if chal else None,
            "live_mape": perf.get("champion", {}).get("mape") if perf else None,
        }
