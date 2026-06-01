"""Simulated production traffic generator: sends async POST /batch requests at configurable rates."""

import asyncio
import json
import os
import random
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
REQUESTS_PER_MINUTE = int(os.getenv("REQUESTS_PER_MINUTE", "20"))
TRAFFIC_LOG = Path("data/traffic_log.jsonl")

SKU_IDS = [f"SKU_{i:03d}" for i in range(1, 21)]
STORE_IDS = ["S01", "S02", "S03"]


def _is_friday() -> bool:
    return datetime.now().weekday() == 4


def _random_batch_payload(n: int) -> dict:
    """Build a /batch request with n random SKU+store pairs."""
    pairs = [
        {
            "sku_id": random.choice(SKU_IDS),
            "store_id": random.choice(STORE_IDS),
            "forecast_date": str(date.today() + timedelta(days=1)),
            "horizon_days": 7,
        }
        for _ in range(n)
    ]
    return {"requests": pairs}


async def _send_batch(client: httpx.AsyncClient, payload: dict) -> dict | None:
    try:
        resp = await client.post(f"{API_URL}/batch", json=payload, timeout=30.0)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


def _log_result(payload: dict, result: dict | None, latency_ms: float) -> None:
    TRAFFIC_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "n_skus": len(payload["requests"]),
        "latency_ms": latency_ms,
        "error": result.get("error") if result else "no_response",
    }
    if result and "error" not in result:
        entry["total_latency_ms"] = result.get("total_latency_ms")
        versions = list({r["model_version"] for r in result.get("results", [])})
        entry["model_versions"] = versions
    with open(TRAFFIC_LOG, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


async def run(
    requests_per_minute: int = REQUESTS_PER_MINUTE,
    duration_minutes: float | None = None,
) -> None:
    interval = 60.0 / requests_per_minute
    totals = {"sent": 0, "errors": 0, "latency_sum": 0.0}
    report_at = time.monotonic() + 60.0
    stop_at = time.monotonic() + duration_minutes * 60.0 if duration_minutes else None

    async with httpx.AsyncClient() as client:
        while True:
            if stop_at and time.monotonic() >= stop_at:
                avg_lat = totals["latency_sum"] / max(totals["sent"], 1)
                print(
                    f"\nDone ({duration_minutes:.0f} min).  "
                    f"sent={totals['sent']}  errors={totals['errors']}  "
                    f"avg_latency={avg_lat:.0f}ms"
                )
                break

            # Friday triple-rate override
            effective_interval = interval / 3 if _is_friday() else interval

            n_skus = random.randint(5, 15)
            payload = _random_batch_payload(n_skus)

            t0 = time.monotonic()
            result = await _send_batch(client, payload)
            latency_ms = (time.monotonic() - t0) * 1000

            _log_result(payload, result, latency_ms)

            totals["sent"] += 1
            totals["latency_sum"] += latency_ms
            if result and "error" in result:
                totals["errors"] += 1

            now = time.monotonic()
            if now >= report_at:
                avg_lat = totals["latency_sum"] / max(totals["sent"], 1)
                print(
                    f"[{datetime.utcnow().strftime('%H:%M:%S')}] "
                    f"sent={totals['sent']}  errors={totals['errors']}  "
                    f"avg_latency={avg_lat:.0f}ms  "
                    f"{'FRIDAY 3x' if _is_friday() else ''}"
                )
                report_at = now + 60.0

            await asyncio.sleep(effective_interval)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Demand forecast traffic simulator")
    parser.add_argument("--rpm", type=int, default=REQUESTS_PER_MINUTE,
                        help="Requests per minute (default: 20; tripled on Fridays)")
    parser.add_argument("--api-url", default=API_URL,
                        help="Base URL of the FastAPI server")
    parser.add_argument("--duration-minutes", type=float, default=None,
                        help="Stop after this many minutes (default: run until Ctrl+C)")
    args = parser.parse_args()

    API_URL = args.api_url
    print(f"Sending {args.rpm} req/min to {args.api_url}/batch  (3x on Fridays)")
    if args.duration_minutes:
        print(f"Running for {args.duration_minutes:.0f} minute(s).")
    print(f"Logging to {TRAFFIC_LOG}")
    asyncio.run(run(args.rpm, args.duration_minutes))
