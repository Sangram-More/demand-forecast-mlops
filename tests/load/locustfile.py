"""Load test for the prediction API.

  locust -f tests/load/locustfile.py --host http://localhost:8000 \
         --users 50 --spawn-rate 10 --run-time 2m --headless
"""

import os
import random
from datetime import date, timedelta

from locust import HttpUser, between, task

SKUS = [f"SKU_{i:03d}" for i in range(1, 21)]
STORES = ["S01", "S02", "S03"]
HEADERS = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}


class ForecastUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        data_end = self.client.get("/health").json().get("data_end")
        self.start = str(date.fromisoformat(data_end) + timedelta(days=1)) if data_end else None

    @task(5)
    def predict(self) -> None:
        self.client.post("/predict", headers=HEADERS, json={
            "sku_id": random.choice(SKUS), "store_id": random.choice(STORES),
            "forecast_date": self.start, "horizon_days": 7})

    @task(1)
    def batch(self) -> None:
        reqs = [{"sku_id": s, "store_id": st, "forecast_date": self.start}
                for s, st in random.sample([(s, st) for s in SKUS for st in STORES], 20)]
        self.client.post("/batch", headers=HEADERS, json={"requests": reqs}, name="/batch (20 series)")
