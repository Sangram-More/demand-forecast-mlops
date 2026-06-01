# Demand Forecasting MLOps Pipeline

A production-grade demand forecasting system with automated drift detection, model retraining, champion/challenger promotion, and a live monitoring dashboard — all running from a single `docker compose up`.

## Architecture

```mermaid
flowchart TD
    subgraph Data["Data Layer"]
        SIM[simulate_data.py\n730 days · 20 SKUs · 3 stores]
        DVC[DVC\ndata versioning]
        SIM --> DVC
    end

    subgraph Training["Training & Registry"]
        FEAT[FeatureStore\nlag · rolling · calendar]
        TRAIN[train.py\nProphet · XGBoost · LSTM]
        PROMOTE[promote.py\nchampion/challenger]
        MLFLOW[MLflow Registry\nsqlite backend]
        DVC --> FEAT --> TRAIN --> PROMOTE --> MLFLOW
    end

    subgraph Serving["Serving Layer  :8000"]
        API[FastAPI\n/predict · /batch · /health]
        PREDLOG[(prediction_log.db)]
        MLFLOW -->|load champion| API
        API --> PREDLOG
    end

    subgraph Monitoring["Monitoring Layer"]
        DRIFT[drift_detector.py\nEvidently · PSI]
        FLAG[retrain_flag.json]
        PROM[Prometheus :9090]
        GRAF[Grafana :3000]
        PREDLOG --> DRIFT
        DRIFT -->|drift > 0.25| FLAG
        FLAG -->|triggers| TRAIN
        API --> PROM
        DRIFT --> PROM
        PROM --> GRAF
    end
```

## Quick Start

**Prerequisites:** Docker Desktop, Python 3.11, Git

```bash
# 1. Clone and set up environment
git clone <repo-url> && cd demand-forcasting
python -m venv .venv && source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate data and train the first champion model
python src/simulate_data.py
python src/train.py

# 3. Start the local MLflow server (keep running in a separate terminal)
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --serve-artifacts

# 4. Spin up the full monitoring stack
docker compose up -d
```

Services after startup:

| Service | URL | Purpose |
|---|---|---|
| Prediction API | http://localhost:8000 | FastAPI serving layer |
| MLflow UI | http://localhost:5000 | Experiment tracking & model registry |
| Prometheus | http://localhost:9090 | Metrics scraping |
| Grafana | http://localhost:3000 | Live dashboard (admin/admin) |
| Drift detector | http://localhost:8001/metrics | Prometheus metrics endpoint |

## Tech Stack

| Layer | Technology |
|---|---|
| ML models | Prophet, XGBoost, PyTorch LSTM |
| Experiment tracking | MLflow 3.12 |
| Data versioning | DVC |
| Feature engineering | Pandas, custom FeatureStore |
| Drift detection | Evidently AI |
| Serving | FastAPI + Uvicorn |
| Containerisation | Docker Compose |
| Metrics | Prometheus + Grafana |
| CI/CD | GitHub Actions (weekly cron) |

## Project Structure

```
demand-forecasting/
├── app/
│   ├── main.py              # FastAPI endpoints: /predict /batch /health /metrics
│   └── schemas.py           # Pydantic request/response models
├── src/
│   ├── simulate_data.py     # Synthetic demand generator with drift event at day 500
│   ├── features.py          # FeatureStore — identical features at train and serve time
│   ├── train.py             # Trains Prophet, XGBoost, LSTM; registers best to MLflow
│   └── promote.py           # Champion/challenger evaluation with audit log
├── monitoring/
│   ├── drift_detector.py    # Evidently drift scoring sidecar (runs every 60 min)
│   ├── metrics.py           # Prometheus metric definitions
│   ├── prometheus.yml       # Scrape config
│   └── mlflow-proxy.conf    # Nginx config — rewrites Host header for Docker networking
├── simulator/
│   └── traffic.py           # Async traffic generator (20 req/min, 3× on Fridays)
├── dashboards/
│   ├── grafana_dashboard.json  # 6-panel production monitor dashboard
│   ├── datasources.yaml        # Prometheus datasource provisioning
│   └── dashboards.yaml         # Grafana dashboard provisioning config
├── scripts/
│   └── run_weekly_retrain.sh   # Local end-to-end retrain: simulate → train → promote
├── tests/
│   ├── test_features.py
│   ├── test_train.py
│   └── test_api.py
├── .github/workflows/
│   └── weekly_retrain.yml   # GitHub Actions: cron + workflow_dispatch trigger
├── docker-compose.yml        # Full stack: api, drift-detector, nginx, prometheus, grafana
├── Dockerfile                # API image (python:3.11-slim, CPU-only torch)
├── requirements.txt          # Full dependency list
└── requirements-api.txt      # Minimal deps for the Docker API image
```

## The MLOps Loop

The system implements a fully automated closed loop:

1. **Drift detection** — `drift_detector.py` reads the last 24 hours of predictions from `data/prediction_log.db`, runs an Evidently `DataDriftReport` against the training reference distribution, and computes per-feature PSI scores every 60 minutes.

2. **Retrain trigger** — If overall dataset drift is detected or any feature PSI exceeds 0.25, the detector writes `data/retrain_flag.json` and increments the `retrain_triggered_total` Prometheus counter.

3. **Retraining** — The GitHub Actions workflow (or `scripts/run_weekly_retrain.sh` locally) appends one week of simulated data, retrains all three model architectures, and selects the best by holdout MAPE.

4. **Champion promotion** — `promote.py` compares the challenger's MAPE against the current champion. Promotion requires >2% relative improvement. Every decision (promote or reject) is appended to `data/promotion_log.jsonl` for audit.

5. **Hot-swap serving** — The API reload thread checks the MLflow registry every 5 minutes. When a new champion is promoted, the model is swapped in memory without restarting the container.

### Drift injection

The synthetic data has a deliberate demand shock at day 500 for store S01 (2.5× multiplier), simulating a competitor closure. The drift detector catches this within the first monitoring cycle with PSI = 1.73 across all 14 input features.

## Key Metrics

| Metric | Value |
|---|---|
| Champion model MAPE | 7.78% |
| Drift detection (PSI) | 1.73 — detected on first cycle |
| Serving latency p95 | < 80 ms on `/predict` |
| Models compared per retrain | 3 (Prophet, XGBoost, LSTM) |
| Promotion threshold | 2% relative MAPE improvement |
| Data versioned | 730 days × 20 SKUs × 3 stores = 43,800 rows |

## Running the End-to-End Test

```bash
# 1. Confirm drift was detected
cat data/retrain_flag.json

# 2. Run the full retrain loop
bash scripts/run_weekly_retrain.sh

# 3. Check the promotion decision
python -c "
import json
for line in open('data/promotion_log.jsonl'):
    e = json.loads(line)
    print(f\"{e['decision'].upper()}: v{e['old_version']} → v{e['new_version']}  MAPE {e['old_mape']:.1%} → {e['new_mape']:.1%}\")
"

# 4. Send test traffic and watch Grafana
python simulator/traffic.py --duration-minutes 5
```

## API Reference

**`POST /predict`** — single SKU 7-day forecast
```json
{
  "sku_id": "SKU_001",
  "store_id": "S01",
  "forecast_date": "2026-06-02",
  "horizon_days": 7
}
```

**`POST /batch`** — multiple SKUs in one call
```json
{
  "requests": [
    {"sku_id": "SKU_001", "store_id": "S01", "forecast_date": "2026-06-02", "horizon_days": 7},
    {"sku_id": "SKU_002", "store_id": "S02", "forecast_date": "2026-06-02", "horizon_days": 7}
  ]
}
```

**`GET /health`** — model version and uptime

**`GET /metrics`** — Prometheus scrape endpoint

## Feature Engineering

The `FeatureStore` class produces identical features at training time and inference time, preventing training-serving skew. Features include:

- **Lag features:** `lag_7`, `lag_14`, `lag_28`
- **Rolling statistics:** `rolling_mean_7`, `rolling_mean_28`, `rolling_std_7`
- **Calendar:** `day_of_week`, `week_of_year`, `month`, `is_weekend`, `is_month_end`, `days_to_holiday`
- **Entity encodings:** `sku_id_encoded`, `store_id_encoded`

## CI/CD

The GitHub Actions workflow (`.github/workflows/weekly_retrain.yml`) runs every Monday at 02:00 UTC. It:
- Pulls the latest DVC data snapshot
- Appends one week of new data
- Retrains all models against `MLFLOW_TRACKING_URI` (stored as a GitHub secret)
- Runs champion/challenger evaluation and promotes if warranted
- Uploads the promotion log as a workflow artifact

Trigger manually from the GitHub Actions tab using `workflow_dispatch`.
