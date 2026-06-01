# Demand Forecasting MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.12-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-10.2-F46800?logo=grafana&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A production-grade demand forecasting system with **automated drift detection**, **champion/challenger model promotion**, and a **live Grafana dashboard** — all running from a single `docker compose up`.

The system closes the MLOps loop end-to-end: when input distribution shifts, the drift detector triggers retraining, the best model is promoted to production, and the API hot-swaps it without restarting.

---

## Architecture

```mermaid
flowchart LR
    subgraph data["Data Layer"]
        direction TB
        SIM["simulate_data.py\n730d · 20 SKUs · 3 stores"] --> DVC["DVC\ndata versioning"]
    end

    subgraph training["Training and Registry"]
        direction TB
        FEAT["FeatureStore\nlag · rolling · calendar"] --> TRAIN["train.py\nProphet · XGBoost · LSTM"]
        TRAIN --> PROMOTE["promote.py\nchampion / challenger"]
        PROMOTE --> MLFLOW["MLflow Registry\nchampion alias"]
    end

    subgraph serving["Serving :8000"]
        direction TB
        API["FastAPI\n/predict · /batch · /health"] --> PREDLOG[("prediction_log.db")]
    end

    subgraph monitoring["Monitoring"]
        direction TB
        DRIFT["drift_detector.py\nEvidently · PSI"] --> PROM["Prometheus :9090"]
        PROM --> GRAF["Grafana :3000"]
        DRIFT -->|"PSI > 0.25"| FLAG["retrain_flag.json"]
    end

    data --> training
    MLFLOW --> API
    PREDLOG --> DRIFT
    FLAG -.->|"auto-retrain"| TRAIN
```

---

## How Data is Simulated

The pipeline uses **fully synthetic demand data** so the entire MLOps loop — including a real drift event — can be demonstrated without any proprietary dataset.

`src/simulate_data.py` generates 730 days (2 years) of daily SKU-level sales for **20 products across 3 stores (S01, S02, S03)** — 43,800 rows total.

### Demand generation

Each SKU+store pair gets its own reproducible seed, then demand is built up in layers:

| Layer | Detail |
|---|---|
| **Base demand** | Mean-reverting random walk (Ornstein-Uhlenbeck) in the range 50–500 units/day per SKU |
| **Weekly seasonality** | Weekends receive a random +20–40% multiplier (sinusoidal pattern, mean +30%) |
| **Annual seasonality** | December +80% peak; June/July/August −20% summer trough |
| **Holiday spikes** | Demand multipliers on 8 fixed dates: New Year's, Valentine's Day, Independence Day, Labor Day, Halloween, Thanksgiving, Christmas, New Year's Eve |
| **Price signal** | Per-SKU base price in the $5–$50 range with small random noise |
| **Promotions** | Random promotion flag (~10% of days) with a configurable demand lift |

### Drift event at day 500

At **day 500 (absolute from 2022-01-01, ≈ May 2023)**, demand for all SKUs in **store S01** is multiplied by **2.5×**. This simulates a sudden market shock — e.g. a competitor closure or viral product moment.

The drift detector catches this within one monitoring cycle (PSI = 1.73 across all 14 features), writes `data/retrain_flag.json`, and the retraining pipeline is triggered automatically.

```
Store S01 demand:  ──────────────────╗ ×2.5
                                   day 500
Store S02/S03:     ──────────────────────────  (no drift)
```

### Appending new data

The `--append --weeks N` flags let the CI/CD pipeline add new weeks of data incrementally without regenerating history, keeping the DVC snapshot consistent across runs.

---

## Quick Start

**Prerequisites:** Docker Desktop, Python 3.11, Git

```bash
# 1. Clone and activate environment
git clone <repo-url> && cd demand-forcasting
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash
# .venv\Scripts\Activate.ps1          # Windows PowerShell

pip install -r requirements.txt

# 2. Generate synthetic data and train the first champion
python src/simulate_data.py
python src/train.py

# 3. Start the MLflow server (keep running in a separate terminal)
mlflow server \
  --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --serve-artifacts

# 4. Launch the full monitoring stack
docker compose up -d
```

### Service URLs

| Service | URL | Credentials |
|---|---|---|
| Prediction API | http://localhost:8000/docs | — |
| MLflow UI | http://localhost:5000 | — |
| Grafana Dashboard | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090/targets | — |
| Drift metrics | http://localhost:8001/metrics | — |

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Data generation | NumPy, Pandas, PyArrow | Synthetic demand simulation with seasonality and drift |
| Data versioning | DVC | Git-tracked pointers to raw Parquet snapshots |
| Feature engineering | Custom `FeatureStore` | Identical features at training and inference time |
| ML models | Prophet, XGBoost, PyTorch LSTM | Three architectures compete each retraining cycle |
| Experiment tracking | MLflow 3.12 | Params, metrics, artifacts, model registry |
| Drift detection | Evidently AI | Population Stability Index on 14 input features |
| Serving | FastAPI, Uvicorn | Async /predict and /batch endpoints |
| Containerisation | Docker Compose | api · drift-detector · nginx · prometheus · grafana |
| Metrics | Prometheus, Grafana | Live dashboard with 6 production panels |
| CI/CD | GitHub Actions | Weekly cron retraining + workflow_dispatch trigger |

---

## Project Structure

```
demand-forecasting/
├── app/
│   ├── main.py                  # FastAPI: /predict /batch /health /metrics
│   └── schemas.py               # Pydantic request/response models
├── src/
│   ├── simulate_data.py         # Synthetic demand generator with drift at day 500
│   ├── features.py              # FeatureStore — training-serving feature parity
│   ├── train.py                 # Train Prophet, XGBoost, LSTM; register best
│   └── promote.py               # Champion/challenger evaluation with audit log
├── monitoring/
│   ├── drift_detector.py        # Evidently drift scoring sidecar (hourly)
│   ├── metrics.py               # Prometheus metric definitions
│   ├── prometheus.yml           # Scrape configuration
│   └── mlflow-proxy.conf        # Nginx: rewrites Host header for Docker networking
├── simulator/
│   └── traffic.py               # Async load generator (20 req/min, 3× on Fridays)
├── dashboards/
│   ├── grafana_dashboard.json   # 6-panel production monitor dashboard
│   ├── datasources.yaml         # Prometheus datasource auto-provisioning
│   └── dashboards.yaml          # Grafana dashboard auto-provisioning config
├── scripts/
│   └── run_weekly_retrain.sh    # Local retrain loop: simulate → train → promote
├── tests/
│   ├── test_features.py
│   ├── test_train.py
│   └── test_api.py
├── .github/workflows/
│   └── weekly_retrain.yml       # Cron: every Monday 02:00 UTC
├── docker-compose.yml           # Full stack definition
├── Dockerfile                   # API image (python:3.11-slim, CPU-only torch)
├── requirements.txt             # Full dependency list
└── requirements-api.txt         # Minimal deps for the Docker API image
```

---

## The MLOps Closed Loop

```
Drift detected → retrain_flag.json written
       ↓
run_weekly_retrain.sh (or GitHub Actions on Monday)
       ↓
simulate new week of data → DVC snapshot
       ↓
train.py: Prophet + XGBoost + LSTM on updated dataset
       ↓
promote.py: challenger MAPE vs champion MAPE
  if improvement > 2% → promote to "champion" alias
  else               → reject, log decision
       ↓
API reload thread picks up new champion within 5 minutes
       ↓
Grafana shows MAPE recovery on dashboard
```

### Key design decisions

**Training-serving feature parity** — `FeatureStore.transform()` works identically on a 43,800-row training DataFrame and a single-row inference request. Any divergence between the two is training-serving skew, the most common production ML bug.

**Fault-tolerant startup** — The API starts even if MLflow is temporarily unreachable. The background reload thread retries every 30 seconds until the champion model loads, then switches to the 5-minute hot-swap cadence.

**Immutable promotion log** — Every promotion decision (promote or reject) is appended to `data/promotion_log.jsonl` with both MAPEs, delta, and timestamp. This is the audit trail for the model governance story.

---

## Key Results

| Metric | Value |
|---|---|
| Champion model MAPE | **7.78%** |
| Drift detected (PSI) | **1.73** — caught on first hourly cycle |
| Promotion threshold | 2% relative MAPE improvement |
| Models compared per cycle | 3 (Prophet, XGBoost, LSTM) |
| API latency p95 | < 80 ms on `/predict` |
| Data scale | 43,800 rows · 730 days · 20 SKUs · 3 stores |
| Serving frequency | 20 req/min baseline, 60 req/min on Fridays |

---

## API Reference

### `POST /predict` — single SKU forecast

```json
{
  "sku_id": "SKU_001",
  "store_id": "S01",
  "forecast_date": "2026-06-02",
  "horizon_days": 7
}
```

Response includes `model_version`, `model_type`, and 7 `ForecastPoint` objects each with `predicted_demand`, `lower_bound`, `upper_bound`.

### `POST /batch` — multiple SKUs in one call

```json
{
  "requests": [
    {"sku_id": "SKU_001", "store_id": "S01", "forecast_date": "2026-06-02", "horizon_days": 7},
    {"sku_id": "SKU_005", "store_id": "S03", "forecast_date": "2026-06-02", "horizon_days": 7}
  ]
}
```

### `GET /health` — uptime and loaded model version

### `GET /metrics` — Prometheus scrape endpoint

---

## Running the End-to-End Test

```bash
# Confirm drift was already detected at startup
cat data/retrain_flag.json

# Run the full retrain + promotion cycle
bash scripts/run_weekly_retrain.sh

# Inspect promotion decisions
python -c "
import json
for line in open('data/promotion_log.jsonl'):
    e = json.loads(line)
    print(f\"{e['decision'].upper():7s} v{e['old_version']} → v{e['new_version']}  \
MAPE {e['old_mape']:.1%} → {e['new_mape']:.1%}\")
"

# Send test traffic and watch Grafana at http://localhost:3000
python simulator/traffic.py --duration-minutes 5
```

---

## CI/CD

The GitHub Actions workflow (`.github/workflows/weekly_retrain.yml`) fires every **Monday at 02:00 UTC**. Steps:

1. Pull latest DVC data snapshot
2. Append one new week of simulated demand
3. Retrain all three model architectures against the configured `MLFLOW_TRACKING_URI` secret
4. Run champion/challenger evaluation and promote if MAPE improves by >2%
5. Upload `data/promotion_log.jsonl` as a workflow artifact

Trigger manually via the **Actions → Run workflow** button using `workflow_dispatch`.

### Required GitHub secret

| Secret | Value |
|---|---|
| `MLFLOW_TRACKING_URI` | Public URL of your MLflow server (e.g. via ngrok or a cloud VM) |

---

## Environment Variables

Copy `.env.example` to `.env` and fill in values:

```env
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=demand-forecast
MODEL_REGISTRY_NAME=demand-forecast
DRIFT_THRESHOLD=0.25
MAPE_IMPROVEMENT_THRESHOLD=0.02
PROMETHEUS_PORT=8001
```
