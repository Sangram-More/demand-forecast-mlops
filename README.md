<div align="center">

<img src="docs/images/logo.svg" width="72" alt="">

# Demand Forecasting MLOps

**A forecasting system that watches itself.**<br>
7-day demand forecasts with calibrated intervals, drift and live-accuracy monitoring,
automatic retraining, and champion/challenger promotion with shadow deployment.

[![CI](https://github.com/Sangram-More/demand-forecast-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Sangram-More/demand-forecast-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Optuna-9ACD32)
![MLflow](https://img.shields.io/badge/MLflow-3.12-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-12-F46800?logo=grafana&logoColor=white)

**[▶ Live demo](https://demand-forecast-demo.onrender.com/ui/)** · **[Results](#results)** · **[Architecture](#what-it-does)** ·
**[Design decisions](#design-decisions-and-problems-found)** · **[Quick start](#quick-start)**

<img src="docs/images/demo.gif" width="860" alt="Demo: a demand shock hits store S02, the monitors raise the retrain flag, a challenger is trained, runs in shadow, gets promoted, and accuracy recovers">

<sub>The live sandbox replaying simulated weeks: shock → alarms → retrain → shadow → promotion → recovery.</sub>

</div>

## Highlights

| | |
|---|---|
| 🏁 **Honest model selection** | 4 model families compared by an 8-origin rolling backtest through the same code the API serves. LightGBM wins at **9.1% MAPE**. |
| 📏 **Calibrated uncertainty** | Split-conformal 90% intervals per horizon day, checked on held-out origins. |
| 🔍 **Two monitors** | Input drift (PSI vs the same season last year, calibrated threshold) and live accuracy from forecasts joined with actuals. |
| 🔁 **Closed loop** | A retrain flag triggers training; the challenger is promoted only if it wins on unseen weeks or in shadow on live traffic. |
| 🧱 **Production plumbing** | MLflow registry with aliases, FastAPI with hot-swap, Prometheus + Grafana, Postgres + MinIO, one `docker compose up`. |
| ✅ **Tested and automated** | 48 unit + integration tests, GitHub Actions CI, weekly retraining workflow, free hosted demo. |

> **The data is simulated.** A seeded simulator generates two years of daily retail sales for 20 SKUs
> in 3 stores, with weekly and yearly seasonality, real retail holidays, promotions, price changes and a
> regime shift. That makes the whole loop reproducible, including a drift event on demand. Everything
> downstream of the data is production code and works unchanged on real sales data with the same columns.

## Contents

[Live demo](#-live-demo) · [What it does](#what-it-does) · [Results](#results) ·
[Design decisions](#design-decisions-and-problems-found) · [Quick start](#quick-start) ·
[Deploying the demo](#deploying-the-live-demo) · [API](#api) · [Project structure](#project-structure) ·
[Testing and CI](#testing-and-ci) · [Configuration](#configuration)

## ▶ Live demo

**Try it: [demand-forecast-demo.onrender.com](https://demand-forecast-demo.onrender.com/ui/)** (free hosting: if it has been idle, the first visit takes about a minute to wake it).

Replay simulated weeks, inject a demand shock into a store, watch the accuracy and drift alarms fire,
retrain, and see whether the challenger earns promotion.

| The shock: the accuracy alarm fires first, drift follows | After retraining and promotion, accuracy recovers |
|---|---|
| ![Alert state](docs/images/demo_alert.png) | ![Recovery](docs/images/demo_recovery.png) |

## What it does

```mermaid
flowchart LR
    subgraph data["Data"]
        SIM["Simulator<br/>20 SKUs × 3 stores<br/>holidays · promos · shocks"] --> DVC["DVC"]
    end

    subgraph train["Training"]
        FS["FeatureStore<br/>direct 7-day lags<br/>level-relative features"] --> BT["Rolling-origin backtest<br/>XGBoost · LightGBM+Optuna<br/>Prophet · LSTM"]
        BT --> CP["Split-conformal<br/>90% intervals"]
    end

    subgraph registry["MLflow registry"]
        CH["@champion"]
        CL["@challenger"]
    end

    subgraph serve["FastAPI"]
        API["/predict · /batch"] --> LOG[("prediction log<br/>forecasts + features")]
        SH["shadow forecasts<br/>from challenger"] --> LOG
    end

    subgraph mon["Monitor"]
        DR["Drift<br/>PSI vs same season last year<br/>calibrated threshold"]
        PF["Live accuracy<br/>forecasts joined with actuals"]
        DR --> FLAG["retrain flag"]
        PF --> FLAG
        DR --> PROM["Prometheus → Grafana"]
        PF --> PROM
    end

    DVC --> FS
    CP --> CL
    CH --> API
    CL --> SH
    LOG --> DR
    LOG --> PF
    DVC --> PF
    FLAG -. retrain .-> BT
    CL -. "beats champion on unseen weeks<br/>or in shadow" .-> CH
```

1. **Train.** Every candidate model is scored by a rolling-origin backtest: weekly forecast origins over
   the last 8 weeks, each forecast made only from data before its origin. The backtest goes through the
   same `Forecaster` classes the API serves, so offline and online numbers measure the same thing.
2. **Register.** The winner is refit on all data, logged to MLflow with its backtest residuals,
   conformal intervals and feature-store state, and registered as `@challenger` (or `@champion` if
   there is none).
3. **Serve.** FastAPI serves `@champion`, hot-swaps it when the alias moves, and runs `@challenger` in
   shadow mode on the same requests. Every forecast and its input features are logged.
4. **Monitor.** A sidecar compares recent inference features with the same season last year (PSI), and
   joins logged forecasts with actual sales as they arrive to measure live accuracy per store.
5. **Retrain and promote.** A retrain flag triggers training. The challenger replaces the champion only
   if it is at least 2% better on backtest weeks *after* the champion's training cut-off (out of sample
   for both), or on at least 300 live shadow forecasts. Every decision goes to an audit log.

## Results

Full training run on the 730-day dataset (8 weekly origins, 7-day horizon, 60 series):

| Model | MAPE | WAPE | Bias (units/day) | 90% interval coverage |
|---|---|---|---|---|
| **LightGBM + Optuna** (champion) | **9.1%** | **9.7%** | −2.5 | 86% |
| XGBoost | 9.3% | 9.9% | +3.0 | 87% |
| Prophet (per series, refit at each origin) | 14.4% | 14.9% | +13.2 | 96% |
| LSTM (global, 28-day window) | 23.8% | 28.7% | −141.8 | 86% |

The holdout covers Thanksgiving to New Year, the hardest weeks of the year. Interval coverage there is
slightly under the 90% target for the GBMs; the conformal calibration is per horizon day, not per
season. The LSTM is included as a deep-learning baseline and is not tuned; on 60 short series the
gradient-boosted models with good features win clearly. Full run time: about 7 minutes on a laptop CPU.

- **MAPE** is the mean absolute percentage error over all forecast days; **WAPE** weights errors by
  volume, which is what a planner cares about.
- **Interval coverage** is measured on backtest origins that were *not* used to calibrate the intervals.

<p align="center"><img src="docs/images/feature_importance.png" width="680" alt="Feature importance of the champion LightGBM"></p>

The model leans on recent demand *relative to the series' own level*, the calendar, retail events and
planned promotions. Because the target and lags are level-relative, one global model serves stores
of very different size, and a store whose volume shifts does not break it.

In the demo scenario (shock of ×1.8 on store S02), the monitor raised the accuracy alarm one week after
the shock and confirmed input drift two to three weeks later. After retraining and promotion, live MAPE recovered
from about 16% to 12% within three weeks, with no false alarms in the normal weeks before the shock.

## Design decisions and problems found

These came out of measuring the first version of the pipeline, not from a checklist.

| Problem | What I changed |
|---|---|
| Models were compared on a single split, and the API used different code than training. | One `Forecaster` interface used by backtest, API and promotion; rolling-origin backtest with weekly origins. |
| The global GBM memorised store/month levels and under-forecast S01 after its level shift by ~30% in January. | A scale-free target, `log1p(y) − log1p(rolling 28-day mean)`, plus level-relative features. Backtest MAPE went from 13.6% to 10.1% and WAPE from 20% to 10.7%. |
| Lags shorter than the horizon leaked future values into multi-day forecasts. | Direct 7-day horizon: every lag is at least 7 days and rolling stats use the shifted series. |
| Prediction intervals were ±1.96σ guesses. | Split-conformal intervals on log residuals, calibrated per horizon day and checked on held-out origins. |
| Drift on raw lags fired on every seasonal swing; PSI on price/promo flagged planned defaults. | PSI on level-relative lags only, against the same season one year earlier, with a threshold calibrated as the 95th percentile of historical PSI (floor 0.75). A store must be above threshold in two consecutive weeks. |
| Drift says inputs changed, not that forecasts got worse. | Live accuracy: logged forecasts are joined with actuals; a store whose MAPE exceeds 1.5× the backtest raises the flag. |
| A freshly retrained champion was flagged again by the same drift episode. | A drift episode that started before the champion's training cut-off is reported but does not trigger another retrain. Live accuracy is judged only on forecasts of the current champion. |
| Promotion compared metrics from different periods. | Paired comparison on origins after the champion's `train_end`, with shadow-mode evidence as a fallback. |
| Python's `hash()` is salted per process, so the simulator was not reproducible. | CRC32 seeds and pre-drawn random streams; shocks persist in a file so appended weeks stay consistent. |
| Hard-coded holiday dates. | Real retail calendar from the `holidays` package, plus Valentine's Day, Halloween, New Year's Eve and Black Friday. |

## Quick start

### One command: the full stack

Needs Docker Desktop.

```bash
docker compose up -d --build                 # first start trains a champion (a few minutes)
docker compose --profile traffic up -d       # optional: simulated client traffic
```

| Service | URL | Notes |
|---|---|---|
| Forecast API | http://localhost:8000/docs | set `API_KEY` to require an `X-API-Key` header |
| MLflow | http://localhost:5000 | Postgres backend, MinIO artifact store |
| Grafana | http://localhost:3000 | admin / admin, dashboard provisioned |
| Prometheus | http://localhost:9090 | scrapes the API and the monitor |
| MinIO console | http://localhost:9001 | minioadmin / minioadmin |

Run a retraining cycle inside the stack:

```bash
docker compose run --rm bootstrap python scripts/retrain.py --append-weeks 1 --shock S02:1.8 --force
```

### Local development

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

python src/simulate_data.py                  # 730 days of simulated sales
python src/train.py --fast                   # XGBoost + LightGBM, 4-week backtest (about a minute)
python src/train.py                          # all four models, 8-week backtest
uvicorn app.main:app --port 8000             # serve @champion
python monitoring/monitor.py --once          # one drift + accuracy check, printed as JSON
python scripts/retrain.py --append-weeks 1 --shock S02:1.8 --force
```

Without `MLFLOW_TRACKING_URI`, MLflow stores runs and the registry locally. Set it to use a server.

### Run the demo locally

```bash
python demo/build_state.py                   # simulate, train the first champion, warm up, snapshot
uvicorn demo.app:app --port 7860             # open http://localhost:7860
```

## Deploying the live demo

The demo is a single Docker container (`demo/Dockerfile`). It bakes the starting state into the image at
build time, so it starts in seconds and **Reset** always returns to the same state. It listens on `$PORT`
if the host sets one, otherwise on 7860, and stays under 512 MB of memory.

**Render (free):** in the Render dashboard choose *New → Blueprint* and pick this repository.
[`render.yaml`](render.yaml) sets everything: Docker runtime, `demo/Dockerfile`, free plan, health
check, auto-deploy on every push to `main`. Free instances have 0.1 CPU, so the blueprint retrains a
single challenger model (`DEMO_RETRAIN_ARGS=--models xgboost`) and a retrain takes a few minutes. They
also sleep after 15 minutes without visitors; the next visit wakes the demo in about a minute, back at
its starting state.

**Hugging Face Spaces (alternative):** add the secret `HF_TOKEN` and the variable `HF_SPACE`
(`your-hf-username/demand-forecasting-mlops`) to the GitHub repository and run the
*Deploy demo to Hugging Face Spaces* workflow. It uploads the code with `demo/Dockerfile` as the
Space's Dockerfile and `demo/README.space.md` as its card.

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Forecast one series: `sku_id`, `store_id`, `forecast_date`, `horizon_days` (≤ 28), optional `planned_promotions` and `planned_price` for what-if forecasts |
| `POST /batch` | Up to 200 forecasts in one call, vectorised |
| `GET /model-info` | Champion and shadow challenger: version, model type, backtest metrics, interval coverage |
| `POST /admin/reload` | Reload models from the registry now |
| `GET /health` | Status, loaded versions, last date with data |
| `GET /metrics` | Prometheus metrics: request latency, live MAPE by store and role, PSI, retrain triggers |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"sku_id": "SKU_001", "store_id": "S01", "forecast_date": "2024-01-01", "horizon_days": 7,
       "planned_promotions": ["2024-01-03"]}'
```

Each forecast point has `predicted_demand` and a 90% interval (`lower_bound`, `upper_bound`). Forecasts
are made as of the requested origin, using only data before it.

## Project structure

```
app/            FastAPI service: serving state, shadow mode, prediction logging
src/            simulator, retail calendar, feature store, forecasters, training, promotion
monitoring/     drift (PSI), live accuracy, monitor sidecar, Prometheus metrics, prediction store
demo/           live sandbox: engine, web UI (HTML + Chart.js), Dockerfile for Hugging Face Spaces
scripts/        bootstrap, retraining cycle, weekly wrappers (bash and PowerShell)
simulator/      client traffic generator for the Docker stack
dashboards/     Grafana dashboard and provisioning
docker/         MLflow server image
tests/          unit tests, an end-to-end integration test, a Locust load test
.github/        CI (lint, tests, image builds), weekly retraining, demo deployment
render.yaml     Render blueprint for the free live demo
```

## Testing and CI

```bash
pytest                       # unit tests (~10 s)
pytest -m integration        # simulate → train → shock → retrain → promote, end to end (~30 s)
ruff check .
locust -f tests/load/locustfile.py --host http://localhost:8000
```

GitHub Actions runs lint, unit and integration tests, and builds both Docker images on every push.
`weekly_retrain.yml` appends a week of data and runs the retraining cycle every Monday, either against
a remote MLflow server (`MLFLOW_TRACKING_URI` secret) or self-contained.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MLFLOW_TRACKING_URI` | local store | MLflow server |
| `API_KEY` | unset | require `X-API-Key` on prediction endpoints |
| `SHADOW_ENABLED` | `true` | run `@challenger` in shadow mode |
| `MODEL_RELOAD_INTERVAL` | `60` | seconds between registry alias checks |
| `MAPE_IMPROVEMENT_THRESHOLD` | `0.02` | relative MAPE gain needed for promotion |
| `MIN_SHADOW_POINTS` | `300` | live shadow forecasts needed for shadow-based promotion |
| `PERF_DEGRADATION` | `0.5` | accuracy alarm when live MAPE > (1 + this) × backtest MAPE |
| `DRIFT_THRESHOLD` | calibrated | override the calibrated PSI threshold |
| `MONITOR_INTERVAL` | `900` | seconds between monitor checks |

## Tech stack

pandas · XGBoost · LightGBM · Optuna · Prophet · PyTorch · MLflow (registry with aliases) · FastAPI ·
Prometheus · Grafana · Postgres · MinIO · Docker Compose · DVC · GitHub Actions · pytest · ruff · Locust ·
Chart.js
