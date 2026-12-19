---
title: Demand Forecasting MLOps Sandbox
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Drift, retraining and champion/challenger on simulated retail demand
---

# Demand Forecasting MLOps · live sandbox

An interactive sandbox for an end-to-end demand forecasting pipeline: 20 SKUs × 3 stores,
XGBoost / LightGBM / Prophet / LSTM compared by rolling-origin backtest, an MLflow model
registry, drift and live-accuracy monitoring, and champion/challenger promotion with shadow
deployment.

**The data is simulated.** A seeded simulator generates daily sales with weekly and yearly
seasonality, real retail holidays, promotions and price changes. The sandbox replays it one
week at a time. Everything else (training, serving, monitoring, retraining and promotion)
is the same code that runs in the project's Docker Compose stack.

Try it: advance a few weeks, schedule a demand shock for a store, watch the accuracy and
drift alarms fire, then retrain and see whether the challenger earns promotion.

- Web UI: `/ui/`
- API docs (the production forecasting API): `/docs`
- Prometheus metrics: `/metrics`

Source code and full write-up: see the GitHub repository linked in the app header.
