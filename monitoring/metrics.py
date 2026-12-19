"""Prometheus metric definitions shared by the API and the monitor sidecar."""

from prometheus_client import Counter, Gauge, Histogram, Info

# ── Serving ───────────────────────────────────────────────────────────────────
prediction_requests_total = Counter(
    "prediction_requests_total", "Prediction requests", ["endpoint", "status"]
)
prediction_latency = Histogram(
    "prediction_request_duration_seconds",
    "Model inference latency in seconds (excludes logging)",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)
batch_size = Histogram(
    "batch_size", "Series per /batch request", buckets=[1, 5, 10, 20, 50, 100]
)
model_info = Info("model_champion", "Currently served champion model")
model_backtest_mape = Gauge(
    "model_backtest_mape", "Offline rolling-origin backtest MAPE of a loaded model", ["role"]
)

# ── Data drift (PSI on logged inference features) ─────────────────────────────
feature_psi = Gauge(
    "feature_psi", "Population Stability Index of an inference feature vs training reference",
    ["feature_name"],
)
drift_max_psi = Gauge("drift_max_psi", "Largest per-feature PSI in the latest check")
drift_detected = Gauge("drift_detected", "1 if the latest check found drift above threshold")
drift_rows_evaluated = Gauge("drift_rows_evaluated", "Inference feature rows in the latest drift check")

# ── Live model performance (forecasts joined with actuals) ────────────────────
live_mape = Gauge(
    "live_mape", "MAPE of matured forecasts against actual demand", ["role", "store_id"]
)
live_bias = Gauge("live_bias", "Mean (forecast - actual) of matured forecasts", ["role"])
live_interval_coverage = Gauge(
    "live_interval_coverage", "Share of actuals inside the 90% conformal interval", ["role"]
)
live_points_evaluated = Gauge(
    "live_points_evaluated", "Matured forecast points in the live performance window", ["role"]
)

# ── Retraining ────────────────────────────────────────────────────────────────
retrain_triggered = Counter(
    "retrain_triggered_total", "Times the monitor requested retraining", ["reason"]
)
