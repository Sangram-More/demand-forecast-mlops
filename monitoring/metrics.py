"""Prometheus metric definitions shared by the API and the drift detector sidecar."""

from prometheus_client import Counter, Gauge, Histogram, Info

# ── Model quality ─────────────────────────────────────────────────────────────
forecast_mape = Gauge(
    "forecast_mape",
    "Rolling holdout MAPE for the deployed model",
    ["model_type", "store_id"],
)
forecast_bias = Gauge(
    "forecast_bias",
    "Signed forecast error (predicted - actual), positive = over-forecast",
    ["model_type"],
)
model_champion_info = Info(
    "model_champion",
    "Currently deployed champion model",
)

# ── Data drift ────────────────────────────────────────────────────────────────
feature_drift_score = Gauge(
    "feature_drift_score",
    "Evidently per-feature drift score (0-1). Score > 0.25 triggers retrain.",
    ["feature_name"],
)
dataset_drift_detected = Gauge(
    "dataset_drift_detected",
    "1 if overall dataset drift detected, 0 otherwise",
)
input_psi = Gauge(
    "input_distribution_psi",
    "Population Stability Index on sales volume distribution",
)
retrain_triggered = Counter(
    "retrain_triggered_total",
    "Number of times auto-retraining was triggered by drift detection",
)

# ── Serving ───────────────────────────────────────────────────────────────────
prediction_latency = Histogram(
    "prediction_request_duration_seconds",
    "End-to-end prediction latency in seconds",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
prediction_requests_total = Counter(
    "prediction_requests_total",
    "Total prediction API requests",
    ["endpoint", "status"],
)
batch_size = Histogram(
    "batch_size",
    "Number of SKUs in each /batch request",
    buckets=[1, 5, 10, 20, 50],
)

# ── Business ──────────────────────────────────────────────────────────────────
stockout_risk = Gauge(
    "stockout_risk",
    "1 if forecasted demand < safety stock threshold for this SKU",
    ["sku_id", "store_id"],
)
forecast_coverage = Gauge(
    "forecast_coverage_pct",
    "Percentage of active SKUs with a valid forecast in the last hour",
)
