FROM python:3.11-slim

WORKDIR /app

# System deps needed by prophet/pystan
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# ── Layer 1: PyTorch CPU-only (~700 MB vs ~2.4 GB for the default CUDA build) ─
# Kept in its own layer so it is cached even when requirements-api.txt changes.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 300 \
        torch \
        --index-url https://download.pytorch.org/whl/cpu

# ── Layer 2: Remaining API runtime dependencies ────────────────────────────────
COPY requirements-api.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 300 -r requirements-api.txt

# ── Application code ───────────────────────────────────────────────────────────
COPY src/ ./src/
COPY app/ ./app/
COPY monitoring/ ./monitoring/
COPY data/features/ ./data/features/

ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV MODEL_REGISTRY_NAME=demand-forecast
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
