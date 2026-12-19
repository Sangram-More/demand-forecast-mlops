# Live demo image: the production API + a simulation sandbox + web UI, on one port.
# Built from the repository root:  docker build -f demo/Dockerfile -t demand-forecast-demo .
# Deploys as-is to Render (render.yaml) or a Hugging Face Docker Space (demo/README.space.md).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    DEMO_HOME=/home/user/app/demo/runtime \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    HOME=/home/user

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000.
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

RUN pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user src/ ./src/
COPY --chown=user app/ ./app/
COPY --chown=user monitoring/ ./monitoring/
COPY --chown=user simulator/ ./simulator/
COPY --chown=user scripts/ ./scripts/
COPY --chown=user demo/ ./demo/
USER user

# Bake the starting state into the image: simulate history, train the first
# champion with the real pipeline, replay a few weeks, snapshot for Reset.
RUN python demo/build_state.py

# Listen on $PORT when the host sets one (Render does), else 7860.
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn demo.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
