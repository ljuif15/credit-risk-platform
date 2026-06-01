# syntax=docker/dockerfile:1
FROM python:3.11-slim

# System deps: libgomp1 is required by LightGBM at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    RUNNING_IN_DOCKER=1

WORKDIR /app

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the application source.
COPY . .

# Writable dirs for data and model artifacts.
RUN mkdir -p /app/data /app/models

EXPOSE 8501

# Healthcheck against Streamlit's built-in endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fs http://localhost:8501/_stcore/health || exit 1

# On start: train once if no model artifacts exist (this also builds the
# SQLite DB + decision rules and generates synthetic data if no CSV is
# present), then launch the UI. No separate entrypoint script needed.
CMD ["sh", "-c", "[ -f models/credit_risk_model.pkl ] || python -m src.ml.train; exec streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
