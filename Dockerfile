# ==============================================================================
# RouteWise AI — Multi-Target Dockerfile (Backend FastAPI + Frontend Streamlit)
# ==============================================================================
# Build backend:  docker build --target backend -t routewise-backend:local .
# Build frontend: docker build --target frontend -t routewise-frontend:local .
# ==============================================================================

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    APP_ENV=local

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source, fictional sample datasets, scripts, and eval code
COPY src/ ./src/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY eval/ ./eval/
COPY main.py app.py ./

# Generate clearly labelled fictional dairy sample PDFs at build time
RUN python scripts/generate_sample_docs.py \
    && useradd --create-home --shell /bin/bash routewise \
    && mkdir -p /app/.routewise_local \
    && chown -R routewise:routewise /app

USER routewise

# ------------------------------------------------------------------------------
# Target 1: FastAPI Backend
# ------------------------------------------------------------------------------
FROM base AS backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# ------------------------------------------------------------------------------
# Target 2: Streamlit Frontend
# ------------------------------------------------------------------------------
FROM base AS frontend
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
