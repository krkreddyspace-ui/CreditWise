# Multi-stage Dockerfile for CreditWise
# Stage 1: Builder — install dependencies into an isolated virtual environment
FROM python:3.11-slim AS builder

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt


# Stage 2: Runtime — minimal image running as non-root user
FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    CREDITWISE_MODELS_DIR=/app/models \
    CREDITWISE_REPORTS_DIR=/app/reports

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 creditwise \
    && useradd --uid 10001 --gid creditwise --shell /bin/bash --create-home creditwise

COPY --from=builder /opt/venv /opt/venv

COPY --chown=creditwise:creditwise src/ ./src/
COPY --chown=creditwise:creditwise app/ ./app/
COPY --chown=creditwise:creditwise .streamlit/ ./.streamlit/
COPY --chown=creditwise:creditwise models/ ./models/
COPY --chown=creditwise:creditwise reports/ ./reports/
COPY --chown=creditwise:creditwise docker/entrypoint.sh ./docker/entrypoint.sh

RUN mkdir -p /app/data /app/reports/results /app/reports/figures \
    && chown -R creditwise:creditwise /app/data /app/models /app/reports \
    && sed -i 's/\r$//' /app/docker/entrypoint.sh \
    && chmod +x /app/docker/entrypoint.sh

USER creditwise

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -sf "http://localhost:${PORT:-8501}/_stcore/health" >/dev/null || curl -sf "http://localhost:${PORT:-8000}/health" >/dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["streamlit", "run", "app/app.py", "--server.port=${PORT:-8501}", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
