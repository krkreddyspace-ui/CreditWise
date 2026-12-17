# Multi-stage Dockerfile for CreditWise
# Stage 1: Web Builder — builds static showcase (web/site) and React console (web/app/dist)
FROM node:22-slim AS web-builder

WORKDIR /webbuild

COPY package.json package-lock.json tsconfig.json vite.config.ts ./
COPY web/ ./web/

RUN --mount=type=secret,id=build_ca,target=/etc/ssl/certs/build-ca.pem \
    if [ -f /etc/ssl/certs/build-ca.pem ]; then export NODE_EXTRA_CA_CERTS=/etc/ssl/certs/build-ca.pem; fi && \
    npm ci && npm run build


# Stage 2: Python Builder — install dependencies into an isolated virtual environment
FROM python:3.12-slim AS builder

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
RUN --mount=type=secret,id=build_ca,target=/etc/ssl/certs/build-ca.pem \
    if [ -f /etc/ssl/certs/build-ca.pem ]; then export PIP_CERT=/etc/ssl/certs/build-ca.pem; fi && \
    pip install --no-cache-dir -r requirements.txt


# Stage 3: Runtime — minimal non-root image serving FastAPI + / + /app (or optional Streamlit UI)
FROM python:3.12-slim AS runtime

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
COPY --chown=creditwise:creditwise --from=web-builder /webbuild/web/site ./web/site
COPY --chown=creditwise:creditwise --from=web-builder /webbuild/web/shared ./web/shared
COPY --chown=creditwise:creditwise --from=web-builder /webbuild/web/app/dist ./web/app/dist
COPY --chown=creditwise:creditwise docker/entrypoint.sh docker/start-api.sh docker/start-ui.sh ./docker/

RUN mkdir -p /app/data /app/reports/results /app/reports/figures \
    && chown -R creditwise:creditwise /app/data /app/models /app/reports /app/web \
    && sed -i 's/\r$//' /app/docker/entrypoint.sh /app/docker/start-api.sh /app/docker/start-ui.sh \
    && chmod +x /app/docker/entrypoint.sh /app/docker/start-api.sh /app/docker/start-ui.sh

USER creditwise

EXPOSE 8000 8501 10000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -sf "http://localhost:${PORT:-10000}/health" >/dev/null || curl -sf "http://localhost:${PORT:-8501}/_stcore/health" >/dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["/app/docker/start-api.sh"]
