#!/usr/bin/env sh
set -eu

python -m src.bootstrap
exec uvicorn src.api:app --host 0.0.0.0 --port "${PORT:-10000}"
