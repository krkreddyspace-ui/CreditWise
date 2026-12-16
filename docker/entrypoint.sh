#!/usr/bin/env sh
set -eu

# Ensure trained (or synthetic demo) model artefacts exist before starting service
python -m src.bootstrap

exec "$@"
