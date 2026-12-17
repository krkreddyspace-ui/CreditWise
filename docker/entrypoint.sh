#!/usr/bin/env sh
set -eu

# The API script also runs directly when the host overrides the entrypoint.
if [ "${1:-}" != "/app/docker/start-api.sh" ]; then
    python -m src.bootstrap
fi

exec "$@"
