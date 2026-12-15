#!/usr/bin/env sh
set -eu

# Ensure trained (or synthetic demo) model artefacts exist before starting service
python -m src.bootstrap

# Expand $PORT / ${PORT:-DEFAULT} cleanly when commands are passed in exec form
# (e.g., Render dockerCommand without an outer shell).
_expand_port() {
    case "$1" in
        *'$PORT'*|*'${PORT'* )
            python -c 'import os, re, sys; p = os.environ.get("PORT", "").strip(); print(re.sub(r"\$\{PORT:-([^}]+)\}|\$PORT(?![A-Za-z0-9_])", lambda m: p or m.group(1) or "10000", sys.argv[1]), end="")' "$1"
            ;;
        *)
            printf '%s' "$1"
            ;;
    esac
}

_n=$#
while [ "$_n" -gt 0 ]; do
    _expanded=$(_expand_port "$1")
    shift
    set -- "$@" "$_expanded"
    _n=$((_n - 1))
done

exec "$@"
