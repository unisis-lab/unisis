#!/usr/bin/env bash
# Exp1 AnyTeleop baseline launcher (same YAML scenes as full-method entry).
# On macOS RealSense needs root — same pattern as run_anyteleop_libero.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
DEMO="$ROOT/examples/teleop/anyteleop/run_anyteleop_libero_yaml_teleop.py"

cd "$ROOT"

for arg in "$@"; do
  case "$arg" in
    --help|-h|--check-deps) exec "$PY" "$DEMO" "$@" ;;
  esac
done

if [[ "$(uname -s)" == "Darwin" ]]; then
  exec sudo "$PY" "$DEMO" "$@"
fi

exec "$PY" "$DEMO" "$@"
