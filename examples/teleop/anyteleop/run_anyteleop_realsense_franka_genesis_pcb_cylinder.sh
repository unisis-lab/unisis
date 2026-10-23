#!/usr/bin/env bash
# Same RealSense macOS privilege path as ego-human-demonstration/run_native_demo.sh:
# on this machine the D435 only opens under sudo (USB power state).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
DEMO="$ROOT/examples/teleop/anyteleop/anyteleop_realsense_franka_genesis_pcb_cylinder.py"

realsense_opens_without_root() {
  "$PY" - <<'PY'
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)
pipeline.stop()
PY
}

cd "$ROOT"

# Help and dependency checks do not need camera permissions.
for arg in "$@"; do
  case "$arg" in
    --help|-h|--check-deps) exec "$PY" "$DEMO" "$@" ;;
  esac
done

# This Mac needs root USB control. Do not repeatedly start/stop depth-only
# streams merely to choose a privilege path before opening the real RGB-D pair.
if [[ "$(uname -s)" == "Darwin" ]]; then
  exec sudo "$PY" "$DEMO" "$@"
fi

if realsense_opens_without_root 2>/dev/null; then
  exec "$PY" "$DEMO" "$@"
fi

if sudo -n "$PY" - <<'PY' 2>/dev/null
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)
pipeline.stop()
PY
then
  exec sudo -n "$PY" "$DEMO" "$@"
fi

if sudo -n true 2>/dev/null; then
  exec sudo -n "$PY" "$DEMO" "$@"
fi

echo "RealSense on this Mac needs sudo (failed to set power state without root)." >&2
echo "One-time fix (enter password once): $ROOT/examples/teleop/anyteleop/install_anyteleop_realsense_nopasswd.sh" >&2
exec sudo "$PY" "$DEMO" "$@"
