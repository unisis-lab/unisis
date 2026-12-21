#!/usr/bin/env bash
# MSTeleop × non-LIBERO-10 suites (goal / object / libero_90).
# For LIBERO-10 use: run_msteleop_libero10.sh
# Auto-starts RealSense tracker and stops it with the sim (same as libero10).
#
# Usage:
#   bash examples/teleop/realsense/run_msteleop_libero.sh bowl_plate
#   bash examples/teleop/realsense/run_msteleop_libero.sh list
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
LIBERO_DIR="$ROOT/examples/teleop/realsense/libero"
# shellcheck source=examples/teleop/realsense/_msteleop_tracker.sh
source "$(cd "$(dirname "$0")" && pwd)/_msteleop_tracker.sh"

resolve_demo() {
  case "$1" in
    kitchen5_90|kitchen_scene5_90|libero90_kitchen5)
      echo "$LIBERO_DIR/libero_90/kitchen_scene5.py"
      ;;
    bowl_plate|goal_bowl_plate)
      echo "$LIBERO_DIR/libero_goal/bowl_plate.py"
      ;;
    wine_cabinet|goal02_wine)
      echo "$LIBERO_DIR/libero_goal/wine_bottle_cabinet.py"
      ;;
    alphabet_soup|object_alphabet_soup)
      echo "$LIBERO_DIR/libero_object/alphabet_soup.py"
      ;;
    *)
      return 1
      ;;
  esac
}

list_scenes() {
  cat <<'EOF'
MSTeleop other LIBERO suites (not libero_10; auto-starts RealSense tracker):
  kitchen5_90 | bowl_plate | wine_cabinet | alphabet_soup
For LIBERO-10 (10 tasks): bash examples/teleop/realsense/run_msteleop_libero10.sh list
EOF
}

SCENE="${1:-}"
case "$SCENE" in
  ""|-h|--help)
    echo "Usage: $0 <scene> [python-args...]" >&2
    echo "       $0 list" >&2
    list_scenes >&2
    exit 0
    ;;
  list)
    list_scenes
    exit 0
    ;;
esac
shift

if ! DEMO="$(resolve_demo "$SCENE")"; then
  if [[ -f "$SCENE" ]]; then
    DEMO="$SCENE"
  else
    echo "Unknown scene: $SCENE" >&2
    list_scenes >&2
    exit 1
  fi
fi

cd "$ROOT"
msteleop_start_tracker_if_needed
"$PY" "$DEMO" "$@"
