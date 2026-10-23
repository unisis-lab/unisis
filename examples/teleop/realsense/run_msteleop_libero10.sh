#!/usr/bin/env bash
# MSTeleop × LIBERO-10 (UDP RealSense tracker + Genesis Franka).
# Starts ego-human-demonstration/run_native_demo.sh automatically (like AnyTeleop
# opening the camera in-process), and stops tracker + sim together on exit.
#
# Usage:
#   bash examples/teleop/realsense/run_msteleop_libero10.sh kitchen8
#   bash examples/teleop/realsense/run_msteleop_libero10.sh list
# Skip auto tracker: MSTELEOP_NO_TRACKER=1 bash …/run_msteleop_libero10.sh kitchen3
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
LIBERO10_DIR="$ROOT/examples/teleop/realsense/LIBERO/libero_10"
# shellcheck source=examples/teleop/realsense/_msteleop_tracker.sh
source "$(cd "$(dirname "$0")" && pwd)/_msteleop_tracker.sh"

resolve_demo() {
  case "$1" in
    kitchen3|kitchen_scene3)
      echo "$LIBERO10_DIR/kitchen_scene3.py"
      ;;
    kitchen4|kitchen_scene4)
      echo "$LIBERO10_DIR/kitchen_scene4.py"
      ;;
    kitchen6|kitchen_scene6)
      echo "$LIBERO10_DIR/kitchen_scene6.py"
      ;;
    kitchen8|kitchen_scene8)
      echo "$LIBERO10_DIR/kitchen_scene8.py"
      ;;
    living1|living_room_scene1)
      echo "$LIBERO10_DIR/living_room_scene1.py"
      ;;
    living2_soup|living_room_scene2_soup)
      echo "$LIBERO10_DIR/living_room_scene2_soup_tomato.py"
      ;;
    living2_cheese|living_room_scene2_cheese)
      echo "$LIBERO10_DIR/living_room_scene2_cheese_butter.py"
      ;;
    living5|living_room_scene5)
      echo "$LIBERO10_DIR/living_room_scene5.py"
      ;;
    living6|living_room_scene6)
      echo "$LIBERO10_DIR/living_room_scene6.py"
      ;;
    study1|study_scene1)
      echo "$LIBERO10_DIR/study_scene1.py"
      ;;
    *)
      return 1
      ;;
  esac
}

list_scenes() {
  cat <<'EOF'
MSTeleop LIBERO-10 (10/10; auto-starts RealSense tracker, stops both on exit):
  kitchen3 | kitchen4 | kitchen6 | kitchen8
  living1 | living2_soup | living2_cheese | living5 | living6
  study1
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
  elif [[ -f "$LIBERO10_DIR/$SCENE" ]]; then
    DEMO="$LIBERO10_DIR/$SCENE"
  else
    echo "Unknown LIBERO-10 scene: $SCENE" >&2
    list_scenes >&2
    exit 1
  fi
fi

cd "$ROOT"
msteleop_start_tracker_if_needed
"$PY" "$DEMO" "$@"
