#!/usr/bin/env bash
# AnyTeleop × non-LIBERO-10 suites (goal / object / libero_90).
# For LIBERO-10 use: run_anyteleop_libero10.sh
#
# Usage:
#   bash examples/teleop/anyteleop/run_anyteleop_libero.sh bowl_plate
#   bash examples/teleop/anyteleop/run_anyteleop_libero.sh list
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
LIBERO_DIR="$ROOT/examples/teleop/anyteleop/libero"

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
AnyTeleop other LIBERO suites (not libero_10):
  kitchen5_90 | bowl_plate | wine_cabinet | alphabet_soup
For LIBERO-10 (10 tasks): bash examples/teleop/anyteleop/run_anyteleop_libero10.sh list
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
  --)
    shift
    DEMO="${1:?need demo .py path}"
    shift
    ;;
  *)
    shift
    if DEMO="$(resolve_demo "$SCENE")"; then
      :
    elif [[ -f "$SCENE" ]]; then
      DEMO="$SCENE"
    else
      echo "Unknown scene: $SCENE" >&2
      list_scenes >&2
      exit 1
    fi
    ;;
esac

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
