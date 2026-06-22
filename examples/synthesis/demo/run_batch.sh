#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PIDS=()

cleanup() {
  trap - INT TERM EXIT
  if [[ ${#PIDS[@]} -eq 0 ]]; then
    return
  fi

  echo
  echo "Stopping all synthesis demos..."
  kill -TERM "${PIDS[@]}" 2>/dev/null || true
  wait "${PIDS[@]}" 2>/dev/null || true
}

start_demo() {
  local script_name="$1"
  local port="$2"
  shift 2

  echo "Starting ${script_name} on port ${port}"
  uv run python "examples/synthesis/demo/${script_name}.py" \
    "$@" --port "${port}" &
  PIDS+=("$!")
}

trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

cd "${REPO_ROOT}"

start_demo "franka_libero_object_basket_demo" 6088 "$@"
start_demo "franka_black_bowl_bottom_drawer_demo" 6388 "$@"
start_demo "franka_yellow_white_mug_microwave_demo" 6688 "$@"
start_demo "franka_screw_to_nut_contact_demo" 7288 "$@"

echo "All synthesis demos started. Press Ctrl+C to stop them."
wait "${PIDS[@]}"
PIDS=()
