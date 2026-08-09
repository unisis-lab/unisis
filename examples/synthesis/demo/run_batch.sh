#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PIDS=()
START_SLEEP_SECONDS=15
RESTART_DELAY_SECONDS=5
FPS_SCENE_YAML=""
LOG_DIR="${REPO_ROOT}/output/demo_logs"
RUN_DIR=""
DEMO_ARGS=()
LIBERO_BASKET_SCENES=(
  "franka_alphabet_soup_basket.yaml"
  "franka_bbq_sauce_basket.yaml"
  "franka_butter_basket.yaml"
  "franka_chocolate_pudding_basket.yaml"
  "franka_cream_cheese_basket.yaml"
  "franka_ketchup_basket.yaml"
  "franka_milk_basket.yaml"
  "franka_orange_juice_basket.yaml"
  "franka_salad_dressing_basket.yaml"
  "franka_tomato_sauce_basket.yaml"
)

print_usage() {
  cat <<EOF
Usage: $0 [--sleep SECONDS] [demo-arguments...]

Batch-start synthesis demos. Demo arguments are passed to every Python script.

Options:
  --fps-scene YAML  Show only FPS lines from the process using this scene YAML.
  --log-dir DIR     Base directory for per-run logs. Default: output/demo_logs.
                    Each run creates a timestamped subdirectory.
  --restart-delay SECONDS
                    Seconds to wait before restarting an exited demo. Default: 5.
  --sleep SECONDS   Seconds to wait after each demo starts. Default: 15.
  -h, --help       Show this help message.

Examples:
  $0 --vis
  $0 --sleep 5 --vis
  $0 --fps-scene franka_ketchup_basket.yaml --vis
  $0 --log-dir /tmp/demo_logs --vis
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --sleep)
        if [[ $# -lt 2 ]]; then
          echo "Error: --sleep requires a value." >&2
          exit 2
        fi
        START_SLEEP_SECONDS="$2"
        shift 2
        ;;
      --fps-scene)
        if [[ $# -lt 2 ]]; then
          echo "Error: --fps-scene requires a value." >&2
          exit 2
        fi
        FPS_SCENE_YAML="$2"
        shift 2
        ;;
      --log-dir)
        if [[ $# -lt 2 ]]; then
          echo "Error: --log-dir requires a value." >&2
          exit 2
        fi
        LOG_DIR="$2"
        shift 2
        ;;
      --restart-delay)
        if [[ $# -lt 2 ]]; then
          echo "Error: --restart-delay requires a value." >&2
          exit 2
        fi
        RESTART_DELAY_SECONDS="$2"
        shift 2
        ;;
      -h|--help)
        print_usage
        exit 0
        ;;
      --)
        shift
        DEMO_ARGS+=("$@")
        break
        ;;
      *)
        DEMO_ARGS+=("$1")
        shift
        ;;
    esac
  done

  if ! [[ "${START_SLEEP_SECONDS}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Error: --sleep must be a non-negative number." >&2
    exit 2
  fi
  if ! [[ "${RESTART_DELAY_SECONDS}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Error: --restart-delay must be a non-negative number." >&2
    exit 2
  fi
}

matches_fps_scene() {
  local scene_yaml="$1"

  [[ -n "${FPS_SCENE_YAML}" ]] || return 1
  [[ "${scene_yaml}" == "${FPS_SCENE_YAML}" ]] && return 0
  [[ "${scene_yaml##*/}" == "${FPS_SCENE_YAML##*/}" ]]
}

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

supervise_demo() {
  local script_name="$1"
  local port="$2"
  local scene_yaml="$3"
  local log_file="$4"
  shift 4

  local child_pid=""
  local exit_status=0
  local restart_count=0

  stop_supervisor() {
    trap - INT TERM
    if [[ -n "${child_pid}" ]]; then
      kill -TERM "${child_pid}" 2>/dev/null || true
      wait "${child_pid}" 2>/dev/null || true
    fi
    exit 0
  }

  trap stop_supervisor INT TERM

  while true; do
    restart_count=$((restart_count + 1))
    printf '[%s] Starting %s (scene=%s, port=%s, attempt=%s)\n' \
      "$(date '+%Y-%m-%d %H:%M:%S')" \
      "${script_name}" "${scene_yaml}" "${port}" "${restart_count}" \
      | tee -a "${log_file}"

    if matches_fps_scene "${scene_yaml}"; then
      uv run python "examples/synthesis/demo/${script_name}.py" \
        "$@" --show-fps-console --port "${port}" \
        > >(tee -a "${log_file}" | grep --line-buffered -i "fps") \
        2> >(tee -a "${log_file}" >&2 | grep --line-buffered -i "fps" >&2) &
    else
      uv run python "examples/synthesis/demo/${script_name}.py" \
        "$@" --port "${port}" >> "${log_file}" 2>&1 &
    fi
    child_pid="$!"

    if wait "${child_pid}"; then
      exit_status=0
    else
      exit_status=$?
    fi
    child_pid=""

    printf '[%s] %s exited with status %s; restarting in %s seconds\n' \
      "$(date '+%Y-%m-%d %H:%M:%S')" \
      "${script_name}" "${exit_status}" "${RESTART_DELAY_SECONDS}" \
      | tee -a "${log_file}" >&2

    if [[ "${RESTART_DELAY_SECONDS}" != "0" ]]; then
      sleep "${RESTART_DELAY_SECONDS}" &
      child_pid="$!"
      wait "${child_pid}" || true
      child_pid=""
    fi
  done
}

start_demo() {
  local script_name="$1"
  local port="$2"
  local scene_yaml="$3"
  shift 3

  local log_file="${RUN_DIR}/${script_name}_${port}.log"
  echo "Supervising ${script_name} with scene ${scene_yaml} on port ${port} (log: ${log_file})"
  supervise_demo "${script_name}" "${port}" "${scene_yaml}" "${log_file}" "$@" &
  PIDS+=("$!")

  if [[ "${START_SLEEP_SECONDS}" != "0" ]]; then
    sleep "${START_SLEEP_SECONDS}"
  fi
}

trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

parse_args "$@"

cd "${REPO_ROOT}"

RUN_DIR="${LOG_DIR}/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "${RUN_DIR}"
echo "Logs for this run: ${RUN_DIR}"

start_demo "franka_black_bowl_bottom_drawer_demo" 6088 \
  "franka_black_bowl_bottom_drawer.yaml" "${DEMO_ARGS[@]}"
start_demo "franka_yellow_white_mug_microwave_demo" 6388 \
  "franka_yellow_white_mug_microwave.yaml" "${DEMO_ARGS[@]}"
start_demo "franka_screw_to_nut_contact_demo" 6688 \
  "franka_bolt_nut.yaml" "${DEMO_ARGS[@]}"

port=7288
for scene_yaml in "${LIBERO_BASKET_SCENES[@]}"; do
  start_demo "franka_libero_object_basket_demo" "${port}" "${scene_yaml}" \
    "${DEMO_ARGS[@]}" --scene-yaml "${scene_yaml}"
  port=$((port + 300))
done

echo "All synthesis demos started. Press Ctrl+C to stop them."
wait "${PIDS[@]}"
PIDS=()
