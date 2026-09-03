#!/usr/bin/env bash

set -euo pipefail

scenes_root="${SCENES_ROOT:-output/111生成的场景/Codex-restriction}"
agent_run_prefix="${AGENT_RUN_PREFIX:-full-deepseek-v4-pro-qwen3.7-plus-sr10-pr20-s0-t20260720}"
episodes="${EPISODES:-10}"
jobs="${JOBS:-3}"
output_dir="${OUTPUT_DIR:-output/agent_datasets/record_data}"

uv run python examples/synthesis/agent/record_generated_scenes_dataset.py \
  "${scenes_root}" \
  "${agent_run_prefix}" \
  --rooms living_room meeting_room office \
  --scenes-per-room 30 \
  --episodes "${episodes}" \
  --jobs "${jobs}" \
  --output-dir "${output_dir}" \
  --add-ground \
  "$@"
