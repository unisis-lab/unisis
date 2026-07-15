#!/usr/bin/env bash

set -euo pipefail

uv run python examples/synthesis/eval/eval_smolvla_agent.py \
  --policy.path=/Users/shiinarikka/PycharmProjects/unisis/output/train/smolvla_agent_002_living_room/040000 \
  --policy.device=cpu \
  --policy.empty-cameras=1 \
  --policy.chunk-size=20 \
  --policy.n-action-steps=10 \
  --task-script=output/new_generate_scene/002_living_room/agent/20260711_180450/latest_repaired.py \
  --eval.n-episodes=10 \
  --max-steps=100 \
  --num-steps-wait=10 \
  --replay-hz=10 \
  --camera-pos 2.0346 -0.0174 2.3629 \
  --camera-lookat 1.2970 -0.0111 1.6876 \
  --camera-fov=40.00 \
  --camera-res 256 256 \
  --rename-map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --check-agent \
  --agent-check-settle-steps=0 \
  --early-stop-check-interval=10 \
  --output-dir=./output/eval/002_living_room \
  --show-cameras \
  --show-cameras-scale=2 \
  --record-cameras \
  --debug-actions \
  --debug-actions-interval=1
