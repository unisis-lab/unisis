#!/usr/bin/env bash

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2

scenes_root="/mnt/archive/temp_zhy/Scenes/Codex-restriction/living_room"
scene_group="living_room"
scene_ids=(2 3 5 6 7 8 10 11 12 14)
policy_checkpoint_root="./output/train/smolvla_agent_living_room_002_003_005_006_007_008_010_011_012_014/checkpoints"
checkpoint_steps=(10000 20000)
# 每个 worker 都会在 CUDA_VISIBLE_DEVICES 指定的 GPU 上单独加载模型。
max_parallel_tasks=6

exec uv run --with "lerobot[smolvla]>=0.6.1" python examples/synthesis/eval/eval_smolvla_agent_batch.py \
  --scenes-root="${scenes_root}" \
  --scene-group="${scene_group}" \
  --scene-ids "${scene_ids[@]}" \
  --policy-checkpoint-root="${policy_checkpoint_root}" \
  --checkpoint-steps "${checkpoint_steps[@]}" \
  --env.max-parallel-tasks="${max_parallel_tasks}" \
  "$@"
