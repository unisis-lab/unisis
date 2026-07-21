#!/usr/bin/env bash

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2

seed=0  # 在这里配置随机种子
policy_path="/home/lky/lerobot-train/outputs/train/smolvla_agent_002_living_room/checkpoints/100000"

# 添加场景时，只需在这里追加 Agent 任务脚本。
task_scripts=(
  "/mnt/archive/temp_zhy/Scenes/Codex-restriction/living_room/002_living_room/agent/20260711_180450/latest_repaired.py"
)
camera_pos=(1.4413 -0.3218 1.5130)
camera_lookat=(0.6007 -0.3237 0.9714)
checkpoint_name="$(basename "${policy_path}")"

for index in "${!task_scripts[@]}"; do
  task_script="${task_scripts[$index]}"
  task_number=$((index + 1))
  echo "========== task=${task_number}, seed=${seed}, checkpoint=${checkpoint_name} =========="

  uv run python examples/synthesis/eval/eval_smolvla_agent.py \
    --policy.path="${policy_path}" \
    --policy.device=cuda \
    --policy.empty-cameras=1 \
    --policy.chunk-size=20 \
    --policy.n-action-steps=10 \
    --task-script="${task_script}" \
    --eval.n-episodes=50 \
    --max-steps=300 \
    --num-steps-wait=10 \
    --replay-hz=10 \
    --seed="${seed}" \
    --camera-pos "${camera_pos[@]}" \
    --camera-lookat "${camera_lookat[@]}" \
    --camera-fov=40.00 \
    --camera-res=256 256 \
    --rename-map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
    --check-agent \
    --output-dir="./output/eval/task_${task_number}_${seed}/${checkpoint_name}" \
    --record-cameras
done
