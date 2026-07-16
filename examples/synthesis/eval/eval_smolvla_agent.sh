export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2

seed=0  # 在这里配置随机种子

for step in 020000 040000 060000 080000 100000; do
  echo "========== seed=${seed}, checkpoint=${step} =========="

  uv run python examples/synthesis/eval/eval_smolvla_agent.py \
    --policy.path="/home/lky/lerobot-train/outputs/train/smolvla_agent_002_living_room/checkpoints/${step}" \
    --policy.device=cuda \
    --policy.empty-cameras=1 \
    --policy.chunk-size=20 \
    --policy.n-action-steps=10 \
    --task-script=/mnt/archive/temp_zhy/Scenes/Codex-restriction/living_room/002_living_room/agent/20260711_180450/latest_repaired.py \
    --eval.n-episodes=50 \
    --max-steps=300 \
    --num-steps-wait=10 \
    --replay-hz=10 \
    --seed="${seed}" \
    --camera-pos 1.4413 -0.3218 1.5130 \
    --camera-lookat 0.6007 -0.3237 0.9714 \
    --camera-fov 40.00 \
    --camera-res 256 256 \
    --rename-map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
    --check-agent \
    --output-dir="./output/eval/002_living_room_${seed}/${step}" \
    --record-cameras
done