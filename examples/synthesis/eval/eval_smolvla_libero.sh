#!/usr/bin/env bash
# SmolVLA / LeRobot policy 在 Unisis LIBERO synthesis 场景上的评测启动脚本。
# 在仓库根目录执行：bash examples/synthesis/eval/eval_smolvla_libero.sh
#
# 常用环境变量（写在命令前，或 export 后执行）：
#   UNISIS_DISABLE_UNITY=1   关闭 Unity 同步（headless / 本地调试推荐）
#   MUJOCO_GL=egl             部分环境需要；Genesis 评测一般可不设
#
# ---------------------------------------------------------------------------
# 所有 CLI 参数说明（对应 eval_smolvla_libero.py）
# 带「默认」的项可省略；布尔开关未写时按 Python 侧 default 行为。
# ---------------------------------------------------------------------------
#
# 【必填】
#   --policy.path=<path>
#       本地或 Hub 上的 pretrained_model 目录。
#
#   --output-dir=<path>
#       输出目录，会写入 eval_info.json 和日志。
#
# 【Policy】
#   --policy.device=cuda|cpu
#       推理设备。默认 cuda；无 GPU 时用 cpu。
#
#   --policy.empty-cameras=<int>
#       覆盖 checkpoint 的 empty_cameras。SmolVLA LIBERO 训练通常为 1（占位第三路相机）。
#       未传时由 checkpoint config 决定。
#
#   --policy.chunk-size=<int>
#       覆盖 checkpoint 的 chunk_size。SmolVLA 默认通常为 50。
#
#   --policy.n-action-steps=<int>
#       覆盖 checkpoint 的 n_action_steps，必须小于等于 chunk_size。默认由 checkpoint config 决定。
#
#   --local-files-only
#       只从本地加载 policy / preprocessor，不访问 Hub。
#
# 【任务选择：二选一】
#   --task-script=<path>
#       单任务调试：指向 examples/synthesis/libero/.../*.yaml.py。
#       指定后默认开启 --debug-actions 与 --show-cameras（可用 --no-* 关闭）。
#
#   --env.task=libero_spatial,libero_object,...
#       批量评测：逗号分隔 suite。默认四个 suite 全开。
#       与 --task-script 互斥（有 task-script 时忽略 suite 扫描）。
#
#   --env.task-ids=0,1,2
#       每个 suite 内只跑指定 0-based 任务索引；默认跑该 suite 下全部任务。
#
#   --env.max-parallel-tasks=<int>
#       并行评测任务数。默认 1；>1 时不可用 --show-cameras。
#
# 【评测规模】
#   --eval.n-episodes=<int>
#       每个任务的 episode 数。默认 10。
#
#   --eval.batch-size=<int>
#       兼容 lerobot-eval；Genesis 必须为 1。
#
#   --seed=<int>
#       Genesis 与模型推理共用的随机种子；Python 默认不设置。
#       默认单进程模式只在整次评测开始时设置一次模型随机种子；所有 task 复用同一个
#       policy 和连续推进的 RNG 状态，因此后续 task 的模型随机序列会受到前面 task
#       推理步数、提前结束或报错的影响。单独运行某个 task 时，其结果可能与完整 suite
#       中的同一 task 不同。
#       --env.max-parallel-tasks>1 时，每个 task worker 会在加载 policy 前重新设置该 seed，
#       所以并行模式与默认单进程模式的随机序列语义并不完全相同。
#
#   --max-steps=<int>
#       单 episode 最大步数；默认按 suite 自动（如 libero_object=280）。
#
#   --num-steps-wait=<int>
#       reset + settle 后、policy 开始前的零动作等待步数。默认 10。
#
#   --replay-hz=<float>
#       策略控制频率（Hz），对齐 ReplayEnv.step_action。默认 20，贴近官方 LIBERO rollout。
#       如果训练数据的 action 是帧间 eef delta，可临时改成录制 fps 做诊断。
#
# 【观测 / 相机】
#   --camera-res <W> <H>
#       策略相机分辨率，须与训练一致。默认 256 256。
#
#   --rename-map='<json>'
#       观测 key 重命名，须与训练 preprocessor 一致。默认：
#       {"observation.images.image":"observation.images.camera1",
#        "observation.images.image2":"observation.images.camera2"}
#
# 【仿真 / 执行】
#   --vis
#       打开 Genesis 3D viewer（与 OpenCV 相机预览无关）。
#
#   --libero-y-flip
#       在 ReplayEnv 中对 action 的 Y 轴分量取反（遗留 LIBERO 坐标修正）。
#
#   --no-early-stop
#       目标已满足时不提前结束 episode，跑满 max-steps。
#
# 【调试日志】
#   --debug-actions / --no-debug-actions
#       打印 postprocess 后的物理 action。--task-script 时默认开启。
#
#   --debug-actions-interval=<int>
#       每 N 步打印一次 action。默认 1。
#
#   --debug-actions-limit=<int>
#       每 episode 最多打印多少步 action。默认 500。
#
#   --show-cameras / --no-show-cameras
#       OpenCV 实时窗口：左 front / 右 wrist。--task-script 时默认开启。
#
#   --show-cameras-interval=<int>
#       相机预览刷新间隔（步）。默认 1。
#
#   --show-cameras-scale=<int>
#       预览窗口放大倍数。默认 2。
#
#   --progress-log-interval=<int>
#       每 N 步打印 rollout 进度；0 关闭。默认 50。
#
# ---------------------------------------------------------------------------

set -euo pipefail

seed=0  # 在这里配置随机种子

UNISIS_DISABLE_UNITY="${UNISIS_DISABLE_UNITY:-1}" \
uv run --with "lerobot[smolvla]>=0.6.1" python examples/synthesis/eval/eval_smolvla_libero.py \
  --policy.path=./output/train/smolvla_unisis_test3/060000/pretrained_model \
  --policy.device=cpu \
  --policy.empty-cameras=1 \
  --policy.chunk-size=20 \
  --policy.n-action-steps=10 \
  --task-script examples/synthesis/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.yaml.py \
  --eval.n-episodes=10 \
  --seed="${seed}" \
  --rename-map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --output-dir=./output/eval/smolVLA_last_ketchup_cpu \
  --replay-hz 10 \
  --max-steps 200 \
  --vis \
  --record-cameras
