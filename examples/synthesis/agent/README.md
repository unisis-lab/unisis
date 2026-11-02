# Agent 使用手册

本文档介绍已有 Agent 脚本的单任务执行、数据集录制与回放，以及 SmolVLA 评估。

所有命令都应在仓库根目录执行：

```bash
cd <EXAMPLE_REPO_ROOT>
```

本文使用以下占位符，运行时替换为实际值：

| 占位符 | 含义 |
| --- | --- |
| `<EXAMPLE_SCENE_YAML>` | 场景的 `scene.yaml` |
| `<EXAMPLE_SCENE_DIR>` | 包含 `scene.yaml` 的场景目录 |
| `<EXAMPLE_TASK>` | 自然语言任务描述 |
| `<EXAMPLE_AGENT_SCRIPT>` | Agent 生成的 `latest.py` |
| `<EXAMPLE_DATASET_ROOT>` | 一个本地 LeRobot 数据集目录 |
| `<EXAMPLE_REPO_ID>` | LeRobot repo id，例如 `namespace/task_name` |
| `<EXAMPLE_POLICY_PATH>` | checkpoint 或其 `pretrained_model` 目录 |
| `<EXAMPLE_OUTPUT_DIR>` | 输出目录 |

推荐工作流：

1. 准备已有 Agent script 及其对应场景。
2. 确认脚本含有 `SCENE_YAML`、`TASK_TEXT` 和最终态检查所需的 `SUBTASKS_JSON`。
3. 用 `check_agent_script.py` 验证脚本执行和最终态检查。
4. 先确认相机，再录制一个 episode 并检查结果。
5. 用 dataset viewer 检查图像，用 replay 检查 action。
6. 训练 policy 后用 `eval_smolvla_agent.py` 评估。

## 预览场景并获取主相机参数

录制数据集或 eval 前，先加载 scene YAML，在 Genesis viewer 中调整到
需要的主相机视角：

```bash
uv run python examples/synthesis/scene_yaml/load_scene_yaml.py \
  --scene-yaml <EXAMPLE_SCENE_YAML> \
  --print-camera \
  --camera-print-interval 0.5
```

脚本会始终打开 Genesis viewer。在 viewer 中移动相机时，终端会持续打印
可直接复制给 recorder 和 eval 的参数：

```text
[camera] --camera-pos <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> --camera-lookat <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> --camera-fov <EXAMPLE_FOV>
```

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--scene-yaml` | 要加载的场景 YAML | 必填 |
| `--print-camera` | 持续打印 viewer 当前的 position、look-at 和 FOV | 关闭 |
| `--camera-print-interval` | 两次相机参数打印的时间间隔 | `0.5` 秒 |
| `--steps` | 运行指定仿真步数后退出；不传则持续预览 | 不限制 |
| `--add-ground` | scene YAML 没有地面时添加默认地面 | 关闭 |

得到的 `--camera-pos`、`--camera-lookat` 和 `--camera-fov` 应同时用于数据
集录制和 eval。

## 执行 script 并检查最终状态

```bash
uv run python examples/synthesis/agent/check_agent_script.py \
  <EXAMPLE_AGENT_SCRIPT> \
  --settle-steps 10 \
  --vis
```

该脚本会先执行完整 Agent script，再只运行 Agent subtask 最终态检查，不使用
LIBERO task-level goal checker。执行过程默认录制为 MP4；默认路径是
`output/agent_script_check_recordings/<script>_<timestamp>.mp4`。

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--settle-steps` | 最终态检查前额外等待的仿真步数 | `10` |
| `--viewer-steps` | 开启 `--vis` 后，检查结束继续显示的步数 | `1000` |
| `--add-ground` / `--no-add-ground` | YAML 没有 plane 时是否补默认地面 | 开启 |
| `--output` | 指定 MP4 输出路径 | 自动生成带时间戳的路径 |
| `--output-dir` | 未传 `--output` 时使用的视频目录 | `output/agent_script_check_recordings` |
| `--camera-pos` | 录像相机世界坐标 | BaseEnv 默认相机位置 |
| `--camera-lookat` | 录像相机 look-at 点 | BaseEnv 默认 look-at |
| `--camera-fov` | 录像相机视场角 | BaseEnv 默认 FOV |
| `--camera-res` | 录像分辨率 `WIDTH HEIGHT` | `1280 720` |
| `--record-fps` | 录像采样和 MP4 帧率 | `60` |
| `--result-json` | 可选的机器可读最终检查结果 | 不写入 |
| `--seed` | Genesis 随机种子 | `None` |
| `--vis` | 显示 Genesis viewer | 关闭 |

## 录制 Agent 数据集

### 录制一个 episode

```bash
uv run python examples/synthesis/agent/record_agent_dataset.py \
  <EXAMPLE_AGENT_SCRIPT> \
  --repo-id <EXAMPLE_REPO_ID> \
  --output-dir <EXAMPLE_DATASET_OUTPUT_DIR> \
  --camera-pos <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> \
  --camera-lookat <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> \
  --camera-fov 40 \
  --camera-res 256 256
```

最终数据集目录为：

```text
<EXAMPLE_DATASET_OUTPUT_DIR>/<EXAMPLE_REPO_ID>
```

### 聚合多个任务的数据集

建议先为每个任务分别录制数据集，再用 LeRobot 官方聚合实现生成一个多任务数据集：

```bash
uv run python examples/synthesis/agent/aggregate_agent_datasets.py \
  record_data/task_01 \
  record_data/task_02 \
  record_data/task_03 \
  --output-repo-id record_data/agent_multi_task \
  --dataset-root output/agent_datasets
```

源数据集不会被修改。聚合过程会重新生成 episode、frame、task、parquet 和视频
索引，并保留每个任务各自的语言指令。所有源数据集必须使用兼容的 FPS、robot type
和 feature schema。目标目录已存在时命令会拒绝覆盖。

聚合结果可以直接交给标准 `lerobot-train`：

```bash
lerobot-train \
  --dataset.repo_id=record_data/agent_multi_task \
  --dataset.root=output/agent_datasets/record_data/agent_multi_task \
  ...
```

默认会拼接兼容的视频和 parquet 文件；如需保留独立源文件，可分别传入
`--no-concatenate-videos` 和 `--no-concatenate-data`。

## 预览已录制数据集

使用 LeRobot 自带 viewer 查看一个 episode 的 front/wrist 视频和 action：

```bash
.venv/bin/lerobot-dataset-viz \
  --repo-id <EXAMPLE_REPO_ID> \
  --root <EXAMPLE_DATASET_ROOT> \
  --mode local \
  --episode-index 0 \
  --num-workers 0
```

`--episode-index` 控制预览哪个全局 episode，默认建议从 `0` 开始检查。

## Replay Agent 数据集

```bash
uv run python examples/synthesis/agent/replay_agent_dataset.py \
  <EXAMPLE_AGENT_SCRIPT> \
  --root <EXAMPLE_DATASET_ROOT> \
  --episode-index 0 \
  --replay-hz 10 \
  --vis \
  --check-agent \
  --agent-check-settle-steps 10
```

Replay 只使用数据集中的 7D action；数据集相机图像不参与控制。

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--root` | 本地 LeRobot 数据集目录 | 必填 |
| `--repo-id` | repo id | 从 `root` 最后两级目录推断 |
| `--episode-index` | 要 replay 的全局 episode index | 与下一参数二选一 |
| `--task-episode-index` | `TASK_TEXT` 匹配结果中的第 N 个 episode | 与上一参数二选一 |
| `--replay-hz` | action replay 频率 | `10` Hz |
| `--max-frames` | 最多考虑多少个 episode frame | 不限制 |
| `--include-initial-action` | 执行 frame 0 的历史 action | 关闭，默认跳过 frame 0 |
| `--check-agent` | replay 后执行 Agent 最终态 subtask check | 关闭 |
| `--agent-check-settle-steps` | 最终态检查前等待步数 | `10` |
| `--gripper-force-threshold` | replay 闭爪 force 阈值 | `0.012` |
| `--disable-grasp-force` | replay 闭爪时不持续施加 grasp force | 关闭 |
| `--vis` | 显示 Genesis viewer | 关闭 |
| `--seed` | Genesis seed | `None` |
| `--add-floor` | 添加 BaseEnv 默认地面 | 关闭 |
| `--libero-y-flip` | 使用旧 LIBERO Y 轴 action 翻转 | 关闭；Agent 场景通常不要开启 |

旧 script 没有 `SUBTASKS_JSON` 时仍可 replay，但开启 `--check-agent` 前必须先
修复 script。

## Eval SmolVLA Agent

```bash
uv run --with 'lerobot[smolvla]>=0.6.1' python examples/synthesis/eval/eval_smolvla_agent.py \
  --policy.path=<EXAMPLE_POLICY_PATH> \
  --policy.device=cpu \
  --policy.empty-cameras=1 \
  --task-script=<EXAMPLE_AGENT_SCRIPT> \
  --eval.n-episodes=10 \
  --max-steps=200 \
  --num-steps-wait=10 \
  --replay-hz=10 \
  --camera-pos <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> \
  --camera-lookat <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> \
  --camera-fov=40 \
  --camera-res 256 256 \
  --rename-map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --check-agent \
  --agent-check-settle-steps=0 \
  --early-stop-check-interval=10 \
  --output-dir=<EXAMPLE_OUTPUT_DIR> \
  --show-cameras \
  --debug-actions
```

`--policy.path` 可以指向 checkpoint 目录，也可以直接指向其中包含
`config.json` 的 `pretrained_model` 目录。

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--policy.device` | policy device | `cuda` |
| `--policy.empty-cameras` | 覆盖 SmolVLA empty camera 数 | 使用 checkpoint 配置 |
| `--policy.chunk-size` | 覆盖生成 action chunk 长度 | 使用 checkpoint 配置 |
| `--policy.n-action-steps` | 每次推理后实际执行多少个 queued action | 使用 checkpoint 配置 |
| `--task-script` | Agent `latest.py` | 必填 |
| `--task-text` | 覆盖 script 中的 `TASK_TEXT` | 不覆盖 |
| `--eval.n-episodes` | eval episode 数 | `10` |
| `--eval.batch-size` | 兼容参数；Genesis 只支持 `1` | `1` |
| `--max-steps` | 每个 episode 最大 policy step | `500` |
| `--num-steps-wait` | reset/settle 后的等待 action 数 | `10` |
| `--replay-hz` | policy 控制频率 | `20` Hz；通常改成录制时的 `10` Hz |
| `--camera-pos` / `--camera-lookat` | front policy camera 位姿 | 必填，必须与录制一致 |
| `--camera-fov` | front camera FOV | `40` 度 |
| `--camera-res` | policy 图像分辨率 | `256 256` |
| `--rename-map` | eval observation key 到训练 key 的 JSON 映射 | 使用内置默认映射 |
| `--check-agent` / `--no-check-agent` | 开启 rollout 中的提前停止检查和最终检查 | 开启 |
| `--early-stop-check-interval` | 每执行 N 个 policy action step 检查一次，成功后提前停止 | `10` |
| `--agent-check-settle-steps` | rollout 结束后、最终检查前的仿真等待步数；不影响中途检查 | `0` |
| `--output-dir` | `eval_info.json` 和可选视频输出目录 | 必填 |
| `--seed` | Genesis seed | `None` |
| `--vis` | 显示 Genesis viewer | 关闭 |
| `--add-floor` / `--no-add-floor` | 是否在场景缺少地面时添加默认地面 | 开启 |
| `--local-files-only` | 禁止从 Hugging Face 下载文件 | 关闭 |

`--num-steps-wait` 当前执行的等待 action 是：

```text
[0, 0, 0, 0, 0, 0, 1]
```

也就是机械臂保持不动、夹爪保持张开，不会在模型第一次推理前闭爪。

### 实时预览和录像

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--show-cameras` | 实时显示 front/wrist OpenCV panel | 关闭 |
| `--show-cameras-interval` | 每 N 个 policy step 刷新预览 | `1` |
| `--show-cameras-scale` | 预览窗口放大倍数 | `2` |
| `--record-cameras` | 将 front/wrist panel 录制为 MP4 | 关闭 |
| `--record-cameras-dir` | MP4 输出根目录 | `<output-dir>/videos` |
| `--record-cameras-fps` | MP4 FPS | `replay-hz / show-cameras-interval` |

### 调试日志

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--debug-actions` | 打印反归一化后的 policy action | 关闭 |
| `--debug-actions-interval` | 每 N 个 step 打印一次 action | `1` |
| `--debug-actions-limit` | 每个 episode 最多打印到第几个 step | `500` |
| `--progress-log-interval` | 每 N 步打印 rollout 进度；`0` 禁止 | `50` |

首次排查建议不要覆盖 `--policy.chunk-size` 和
`--policy.n-action-steps`，先严格使用 checkpoint 的训练配置。确认正常后，可以只
减小 `n-action-steps` 来提高重新推理频率。`max-steps` 应覆盖完整示范长度。
