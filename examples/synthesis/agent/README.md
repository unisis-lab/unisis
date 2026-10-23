# quick check
uv run python examples/synthesis/agent/run_paper_experiment_batch.py \
  --scenes-dir /mnt/archive/temp_zhy/Scenes/Codex-restriction/living_room \
  --batch-id full_seed0_20260719 \
  --variant full \
  -- --cpu --seed 0

uv run python examples/synthesis/agent/record_agent_dataset.py \
  output/new_generate_scene/002_living_room_Figure3.1/agent/20260711_180450/latest_repaired.py \
  --repo-id record_data/002_living_room \
  --output-dir output/agent_datasets \
  --record-hz 10 \
  --cameras front,wrist \
  --camera-pos 1.4413 -0.3218 1.5130 \
  --camera-lookat 0.6007 -0.3237 0.9714 \
  --camera-fov 40.00 \
  --camera-res 256 256 \
  --seed 0

lerobot-dataset-viz \
  --repo-id=local/002_living_room \
  --root=output/agent_datasets/record_data/002_living_room \
  --episode-index=0 \
  --num-workers=0


uv run python examples/synthesis/agent/record_agent_dataset_batch.py \
  /mnt/archive/temp_zhy/Scenes/Codex-restriction/living_room/002_living_room/agent/20260711_180450/latest.py \
  --episodes 10 \
  --repo-id record_data/002_living_room \
  --camera-pos 1.4413 -0.3218 1.5130 \
  --camera-lookat 0.6007 -0.3237 0.9714 \
  --camera-fov 40.00

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 uv run --extra train --with 'lerobot[smolvla]>=0.6.1' lerobot-train \
  --dataset.repo_id=local/002_living_room \
  --dataset.root=/home/lky/unisis/output/agent_datasets/record_data/002_living_room \
  --dataset.use_imagenet_stats=false \
  --policy.path=lerobot/smolvla_base \
  --policy.repo_id=local/smolvla_unisis_libero \
  --policy.device=cuda \
  --policy.empty_cameras=1 \
  --policy.push_to_hub=false \
  --rename_map='{"observation.images.front":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --output_dir=./outputs/train/smolvla_agent_002_living_room \
  --job_name=smolvla_agent_002_living_room \
  --steps=100000 \
  --batch_size=64 \
  --num_workers=4 \
  --save_freq=10000 \
  --log_freq=200
# Agent 使用手册

本文档汇总 Agent 的常用工作流：启动 Agent、运行论文实验、预览视角、修复生成
脚本、检查最终状态、录制与预览数据集、replay，以及 SmolVLA eval。

所有命令都应在仓库根目录执行：

```bash
cd <EXAMPLE_REPO_ROOT>
```

本文使用以下占位符，运行时替换为实际值：

| 占位符 | 含义 |
| --- | --- |
| `<EXAMPLE_SCENE_YAML>` | 场景的 `scene.yaml` |
| `<EXAMPLE_SCENE_DIR>` | 包含 `scene.yaml` 的场景目录 |
| `<EXAMPLE_SCENES_DIR>` | 包含多个场景目录的根目录 |
| `<EXAMPLE_TASK>` | 自然语言任务描述 |
| `<EXAMPLE_AGENT_SCRIPT>` | Agent 生成的 `latest.py` 或修复脚本 |
| `<EXAMPLE_DATASET_ROOT>` | 一个本地 LeRobot 数据集目录 |
| `<EXAMPLE_REPO_ID>` | LeRobot repo id，例如 `namespace/task_name` |
| `<EXAMPLE_POLICY_PATH>` | checkpoint 或其 `pretrained_model` 目录 |
| `<EXAMPLE_OUTPUT_DIR>` | 输出目录 |

推荐工作流：

1. 用 `run_agent.py` 或 `run_paper_experiment.py` 生成并验证 Agent script。
2. 老脚本缺少 `SUBTASKS_JSON` 时先运行修复脚本。
3. 用 `check_agent_script.py` 验证脚本执行和最终态检查。
4. 先确认相机，再用 batch recorder 录制多个 episode。
5. 用 dataset viewer 检查图像，用 replay 检查 action。
6. 训练 policy 后用 `eval_smolvla_agent.py` 评估。

## 启动普通 Agent

```bash
uv run python examples/synthesis/agent/run_agent.py \
  --scene-yaml <EXAMPLE_SCENE_YAML> \
  --task "<EXAMPLE_TASK>" \
  --cpu \
  --vis
```

常用参数：

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--scene-yaml` | 指定场景 YAML | `franka_ketchup_basket.yaml`，实际使用时建议显式传入 |
| `--task` | 覆盖场景中的任务文本 | 读取 scene YAML 的 language/task 字段 |
| `--cpu` | 使用 CPU backend | 关闭，即默认使用 GPU |
| `--vis` | 显示 Genesis viewer | 关闭 |
| `--seed` | Genesis 随机种子 | `None` |
| `--add-floor` | 场景没有地面时添加默认地面 | 关闭 |
| `--min-agent-successes` | 冻结 plan 前要求 Agent 成功的次数 | `3` |
| `--validation-runs` | 冻结 plan 后、不调用 LLM 的验证次数；`0` 表示跳过 | `1` |
| `--max-subtask-retries` | 单个 subtask 的最大重试次数 | `10` |
| `--max-primitive-retries` | 单个 primitive 的 execute-check-revise 最大次数 | `20` |
| `--interactive-revise` | revise 前请求人工输入一行指导 | 关闭 |
| `--enable-revise-visual-guidance` | revise 时调用视觉 LLM | 关闭 |
| `--disable-revise-vision-capture` | 禁止 revise 前自动截图 | 关闭，即默认截图 |
| `--llm-output-language` | LLM 自然语言字段使用 `zh` 或 `en` | `en` |
| `--log-level` | `info` 或 `debug`；`debug` 打印 prompt 和流式输出 | `info` 或环境变量配置 |

常用输出参数：

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--script-output-dir` | Agent 最终 Python script 输出目录 | `output/agent_scripts` |
| `--report-output-dir` | Markdown report 输出目录 | `output/agent_reports` |
| `--vision-output-dir` | revise 图片输出目录 | `output/agent_vision` |
| `--llm-transcript-dir` | LLM 原始请求和响应目录 | `output/agent_llm` |
| `--disable-llm-transcript` | 禁止保存 LLM transcript | 关闭，即默认保存 |
| `--run-id` | 本次运行 id | 自动生成 |
| `--run-meta` | 将运行元数据写到指定 JSON | 默认不单独写入 |

每次运行还会在 report 输出目录写入独立的 `revise_stats.json`。其中
`revise_count` 表示实际发生的 primitive revise LLM 调用次数，并包含按 tool、
失败原因分类的计数和逐次 revise 事件。论文实验目录下的 `run_meta.json` 与
batch `summary.json` 也会记录该统计文件路径和 revise 次数。

## 启动论文实验 Agent

### 单场景实验

```bash
uv run python examples/synthesis/agent/run_paper_experiment.py \
  --scene <EXAMPLE_SCENE_DIR> \
  --run-id <EXAMPLE_RUN_ID> \
  --cpu \
  --vis
```

该 wrapper 会自动：

- 找到场景目录中的 `scene.yaml`；
- 将 report、script 和 `run_meta.json` 写入
  `<EXAMPLE_SCENE_DIR>/agent/<EXAMPLE_RUN_ID>/`；
- 启用 revise-time vision capture 和视觉 LLM guidance；
- 将未识别参数继续传给 `run_agent.py`。

常用参数：

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--scene` | 场景 id、目录名、场景目录或 `scene.yaml` | 必填 |
| `--scenes-root` | 使用短 scene id 搜索时的根目录 | `output/` |
| `--run-id` | `scene/agent/` 下的运行目录名 | 当前时间戳 |
| `--add-floor` / `--no-add-floor` | 是否给 `run_agent.py` 添加地面 | 开启 |
| `--cpu`、`--vis`、`--seed` | 原样转发给普通 Agent | 继承普通 Agent 默认值 |

### 多场景批量实验

```bash
uv run python examples/synthesis/agent/run_paper_experiment_batch.py \
  --scenes-dir <EXAMPLE_SCENES_DIR> \
  --batch-id <EXAMPLE_BATCH_ID> \
  --variant <EXAMPLE_VARIANT> \
  --scene-range 21-30 \
  -- --cpu --seed 0
```

`--` 后的参数会传给每个场景的 `run_paper_experiment.py`，再传给
`run_agent.py`。

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--scenes-dir` | 包含多个 `scene.yaml` 场景目录的根目录 | 必填 |
| `--recursive` | 递归查找 `scene.yaml` | 关闭，只检查直接子目录 |
| `--batch-id` | 批次汇总标识，不再作为每个场景的 run id | 当前时间戳 |
| `--variant` | 传给单场景实验、用于生成参数化 run id 的消融标签 | `full` |
| `--output-json` | 批量结果汇总 JSON | `<scenes-dir>/agent_batch_<batch-id>/summary.json` |
| `--max-scenes` | 最多运行多少个排序后的场景 | 不限制 |
| `--scene-range X-Y` | 只运行排序后第 X 到第 Y 个场景（从 1 开始，包含两端） | 不限制 |
| `--stop-on-error` | 某个场景进程失败后立即停止 | 关闭 |
| `--dry-run` | 只打印命令，不执行也不写 summary | 关闭 |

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

### 调试 Agent revise 多视角

如果需要检查 Agent revise 阶段提供给视觉 LLM 的图片，可以不运行
Agent loop，只捕获 `front/top/left/right` 多视角：

```bash
uv run python examples/synthesis/agent/debug/debug_vision_capture.py \
  --scene-yaml <EXAMPLE_SCENE_YAML> \
  --task "<EXAMPLE_TASK>" \
  --source-object <EXAMPLE_SOURCE_OBJECT> \
  --target-object <EXAMPLE_TARGET_OBJECT> \
  --output-dir <EXAMPLE_OUTPUT_DIR> \
  --cpu \
  --vis
```

固定视角分辨率为 `640x480`。提供 `--source-object` 或 `--target-object` 后，
还会生成与物体相关的相对视角。输出位于：

```text
<EXAMPLE_OUTPUT_DIR>/<timestamp>/debug/
```

其中 `manifest.json` 保存所有图片路径和相机信息。

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--scene-yaml` | 要捕获的场景 | 必填 |
| `--task` | 写入 manifest 的任务文本 | 从 scene YAML 推断，找不到则为空 |
| `--source-object` | source object id，用于相对视角 | 空 |
| `--target-object` | target/container id，用于相对视角 | 空 |
| `--output-dir` | 图片和 manifest 输出根目录 | `output/agent_vision_debug` |
| `--cpu` | 使用 CPU | 关闭 |
| `--vis` | 同时显示 Genesis viewer | 关闭 |
| `--seed` | Genesis 随机种子 | `None` |

使用已有 manifest 单独测试视觉 observer：

```bash
uv run python examples/synthesis/agent/debug/debug_vision_observer.py \
  --manifest <EXAMPLE_MANIFEST_JSON> \
  --mode revise \
  --llm-output-language en
```

`--mode` 默认为 `revise`，也可以使用 `check`。`check` 模式可通过
`--primitive-json '<EXAMPLE_PRIMITIVE_JSON>'` 提供 primitive。

## 修复旧 Agent script

旧 script 没有保存 `SUBTASKS_JSON` 时，先尝试自动修复：

```bash
uv run python examples/synthesis/agent/repair_agent_script_subtasks.py \
  <EXAMPLE_AGENT_SCRIPT>
```

默认在原文件旁生成：

```text
<original-name>_repaired.py
```

自动模式只可靠支持纯 pick/place primitive 序列。混合任务需要显式提供 subtask
JSON：

```bash
uv run python examples/synthesis/agent/repair_agent_script_subtasks.py \
  <EXAMPLE_AGENT_SCRIPT> \
  --subtasks-json <EXAMPLE_SUBTASKS_JSON> \
  --output <EXAMPLE_REPAIRED_SCRIPT>
```

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--output` | 修复后的输出路径 | 原文件旁的 `_repaired.py` |
| `--subtasks-json` | 无法自动推断时提供 subtask 列表 | 不提供，尝试自动推断 |
| `--force` | 允许覆盖已存在的输出文件 | 关闭 |

修复会补充 `SUBTASKS_JSON`、让 `run_task()` 返回 primitive results，并把
`SCENE_YAML` 改写为相对于 script 的路径。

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

### 批量执行已生成的 Agent scripts

batch runner 使用与 paper experiment 相同的 `scene.yaml` 递归发现逻辑，然后在每个
scene 的 `agent` 目录下按 `--agent-run` 查找 `latest.py`。该参数既可以是完整目录名，
也可以是公共前缀；存在多个匹配项时选择名称排序最新的目录：

```bash
uv run python examples/synthesis/agent/check_agent_script_batch.py \
  --scenes-dir <SCENES_DIR> \
  --agent-run <AGENT_RUN_DIR_NAME> \
  --batch-dir <BATCH_OUTPUT_DIR> \
  --seed 0
```

输出结构：

```text
<BATCH_OUTPUT_DIR>/
├── videos/<scene-name>.mp4
├── results/<scene-name>.json
├── logs/<scene-name>.log
└── agent_check_results.json
```

`agent_check_results.json` 不会覆盖 paper experiment batch 已有的 `summary.json`。它会在
每个 scene 完成后持续更新，包含成功/失败数量、缺失的
`latest.py`、失败 subtask 的 action/instruction/reason/evaluation，以及进程异常时的
日志末尾。batch 默认同样会在 YAML 缺少 plane 时补 ground；如需关闭可在末尾传
`-- --no-add-ground`。其他单任务检查参数也可以放在 `--` 后，例如：

```bash
uv run python examples/synthesis/agent/check_agent_script_batch.py \
  --scenes-dir <SCENES_DIR> \
  --agent-run <AGENT_RUN_DIR_NAME> \
  --batch-dir <BATCH_OUTPUT_DIR> \
  --seed 0 \
  -- --camera-res 1920 1080 --record-fps 30
```

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--scenes-dir` | 递归寻找 `scene.yaml` 的根目录 | 必填 |
| `--agent-run` | `agent` 下的完整目录名或公共前缀；多项匹配时选择名称最新项 | 必填 |
| `--batch-dir` | 已有实验 batch 目录；检查产物写入其中且不覆盖 `summary.json` | 必填 |
| `--seed` | 所有场景使用的 Genesis seed | `0` |
| `--max-scenes` | 只运行排序后的前 N 个场景 | 不限制 |
| `--scene-range` | 运行排序后 1-based 的 `X-Y` 范围 | 不限制 |
| `--stop-on-error` | 第一次失败或缺文件时停止 | 关闭 |
| `--dry-run` | 只打印发现结果和命令 | 关闭 |
| `--overwrite` | 允许覆盖该目录中已有的检查产物 | 关闭 |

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

### 批量录制多个 episode

推荐使用 batch recorder，每个 episode 启动一个独立进程：

```bash
uv run python examples/synthesis/agent/record_agent_dataset_batch.py \
  <EXAMPLE_AGENT_SCRIPT> \
  --episodes 10 \
  --repo-id <EXAMPLE_REPO_ID> \
  --output-dir <EXAMPLE_DATASET_OUTPUT_DIR> \
  --camera-pos <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> \
  --camera-lookat <EXAMPLE_X> <EXAMPLE_Y> <EXAMPLE_Z> \
  --camera-fov 40 \
  --camera-res 256 256
```

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--episodes` | batch 独立录制的 episode 数 | `1` |
| `--repo-id` | LeRobot repo id | `record_data/agent__<script-name>` |
| `--repo-namespace` | 没传 `--repo-id` 时使用的 namespace | `record_data` |
| `--output-dir` | 本地数据集输出根目录 | `output/agent_datasets` |
| `--record-hz` | 采样频率和 LeRobot FPS，必须为正整数 | `10` Hz |
| `--camera-res` | 数据集图像的 `WIDTH HEIGHT` | `256 256` |
| `--cameras` | 逗号分隔的相机：`front,wrist,top,none` | `front,wrist` |
| `--camera-pos` | front camera 世界坐标；录制 front 时必填 | 无 |
| `--camera-lookat` | front camera look-at 点；录制 front 时必填 | 无 |
| `--camera-fov` | front camera 视场角 | `40` 度 |
| `--resume` | 追加到已有数据集；batch 后续 episode 会自动追加 | 关闭 |
| `--seed` | 传给每次 Agent script 的 Genesis seed | `None` |
| `--vis` | 录制时显示 Genesis viewer | 关闭 |
| `--load-yaml-sensors` | 加载 scene YAML 自带 sensor | 关闭 |
| `--add-ground` | 加载场景时添加默认 Genesis ground plane | 关闭 |

录制与 eval 必须使用相同的 front camera position、look-at、FOV、分辨率和控制
频率。`--vis` 显示的是 Genesis viewer，不等于 front/wrist 数据集画面。

### 自动发现并批量录制生成场景

`record_generated_scenes_dataset.py` 用于按 Agent run 前缀自动发现多个生成场景，
并为每个场景调用 `record_agent_dataset_batch.py`。它会在每个
`<room>/<scene>/agent/` 目录下寻找以指定前缀开头且包含 `latest.py` 的目录；
如果同一场景有多个匹配项，选择目录名字典序最新的一项。

仓库内的 Shell 入口默认处理 `living_room`、`meeting_room` 和 `office`，每类
30 个场景、每场景 10 个 episode，并同时录制 3 个场景。该 Shell 入口默认传入
`--add-ground`，为每个场景添加 Genesis ground plane：

```bash
# 先确认是否发现了预期的 90 个场景及对应 Agent 脚本
bash examples/synthesis/agent/record_generated_scenes_dataset.sh --dry-run

# 开始录制
bash examples/synthesis/agent/record_generated_scenes_dataset.sh
```

可通过环境变量覆盖常用配置：

```bash
SCENES_ROOT="output/111生成的场景/Codex-restriction" \
AGENT_RUN_PREFIX="full-deepseek-v4-pro-qwen3.7-plus-sr10-pr20-s0-t20260720" \
EPISODES=10 \
JOBS=3 \
OUTPUT_DIR="output/agent_datasets/record_data" \
bash examples/synthesis/agent/record_generated_scenes_dataset.sh
```

默认数据集布局为：

```text
output/agent_datasets/record_data/
└── <AGENT_RUN_PREFIX>/
    ├── 001_living_room/
    ├── 001_meeting_room/
    └── 001_office/
```

场景 YAML 未配置 `camera` 时，front camera 回退为
`pos=(3.5, 0.0, 2.5)`、`lookat=(0.0, 0.0, 0.5)`、`fov=40`；默认仍录制
`front,wrist`，分辨率为 `256 256`。`JOBS` 控制同时运行的场景数，每个场景
内部的 episode 仍然顺序执行。建议先从 `JOBS=3` 开始，避免多个 Genesis
进程过度争抢 CPU 和内存。

录制期间会持续更新
`<OUTPUT_DIR>/<AGENT_RUN_PREFIX>/recording_results.json`，其中简要记录每个
scene 的 `pending`、`running`、`success` 或 `failed` 状态、脚本路径、数据集路径
和子进程退出码。

默认要求每个 room 找到 30 个匹配场景，否则在开始录制前退出。需要允许不完整
集合时，可追加 `--allow-incomplete`。Python 入口还可以直接配置 room 和场景数量：

```bash
uv run python examples/synthesis/agent/record_generated_scenes_dataset.py \
  <EXAMPLE_SCENES_ROOT> \
  <EXAMPLE_AGENT_RUN_PREFIX> \
  --rooms living_room meeting_room office \
  --scenes-per-room 30 \
  --episodes 10 \
  --jobs 3 \
  --output-dir output/agent_datasets/record_data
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
| `--task-script` | Agent `latest.py` 或 repaired script | 必填 |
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

## 离线检查 checkpoint 的夹爪输出

该脚本不启动 Genesis，而是把数据集中的真实 frame 直接送入 checkpoint：

```bash
uv run --with 'lerobot[smolvla]>=0.6.1' python examples/synthesis/agent/debug/debug_smolvla_gripper.py \
  --policy-path <EXAMPLE_POLICY_PATH> \
  --dataset-root <EXAMPLE_DATASET_ROOT> \
  --episode-index 0 \
  --frame-index 0 \
  --chunk-size 20 \
  --n-action-steps 10 \
  --actions-per-sample 10 \
  --samples 3 \
  --device cpu
```

它会同时打印真实 action chunk 和多次模型预测。若模型对真实第 0 帧输出 `+1`，
但在线 eval 输出 `-1`，应检查在线相机、proprio 和 reset 后状态，而不是夹爪符号。
