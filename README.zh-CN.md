<h1 align="center">Unisis</h1>

<p align="center"><b>AI Agent for Embodied Intelligence that Enables Simulation, Rendering, Synthesis, Learning, Validation, and Deployment</b></p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b> &nbsp;|&nbsp; <a href="https://arxiv.org/abs/2612.34431">论文 (arXiv)</a> · <a href="#系统架构">系统架构</a> · <a href="#安装与环境配置">环境安装</a> · <a href="#快速开始">快速开始</a> · <a href="#核心能力">核心能力</a> · <a href="#命令行与技能规范">命令行与技能</a> · <a href="#文档导航">文档</a></p>

---

**Unisis** 是面向编程智能体和机器人开发者的具身智能平台。通过 Python API、JSON 命令行和 [5 份仓库技能说明](skills/README.md)，可以构建场景、运行机器人仿真、验证任务并评测策略。

平台支持 MuJoCo（默认安装）、Newton（可选扩展 `--extra newton`）和 Genesis（默认安装）。三套引擎共用一套接口，传感器支持范围、控制器和接触动力学各有差异。原生 LIBERO 任务与策略推理进程使用独立环境。

---

## 系统架构

[![Unisis 系统架构图](docs/media/unisis-architecture-full.svg)](docs/media/unisis-architecture-full.svg)

- **(a) 场景构建**从本地目录选择机器人和物体，检查 YAML 和资源路径，再在指定引擎上测试稳定性。检查失败时可根据诊断结果修复场景，导出前会核验检查记录。
- **(b) 仿真与渲染**通过 `Unisis` 接口创建场景、推进物理仿真并读取传感器。可选的 UnisisRender 应用在 Unity 中展示同一份仿真状态。
- **(c) 学习工作流**在原生 LIBERO 中采集数据和评测策略。任务进程通过 gRPC 与推理进程交换观测和动作。SmolVLA 训练进程读取数据集，导出供评测使用的微调权重。

---

## 安装与环境配置

**基础要求**：Python 3.12 或 3.13、[`uv`](https://docs.astral.sh/uv/getting-started/installation/)、`git` 与 `git lfs`。以下两种安装方式任选其一：

### 方式一：使用编程智能体安装

把下面这段提示词直接发给编程智能体，它会按 [`unisis-setup`](skills/unisis-setup/SKILL.md) 完成安装与自检：

```text
克隆 https://github.com/unisis-lab/unisis.git（若当前已在仓库目录则跳过），
先阅读 AGENTS.md、skills/unisis-setup/SKILL.md 与 docs/getting-started.md：
1. 使用 uv 同步默认根环境 .venv；
2. 初始化 assets 子模块并拉取 Git LFS 资源文件；
3. 运行 `uv run unisis doctor` 检查环境状态。
如需安装可选扩展（`newton`）或 `profiles/<name>` 独立环境，请先向我确认。
```

### 方式二：手动命令行安装

```bash
# 1. 克隆仓库并安装默认仿真环境
git clone https://github.com/unisis-lab/unisis.git
cd unisis
uv sync --locked

# 2. 拉取机器人与场景模型资源（含 Git LFS 大文件）
git lfs install
git submodule sync -- assets
git submodule update --init --recursive assets
git -C assets lfs pull

# 3. 检查物理引擎、资源文件与环境状态
uv run unisis doctor
```

### 运行环境说明

| 环境 | 同步命令 | 适用范围 |
| --- | --- | --- |
| 根环境 `.venv` | `uv sync --locked` | MuJoCo 与 Genesis 仿真、LeRobot 数据录制，以及任务规划、安全验证与遥操 |
| 根环境 `.venv` + Newton | `uv sync --locked --inexact --extra newton` | 在根环境基础上补充 Newton、Warp 与 USD 支持 |
| 轻量命令行环境 (`.venv-workflows`) | `UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups --extra rpc` | 仅装轻量依赖，用于配置检查、gRPC 通信与拉起独立 Profile 子进程 |
| 独立模型环境 (`profiles/<name>`) | `uv sync --locked --project profiles/<name>` | `libero`, `lerobot-training`, `smolvla`, `xvla`, `pi05`, `lerobot-async` |

> [!NOTE]
> 已安装可选扩展时，更新根环境请使用 `uv sync --locked --inexact`，避免把额外依赖删掉。运行 `profiles/` 独立环境时，不要在 Shell 中全局导出 `UV_PROJECT_ENVIRONMENT`。另外，`profiles/microduck` 固定使用 Genesis 1.2.2，仅在 macOS Apple Silicon（Python 3.12）上提供独立示例，不参与通用工作流调度。

---

## 快速开始

### 1. 多引擎仿真与操作控制

```bash
# 交互式 IK 示例，关闭窗口即可退出。MuJoCo 用 -b m，安装 Newton 后可用 -b n。
uv run python -m examples.robot.franka.ik -b g --cpu -v --steps 0

# Franka / SO-101 抓取放置任务
uv run python -m examples.robot.franka.pick_place_cube -b g -v --keep-open
uv run python -m examples.robot.so101.pick_place_cube -b g -v --keep-open
```

### 2. 场景校验与任务规划

```bash
# 检查场景 YAML 语法与引用的资源路径
uv run unisis scene validate examples/lab/franka_0_cube.yaml

# 运行静态检查并在 MuJoCo 中试跑 60 步确认场景平稳
uv run unisis scene check examples/validation/lift_safety_bundle.yaml --backend mujoco --steps 60 --output outputs/scene-check

# 加载 YAML 场景并试跑 20 步
uv run python -m examples.synthesis.scene_yaml.load_scene_yaml --scene-yaml examples/lab/franka_0_cube.yaml --steps 20

# Genesis 脚本循环执行抓取放置，已启用 Unity 同步。按 Ctrl+C 退出。
uv run python -m examples.synthesis.demo.franka_alphabet_soup_basket_demo
```

### 3. LeRobot 数据集录制与 Rerun 可视化

```bash
# 以 20 Hz 录制 60 帧前置相机 RGB、关节状态和目标值。请选择新的输出路径。
uv run python -m examples.datasets.lerobot_franka record -b g --frames 60 --output outputs/readme-franka

# 在仿真中回放已录制的目标轨迹
uv run python -m examples.datasets.lerobot_franka replay -b g --output outputs/readme-franka

# 在 Rerun 中查看录制数据
uv run unisis viz --dataset outputs/readme-franka/local/franka_motion --episode 0
```

### 4. 数据采集、策略微调与基准评测

以下示例使用 SmolVLA。采集配置只保留成功回合，至少成功一次后再继续训练。示例只训练两步，用于检查流程。每次运行请使用新目录，若调整采集目录，请同步修改[训练配置](examples/workflows/train-native-finetune.json)里的数据集路径。

```bash
# 安装所需的独立运行环境
uv sync --locked --project profiles/libero
uv sync --locked --project profiles/smolvla
uv sync --locked --project profiles/lerobot-training

# 查看已安装组件并在开跑前检查评测配置
uv run unisis capabilities
uv run unisis validate --kind eval --config examples/workflows/eval-libero-smolvla.json --preflight --runtime libero

# 在原生 LIBERO 中采集回合，再微调 SmolVLA。
uv run unisis collect --runtime libero --config examples/workflows/collect-native-policy.json --run-dir outputs/native-collection
uv run unisis train --runtime lerobot-training --config examples/workflows/train-native-finetune.json --run-dir outputs/native-finetune

# 用训练导出的策略配置替换评测配置里的基础权重。
uv run unisis eval --runtime libero --config examples/workflows/eval-libero-smolvla.json \
  --set "policy=$(cat outputs/native-finetune/policy-spec.json)" \
  --set policy.runtime=smolvla --run-dir outputs/libero-eval

# 在另一个终端查看训练状态或请求取消训练。
uv run unisis run status outputs/native-finetune
uv run unisis run events outputs/native-finetune --tail 20
# uv run unisis run stop outputs/native-finetune
```

---

## 核心能力

### 1. Simulation：多引擎统一物理仿真

支持切换引擎的示例使用 `-b m` 选择 MuJoCo、`-b n` 选择 Newton、`-b g` 选择 Genesis。切换前请核对下表中的功能支持范围。

| 能力项 | MuJoCo (`-b m`) | Newton (`-b n`) | Genesis (`-b g`) | 说明 |
| --- | :---: | :---: | :---: | --- |
| **Franka / SO-101 抓取搬运** | 支持 | 支持 | 支持 | 覆盖抓取、抬升到搬运释放的全流程校验 |
| **笛卡尔 IK 与关节空间控制** | 支持 | 支持 | 支持 | 统一位置、速度与力矩控制接口 |
| **Newton `SolverSteel` 关节求解器** | — | 支持 | — | 通过 `--newton-solver steel` 启用 |
| **场景检查与任务验证** | 支持 | 支持 | 支持 | 验证任务重置时的动态物体随机位姿同步仅支持 MuJoCo 和 Genesis |
| **三层动作规划** | 暂不支持 | 暂不支持 | 支持 | `TaskAgentRunner` 分层任务规划与执行 |
| **固定多视角 RGB 相机** | 支持 | 支持 | 支持 | 多机位同步 RGB 采集 |
| **腕部跟随相机与触觉感知** | 暂不支持 | 暂不支持 | 支持 | 腕部 RGB 与接触深度图 |
| **LeRobot 数据集录制** | 支持 | 支持 | 支持 | 同步采集多视角 RGB、关节状态与动作 |

以下无窗口示例把自由落体方块的位置按 LeRobot 格式写入 `outputs/local/demo`。场景没有控制器，动作值用零占位。要录制实际关节目标和 RGB 画面，请使用上面的 Franka 录制示例。

```python
from unisis import Unisis

sim = Unisis(backend="mujoco", service=None)
sim.initialize()
sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
cube = sim.add_entity({"type": "box", "size": [0.1, 0.1, 0.1], "position": [0.4, 0.0, 0.3]})
sim.create_scene(show_viewer=False, auto_build=False)
try:
    sim.register_recorder(
        repo_id="local/demo", output_dir="outputs", task="Drop a cube", fps=30,
        observation_state_provider=lambda: cube.get_pos(),
    )
    sim.build_scene()
    sim.start_recording_episode()
    for _ in range(200):
        sim.set_recorder_action([0.0])
        sim.step()
    print(sim.stop_recording_episode())
    print(sim.finalize_recorder())
finally:
    sim.close_scene()
```

### 2. Rendering：独立高保真渲染

可选的 Unity 应用 [UnisisRender](https://github.com/unisis-lab/unisis-render) 通过 TCP（默认端口 `9888`）接收位姿更新，通过 HTTP（`9889`）获取网格和纹理。光照、视角交互和渲染画面采集由该应用独立处理。

[![UnisisRender 渲染效果](docs/media/franka-unisis-render.jpg)](docs/media/franka-unisis-render.jpg)

### 3. Synthesis：场景生成与分层动作规划

场景生成和动作规划有各自的入口。`ValidationScenarioAgent` 先根据任务描述生成并校验 `unisis.validation/v1` 场景 YAML。`TaskAgentRunner` 再把高层指令拆解为任务目标、子任务与基础动作，边执行边纠错。所有基础动作统一登记在 `PrimitiveSpec` 中，提示词定义、命令行查询（`uv run unisis primitives`）和执行前参数检查共用同一份定义。

| 阶段 / 层级 | 所属模块 | 职责说明 |
| --- | --- | --- |
| **场景生成** | `unisis.validation.agent` | 两轮生成任务方案与场景 YAML，自动检查格式、资源路径与任务去重 |
| **`TaskLayer`** | `unisis.synthesis.agent` | 把高层指令拆成有序子目标，持续跟踪阶段进度 |
| **`SubtaskLayer`** | `unisis.synthesis.agent` | 为当前子目标编排基础动作序列，失败时在重试上限内重新规划 |
| **`PrimitiveLayer`** | `unisis.synthesis.agent` | 执行抓取放置、相对移动与开关夹爪等 8 类基础动作，支持执行前预览与通过视觉模型修正动作参数 |

### 4. Learning：数据录制、策略微调与跨引擎评测

Franka 录制示例生成可在 Rerun 中查看的 LeRobot 数据集。原生 LIBERO 采集还会写入 `meta/workflows.json`，供微调流程核对数据来源。[独立的策略迁移示例](examples/policies/README.md)使用各引擎对应的控制器，在 Newton 和 Genesis 上运行 π₀.₅。

| 工作流 Profile | 通信协议与技术栈 | 职责范围 |
| --- | --- | --- |
| **`profiles/libero`** | `unisis.policy.v1` gRPC · MuJoCo | 原生 LIBERO 轨迹采集（`unisis collect`）与闭环评测（`unisis eval`） |
| **`profiles/lerobot-training`** | LeRobot Trainer | 微调 SmolVLA（`unisis train`），核对数据集来源并导出 `policy-spec.json` |
| **`profiles/smolvla` · `xvla` · `pi05`** | `unisis.policy.v1` gRPC · PyTorch | `SmolVLA`、`X-VLA` 与 `π0.5` 独立推理服务 |

[![使用 Rerun 检视 LeRobot 录制数据集](docs/media/franka-dataset-preview.png)](docs/media/franka-dataset-preview.png)

### 5. Validation：任务成功判据与安全规则校验

`ValidationEngine` 在仿真中或根据录制的信号判断任务是否满足规则。独立的 LIBERO 评测命令 `unisis eval` 会写入 `run.json`、`events.jsonl` 和 `evaluation.json`。超时回合计入已完成回合，但不计入任务成功。

下方摘自 [lift_safety_bundle.yaml](examples/validation/lift_safety_bundle.yaml) 的任务部分。场景检查请使用完整文件。

```yaml
task:
  name: lift_container_safely
  description: "Lift cup_target vertically off the table to at least 0.24 m without exceeding a 25 deg tilt limit."
  tracked_entity_id: cup_target
  ontology_tags: [tilt, drop]
  signals:
    lift_h: object.height
    tilt_deg: object.tilt_deg
  stages:
    - name: stable_lift
      when: "lift_h: >= 0.24 for 10 steps"
  success:
    stage.reached: stable_lift
  safety:
    fail_if:
      - "tilt_deg: > 25.0 for 5 steps"
    warn_if:
      - "tilt_deg: > 10.0 for 3 steps"
  termination:
    max_steps: 200
    stop_on_unsafe: true
    success_hold_steps: 10
```

### 6. Deployment：策略推理、遥操与真机控制

`unisis.policies` 提供远端推理接口，`unisis.teleop` 定义离散决策和设备接口。SO-101 示例需要显式配置本地串口或远端地址才能下发硬件指令。本地 Feetech 驱动在启用扭矩前检查标定并读取关节位置。模拟电机总线测试覆盖了本地驱动逻辑，尚未验证真机闭环控制。

| 方式 | 所属模块 | 适用范围 |
| --- | --- | --- |
| **远端策略推理** | `unisis.policies` | 提供 `unisis.json_policy` JSON-over-gRPC 策略服务（如 SmolVLA）和独立的 `profiles/lerobot-async` 异步客户端，两者协议不兼容 |
| **大模型决策接口** | `unisis.teleop.contracts` | 通过 `DecisionBackend` 统一接入本地 `laya-mlx`、OpenAI 兼容对话接口与 HTTP 决策服务 |
| **SO-101 真机与镜像** | `unisis.teleop.devices` | 支持本地 USB 从臂控制、远端 Sim2Real 桥接，以及将真机关节状态实时同步到仿真画面（只读不控臂） |
| **遥操与动作映射** | `unisis.teleop.retarget` | 支持 RealSense 与 MediaPipe 视觉追踪、AnyTeleop 灵巧手动作映射及多引擎键盘控制 |

---

## 命令行与技能规范

查询和工作流命令返回结构化结果，配置错误包含错误码和发生阶段。工作流命令支持从标准输入读取配置（`--config -`），也支持通过 `--set key=value` 覆盖嵌套字段，无需修改仓库中的配置文件。

| 接口 / 规范 | 职责说明 |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | 模块边界、环境隔离规则与常用校验命令 |
| [`skills/`](skills/README.md) | 按工作环节拆分的 `SKILL.md` 说明（供编程智能体按需读取）：[`unisis-setup`](skills/unisis-setup/SKILL.md) · [`unisis-scene`](skills/unisis-scene/SKILL.md) · [`unisis-simulation`](skills/unisis-simulation/SKILL.md) · [`unisis-synthesis`](skills/unisis-synthesis/SKILL.md) · [`unisis-workflows`](skills/unisis-workflows/SKILL.md) |
| `unisis capabilities` | 查看支持的物理引擎及安装状态、基础动作与 Profile 清单 |
| `unisis doctor` | 检查物理引擎与 Git LFS 资源文件，并核对 Profile 环境和 LLM 配置状态 |
| `unisis primitives` | 导出 `PrimitiveSpec` 参数定义与引擎约束 |
| `unisis scene validate` | 检查 `unisis.validation/v1` YAML 语法与资源路径 |
| `unisis scene catalog` | 检索内置机器人预设与本地场景物体模型库 |
| `unisis scene check` | 检查 YAML 配置、在选定的物理引擎中测试场景是否平稳，并保存多视角相机截图 |
| `unisis scene build\|respond\|repair\|finalize\|status` | 以 `api` 或 `agent` 模式分步生成、检查和修复场景，导出前核验检查记录 |
| `unisis validate --preflight` | 开跑前检查工作流配置与 Profile 环境，并核对数据集来源信息和输出目录 |
| `unisis collect\|train\|eval` | 在隔离 Profile 环境中运行数据采集、策略微调或基准评测 |
| `unisis viz` | 在 Rerun 中打开或导出本地 LeRobot 数据集的指定回合 |
| `unisis run status\|events\|stop` | 查询运行状态、读取 `events.jsonl` 事件日志或请求停止任务 |

---

## 文档导航

| 主题 | 文档链接 |
| --- | --- |
| **环境安装与数据录制** | [docs/getting-started.md](docs/getting-started.md) |
| **示例代码索引** | [examples/README.md](examples/README.md) · [examples/advanced.md](examples/advanced.md) |
| **UnisisRender 与相机配置** | [docs/rendering.md](docs/rendering.md) |
| **工作流 Profile 与策略迁移** | [docs/workflows/README.md](docs/workflows/README.md) · [examples/policies/README.md](examples/policies/README.md) |
| **任务验证 YAML 规范** | [unisis/validation/README.md](unisis/validation/README.md) |
| **遥操设备与 SO-101 真机指南** | [unisis/teleop/README.md](unisis/teleop/README.md) · [examples/teleop/README.md](examples/teleop/README.md) |
| **智能体规范与技能库** | [`AGENTS.md`](AGENTS.md) · [skills/README.md](skills/README.md) |
| **开发与测试指南** | [docs/development.md](docs/development.md) |

## 引用

**论文** · [arXiv:2612.34431](https://arxiv.org/abs/2612.34431)

```bibtex
@misc{lai2026unisis,
  title         = {{Unisis}: AI Agent for Embodied Intelligence that Enables Simulation, Rendering, Synthesis, Learning, Validation, and Deployment},
  author        = {Lai, Yongzheng and Wang, Tao and Liu, Kaiyuan and Zhang, Hengyu and Dong, Daoguo},
  year          = {2026},
  eprint        = {2612.34431},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.34431}
}
```

**软件**

```bibtex
@software{unisis,
  author    = {{unisis-lab}},
  title     = {Unisis: AI Agent for Embodied Intelligence that Enables Simulation, Rendering, Synthesis, Learning, Validation, and Deployment},
  publisher = {GitHub},
  url       = {https://github.com/unisis-lab/unisis}
}
```
