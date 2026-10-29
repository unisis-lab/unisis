# Examples：按任务选择入口

这里包含入门示例、完整工作流、硬件实验和诊断工具。先按下表选择任务，
再查看对应目录说明。命令均从仓库根目录运行。
本轮整理的运行结果、修复记录和未覆盖条件见 [覆盖验证](VALIDATION.md)。

## 从这里开始

| 想做什么 | 推荐入口 | 运行条件 |
| --- | --- | --- |
| 看最小刚体仿真 | `uv run python -m examples.basic.stack_cubes_gnp -b g -c -v` | 默认仿真环境；打开窗口 |
| 录制 LeRobot 数据 | `uv run python -m examples.basic.record_lerobot_g --cpu --frames 60` | 默认仿真环境 |
| 操作 Franka 机械臂 | `uv run python -m examples.teleop.agentic.keyboard_teleop` | Genesis 和交互窗口 |
| 看机器人模型和策略 | `examples/robot/`，见下方机器人索引 | 模型资源；行走还需要对应 checkpoint |
| 做抓取、放置、堆叠 | [synthesis/](synthesis/README.md) | Genesis、场景资源 |
| 用相机遥操作 | [teleop/](teleop/README.md) | 按入口准备 webcam、RealSense 或外部追踪器 |
| 用键盘或 LLM 控制 | [teleop/agentic/](teleop/agentic/README.md) | 键盘模式无需 LLM；AI 模式另配模型 |
| 运行原生 LIBERO 评估、采集、微调 | [workflows 配置与运行说明](../docs/workflows/README.md) | 独立运行环境和策略模型 |
| 排查后端、抓取和 Agent 问题 | [diagnostics/](diagnostics/README.md) | 根据工具准备场景、模型或数据 |
| 调用学习策略 | [policies/](policies/README.md) | 可先跑无模型的 mock smoke |
| 检查物理行为和性能 | [benchmarks/](benchmarks/README.md) | 对应后端；部分用例需要 GPU |
| 录制视频、抽帧、制作插图 | [paper_tools/](paper_tools/README.md) | 已有场景、任务脚本或视频 |

默认 `uv sync` 安装 Genesis 和 LeRobot 录制/可视化依赖。
Newton 另用 `uv sync --extra newton`；模型依赖按各入口说明安装。
原生 LIBERO 工作流使用 `profiles/` 中的隔离环境，详见上表链接。
有参数解析的脚本可先运行 `--help`；原生交互展示可能会直接打开窗口。

## 目录规则

沿用按任务分类的布局，子目录再按输入设备、机器人或任务集细分。

| 目录 | 职责 |
| --- | --- |
| `basic/` | 小型物理场景与录制入门 |
| `robot/` | 机器人模型、行走策略、机器人专属 IK；共享策略实现放 `runners/` |
| `ik/` | Franka IK、交互控制与抓取入门 |
| `sensors/tactile/` | 触觉传感器、抓取与可视化 |
| `teleop/` | webcam、RealSense、AnyTeleop、`keyboard/` 和 `agentic/`；按控制方式选择 |
| `synthesis/` | 操作原语 → 任务 → 数据录制 → 训练与评估，见子目录索引 |
| [lab/](lab/README.md) | 共享实验室场景和本地资源，主要是 YAML，不是 Python 入口 |
| `workflows/` | 原生 LIBERO 评估、策略采集、微调的 JSON 配置，由 `unisis` CLI 读取 |
| [policies/](policies/README.md) | 学习策略服务与异步客户端；训练和评估仍按场景归入 synthesis / workflows |
| [diagnostics/](diagnostics/README.md) | 按 backends / grasp / manipulation / agent 分类的诊断工具 |
| `benchmarks/` | 物理验收、接触行为和性能测量；长时间操作验证放 `manipulation/` |
| `paper_tools/` | 场景/任务录像、视频处理与论文插图工具 |

维护时遵循以下约定：

- 新入口放进对应任务目录，根目录只保留索引和包标记。目录采用小写 snake_case。
- 按任务归类，后端作为入口的运行条件；例如 Newton 线缆遥操作放 `teleop/keyboard/`。
- 名称说明机器人或对象及动作；已有 `_g` / `_n` 表示 Genesis / Newton。
  `_gn` / `_gnp` 是历史多后端命名，实际支持范围以 `--help` 为准，不能仅凭后缀判断。
- 共享实现与入口放在同一任务目录，用 `runners/`、`*_common.py` 或明确的辅助模块名区分。
  `__init__.py`、配置、资源和支持模块不当作可运行示例。
- 新示例需说明用途、可复制的启动命令、依赖和外部资源；输出写入 `output/` 或显式指定目录。
  工作流的运行产物沿用 `outputs/`。
- LIBERO 的 `libero_10`、`libero_90` 等是任务集；`*.yaml.py` 与同名场景对应，不能按“重复版本”删除。
- 诊断脚本保留在`diagnostics/` / `benchmarks/` 目录；缺少实现、已退役且无法运行的入口删除，历史由 Git 保存。

## 机器人与策略

以下为模块名，用 `uv run python -m MODULE` 运行。

| 模块 | 用途 / 前提 |
| --- | --- |
| `examples.robot.h1_walk_g` | H1 策略展示，支持 `-b g` / `-b n` |
| `examples.robot.check_h1_policy` | 用合成观测检查 H1 checkpoint，无需仿真 |
| `examples.robot.h1_native_n` | 原生 Newton 对照，需要 `newton` extra |
| `examples.robot.g1_29dof_walk_n` | G1 TorchScript 策略 |
| `examples.robot.g1_gr00t_walk_gnp` | GR00T WholeBodyControl ONNX 策略，需要 `onnxruntime` |
| `examples.robot.go2_walk_gnp` | Go2，需要 `go2` extra、`cfgs.pkl`、`model_400.pt`；用 `--log-dir` / `--checkpoint` 指定 |
| `examples.robot.go2_backflip_g` | Go2 后空翻；必须提供 `--policy-path`，checkpoint 未随仓库分发 |
| `examples.robot.atlas_ik_g` / `icub_ik_g` / `r1_ik_g` / `r2_ik_g` / `ur5_ik_g` | 对应机器人 IK 跟踪 |
| `examples.robot.g1_dual_arm_ik_g` | G1 上半身和双臂 IK |

模型资源从仓库 `assets/` 读取；模型可加载不代表策略已在所有后端验证。

## 其他常用入口

- `examples.basic.so101_soft_contact_g`：SO101 与 MPM 弹性块接触，支持 `--cpu --headless --frames` 和 `--output`。
- `examples.policies.smolvla_policy_server`：SmolVLA gRPC 服务，安装模型依赖后运行：

  ```bash
  uv run --with 'lerobot[smolvla]>=0.6.1' python -m examples.policies.smolvla_policy_server --help
  ```

- `examples.policies.so101_purple_die_lerobot_async --smoke`：使用 mock server 检查异步客户端；真实策略运行需另外配置服务和 checkpoint。

`policies/` 的 AsyncInference 服务与 `unisis.workflows` 的策略 RPC 是不同协议，不能互换。
旧的 `backend='libero'` demo、其 stdin/stdout worker 和 `run_libero_demo` 已移除；
原生 LIBERO 任务请使用 `workflows/`，Genesis 合成场景请使用 `synthesis/libero/`。

旧的 `examples/control.py` 使用与 Genesis 1.4.3 不兼容的交互场景 API，已移除。
Franka 键盘控制使用上表的 `examples.teleop.agentic.keyboard_teleop`。

## 路径迁移

旧入口已迁移，启动命令和 Python import 请使用新路径：

| 原位置 | 现位置 |
| --- | --- |
| `AgenticRobotic/` | `teleop/agentic/` |
| `learning/`、`inference/` | `policies/` |
| `newton/franka_cable_keyboard_teleop.py` | `teleop/keyboard/franka_cable_keyboard_teleop.py` |
| `synthesis/API/` | `synthesis/primitives/`；其中四个抓取调试器归入 `diagnostics/grasp/` |
| `synthesis/debug/` | `diagnostics/manipulation/` |
| `synthesis/diff_sim_test/` | `diagnostics/backends/` |
| `synthesis/agent/debug/` | `diagnostics/agent/` |
| `synthesis/demo/*_test.py`、`benchmark_franka_libero_object_basket_demo.py` | [benchmarks/manipulation/](benchmarks/manipulation/README.md) |
| `teleop/{realsense,anyteleop}/LIBERO/` | 对应目录下的 `libero/`，模块 import 同样改为小写 |

Franka 场景统一使用 `file_preset: franka`，不再复制缺少网格的 XML。
其他模型先初始化 `assets/` 子模块；路径存在检查不等同于整项任务执行成功。
