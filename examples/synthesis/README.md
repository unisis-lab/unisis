# Synthesis：从操作原语到数据集

本目录演示 Genesis 合成场景中的机器人操作。原生 LIBERO benchmark 的
评估、采集和微调入口见 [workflows](../../docs/workflows/README.md)。
以下命令从仓库根目录运行，使用默认 `uv sync` 仿真环境。

## 按阶段找入口

| 阶段 | 目录 / 入口 | 说明 |
| --- | --- | --- |
| 看最小操作原语 | `API/` | grasp、contact 等原语示例；抓取调试器在 `API/grasp/` |
| 看完整任务 | [demo/](demo/README.md) | 杯子堆叠、篮子、抽屉、微波炉、PCB 等；含交互和批量启动器 |
| 加载或生成场景 | `scene_yaml/load_scene_yaml.py`、`scene_yaml/libero/` | YAML 场景、LIBERO 场景生成和布局对照 |
| 跑 LIBERO 合成任务 | `libero/` | 按 suite 分目录；任务脚本名为 `<场景名>.yaml.py` |
| 录制和回放方块任务 | `recorder/record_cube_dataset.py`、`recorder/replay_cube_dataset.py` | LeRobot 数据集录制与回放；其余 runtime 模块提供支持 |
| 录制和回放 LIBERO 任务 | `libero/record_libero_dataset.py`、`libero/replay_libero_dataset.py` | 指定任务的录制与回放 |
| 生成、执行和修复 Agent 脚本 | [agent/](agent/README.md) | Agent 运行、检查、修复、批量录制和回放 |
| 训练策略 | `train/train_smolvla_lerobot.py` | 需要训练和 SmolVLA 依赖、数据集及 checkpoint |
| 评估策略 | `eval/eval_smolvla_libero.py`、`eval/eval_smolvla_agent.py` | 需要模型和任务数据；batch / summarize 用于批量与汇总 |
| 检查几何和物理差异 | `debug/`、[diff_sim_test/](diff_sim_test/README.md) | 放置预览、抓取姿态、后端对照，属于诊断入口 |

## 常用命令

```bash
# 堆叠杯子；其他完整任务参见 demo/README.md
uv run python -m examples.synthesis.demo.franka_stack_cups

# 查看录制 / 回放的参数和数据集路径要求
uv run python -m examples.synthesis.recorder.record_cube_dataset --help
uv run python -m examples.synthesis.recorder.replay_cube_dataset --help

# 查看 LIBERO 合成场景策略评估参数
uv run python -m examples.synthesis.eval.eval_smolvla_libero --help
```

`libero/` 中的 `*.yaml.py` 任务脚本应按文件路径运行，不能把文件名直接当作
`python -m` 的模块名。任务集编号不是版本号，场景 XML/YAML 也不是冗余入口。

## 调试与外部资源

- `API/grasp/local_aabb_grasp_engine_debug.py`、`obb_grasp_engine_debug.py`、
  `world_center_up_grasp_engine_debug.py` 分别检查局部 AABB、OBB 和世界坐标抓取轴。
- `API/grasp/rim_grasp_engine_debug.py` 使用生成的杯子资源，运行前需设置脚本中的 `CUP_MESH_PATH`。
- `agent/debug/debug_smolvla_gripper.py` 检查 checkpoint 对录制帧的夹爪输出。
- `demo/*_test.py` 是长时间场景验证/录像脚本，使用说明见 demo 索引。
  自动化回归测试位于仓库 `tests/`。

生成场景、模型和数据集不一定随仓库提供；先阅读入口的参数和资源说明。
