# 诊断工具

用于解释行为、观察中间状态或比较后端，不是入门任务或自动回归测试。
从仓库根目录以 `uv run python -m examples.diagnostics.<分类>.<模块>` 运行。

| 分类 | 入口 / 目的 | 运行条件 |
| --- | --- | --- |
| [backends/](backends/README.md) | raw MuJoCo / raw Newton / Unisis 管线的管件、螺钉场景对照 | 对应后端与 mesh 资源 |
| `grasp/` | `local_aabb_grasp_engine_debug`、`obb_grasp_engine_debug`、`world_center_up_grasp_engine_debug`：检查抓取候选和坐标轴 | Genesis、场景资源、交互窗口 |
| `grasp/` | `rim_grasp_engine_debug`：杯口抓取候选 | 先在脚本中设置 `CUP_MESH_PATH` 为已有生成资源 |
| `manipulation/` | `grasp_preview_pose_sequence_block`、`placement_preview_block`：预览抓取和放置序列 | Genesis |
| `manipulation/` | `tube_z_axis_debug`：检查管件方向与形状 | Genesis、管件资源 |
| `agent/` | `debug_hard_reset_scene`：检查场景重置 | Genesis、指定场景 |
| `agent/` | `debug_vision_capture`、`debug_vision_observer`：检查 Agent 视觉输入 | 场景、相机；观察器按参数配置模型 |
| `agent/` | `debug_prompts`：检查生成的提示词 | 无需真实机器人 |
| `agent/` | `debug_smolvla_gripper`：检查录制帧对应的夹爪策略输出 | LeRobot 数据集、SmolVLA checkpoint |

Agent 诊断的参数和操作流程见 [Agent 说明](../synthesis/agent/README.md)。
长期成功率、失败录像和性能测量放在 [benchmarks/manipulation](../benchmarks/manipulation/README.md)；
最小操作用法放在 [synthesis/primitives](../synthesis/primitives/README.md)。
