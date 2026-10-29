# 最小操作原语

按动作类型组织，以便先理解单个操作，再阅读 [完整任务](../demo/README.md)。
命令从仓库根目录运行，例如：

```bash
uv run python -m examples.synthesis.primitives.control.execute_joint_path_demo
```

| 子目录 | 内容 |
| --- | --- |
| `control/` | 关节路径执行、关节姿态控制 |
| `grasp/` | Franka / Rizon4 / Realbot29 最小抓取；`minimal_franka_env.py` 是共享环境辅助模块 |
| `contact/` | 螺钉、螺母、管件与架子的接触操作；Newton 变体需要对应后端 |
| `placement/` | 放到炉面、指定区域或目标点 |

这些例子需要相应机器人和场景资源。抓取引擎的候选可视化与调参工具已集中到
[diagnostics/grasp](../../diagnostics/README.md)，不再混在最小用法中。
