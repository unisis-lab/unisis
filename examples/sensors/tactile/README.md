# 触觉示例

从仓库根目录运行。先选择目标，再运行对应入口的 `--help` 查看参数。

| 目标 | 入口 | 实现与区别 |
| --- | --- | --- |
| 学习最小触觉传感器用法 | `tactile_demo.py` | Unisis 传感器接口；箱体底面接触地面 |
| 查看 Franka 双指触觉位移 | `franka_demo.py` | Unisis 场景与传感器；可显示位移图 |
| 查看自动抓取与 GelSight 风格散斑 | `franka_gelsight_auto_g.py` | 原生 Genesis FEM；输出场景与散斑对照视频 |
| 单独查看预计算关节轨迹 | `franka_grasp_kinematic_g.py` | 原生 Genesis；不创建触觉传感器或 FEM 垫 |
| 对照同一关节轨迹下的 FEM 散斑 | `franka_grasp_kinematic_gelsight_g.py` | 复用前两项原生 Genesis 实现中的运动和 FEM 辅助函数 |

```bash
uv run python -m examples.sensors.tactile.tactile_demo --cpu -v --no-client
uv run python -m examples.sensors.tactile.franka_demo --cpu -v --no-client
uv run python -m examples.sensors.tactile.franka_grasp_kinematic_g -v --seconds 10
```

两个 GelSight 风格示例的刚体与 FEM 接触耦合关闭，散斑来自 FEM 内部形变，
不能用于验证物体接触引起的真实触觉响应。它们是可视化实验入口。
视频写入仓库根目录的 `output/tactile/`，进度输出到终端。

原生 Genesis 示例默认使用 CPU，可通过 `--gpu` 切换；运行需要 Genesis、
模型资源及相应渲染环境。它们不提供 Unity 同步。
