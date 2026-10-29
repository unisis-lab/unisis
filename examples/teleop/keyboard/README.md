# Newton 线缆键盘控制

`franka_cable_keyboard_teleop.py` 直接使用 Newton 的线缆与耦合求解器 API。
安装 `newton` extra 后，从仓库根目录运行：

```bash
uv run --extra newton python -m examples.teleop.keyboard.franka_cable_keyboard_teleop --device cpu
```

需要交互窗口和 Newton 示例资源。普通场景的键盘与 AI 控制见
[agentic/](../agentic/README.md)，相机输入见 [遥操作索引](../README.md)。
