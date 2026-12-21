# Agentic Control Plane & Primitive Plan Examples

Inspect capabilities, validate scene and workflow configurations over stdin, and inspect structured `WorkflowError` payloads without starting physics:

```sh
uv run python -m examples.agent.cli_control_plane
```

Execute a typed `PrimitiveSpec` manipulation plan (`open_gripper` → `grasp_object` → `close_gripper` → `move_relative_pose` → `open_gripper`) via `execute_primitive`:

```sh
uv run python -m examples.agent.primitive_plan_demo
uv run python -m examples.agent.primitive_plan_demo -v
```
