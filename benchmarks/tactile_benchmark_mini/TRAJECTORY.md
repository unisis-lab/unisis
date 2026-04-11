# Trajectory recording (Unisis)

## Default

Recording is **off**. No per-step storage.

## Turn on

```python
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryEntityBinding

sim.enable_trajectory_recording(TrajectoryConfig(
    entities=[TrajectoryEntityBinding(entity_id="fragile_egg", key="object_pos")],
    tracked_entity_id="fragile_egg",  # must match task YAML tracked_entity_id / allowlist (object.height)
    tactile={"left": "<sensor_handle>", "right": "<sensor_handle>"},
    output_dir="output/trajectories",
    every_n_steps=1,
    include_raw_tactile=True,
    clear_on_reset=True,
    extra_fields_fn=lambda s: {"gripper_width": ...},
))
```

Handles come from `sim.add_entity_sensor(...)` or from `ValidationEngine.materialize_scene` aliases.

## Where files go

`sim.save_trajectory()` writes under `output_dir` (default `./output/trajectories`):

- `traj_<timestamp>.npz` — stub + pointer
- `traj_<timestamp>.meta.json` — **full step list** (positions, tactile arrays, extras)

## Turn off

```python
sim.disable_trajectory_recording()
```

`close_scene()` clears the in-memory buffer.

## Validation

```python
from unisis.validation import ValidationEngine

engine = ValidationEngine.from_yaml("bundles/franka_egg_bundle.yaml")
result = engine.evaluate_trajectory(sim.get_trajectory_steps())
```

## 手动摇操示例（推荐你现在用）

用 `runners/franka_egg_validation_teleop.py`：

1. 先开 viewer（保证能按键操控）
2. 操作完按 `ESC` 退出
3. 脚本会自动保存：
   - 轨迹：`output/trajectories/*.meta.json`（完整 step 列表）
   - 评估结果：`output/validation/egg_teleop_eval_<timestamp>.json`

