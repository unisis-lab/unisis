# Unisis validation engine

Declarative task evaluation (success, **safety**, stages, termination) plus optional **scene materialization** from YAML.

## Components

| Piece | Role |
|--------|------|
| `ValidationEngine` | Load `schema: unisis.validation/v1` YAML; `materialize_scene(sim)`; `evaluate_trajectory(steps)` |
| Scene `file:` paths | Non-absolute `file:` values are resolved relative to the **YAML file’s directory** when using `ValidationEngine.from_yaml` (via `bundle_path`). `file_preset:` still uses `project_root` asset resolution. |
| `evaluate_trajectory` | Scan a `list[dict]` trajectory with hold-steps and `termination` rules |
| `Unisis.enable_trajectory_recording` | Optional per-step snapshots (default **off**) |

## Trajectory recording (Unisis)

- **Default:** recording is **disabled** (`_trajectory_recorder is None`).
- **Enable:**

```python
from unisis import Unisis
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryEntityBinding

sim.enable_trajectory_recording(
    TrajectoryConfig(
        entities=[TrajectoryEntityBinding(entity_id="fragile_egg", key="object_pos")],
        tracked_entity_id="fragile_egg",
        tactile={"left": left_handle, "right": right_handle},
        output_dir="output/trajectories",
        filename_prefix="episode_001",
        every_n_steps=1,
        include_raw_tactile=True,
        clear_on_reset=True,
        extra_fields_fn=lambda s: {
            "gripper_width": float(s.get_entity("robot_franka").get_joint_positions([7, 8])[0])
        },
    )
)
```

- **Save:** `meta_path = sim.save_trajectory()` → writes `*.npz` stub + `*.meta.json` with full step list (JSON holds all fields including tactile arrays).
- **Disable:** `sim.disable_trajectory_recording()`.

## Task YAML

- `termination`: `max_steps`, `stop_on_unsafe`, `success_hold_steps`
- `signals`: alias → primitive name (see `unisis.validation.signals`)
- If any signal uses `object.height`: **`tracked_entity_id`** (scene entity `id`) is **required**; optional **`tracked_entity_allowlist`** lists all ids valid for `object_pos` (multi-target episodes). `ValidationEngine.from_yaml` checks allowlist entries exist in `scene.entities`.
- Conditions: structured `{signal, op, value, hold_steps}` or string `name: > 0.01 for 5 steps`
- `safety.fail_if` / `warn_if`: same condition language

Trajectory steps should copy the same string into **`tracked_entity_id`** (via `TrajectoryConfig.tracked_entity_id`) so `evaluate_trajectory` can reject mismatches; old data without that field still evaluates using YAML metadata only.

## Tactile signal units (Genesis `ElastomerDisplacement`)

Primitive names like `tactile.max_norm_any` are **not** Newtons or Pascals. Genesis exposes per-probe **`displacement`** `(N,3)` in the **link-local frame**, built from contact geometry and **penetration depths on the order of meters** inside the Elastomer model (see Genesis `ElastomerDisplacement` / FOTS formulation). Validation uses **Euclidean norm per row**, then mean/max — a **sim-internal “contact strength” index**. There is **no built-in SI conversion** to real force; align thresholds to hardware using events + a cheap proxy (e.g. motor current) as described in `examples/unisis_example/tactile_benchmark_mini/README.zh-CN.md` §7.1–7.2.

## Scene YAML (`scene:` block)

- `entities`: list of `add_entity` dicts (`id`, `type`, …); use `file_preset: franka` for MJCF preset
- `sensors`: `entity_id`, optional `alias` (`left`/`right`), `config` for `add_entity_sensor`
- `camera`, `sim_options`, `rigid_options`, `create_scene` flags

See `examples/unisis_example/tactile_benchmark_mini/tasks/`.
