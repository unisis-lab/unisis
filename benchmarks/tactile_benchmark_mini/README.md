## Unisis Tactile Benchmark (Mini)

**Simplified Chinese:** [`README.zh-CN.md`](README.zh-CN.md)

**Implementation lives in `unisis.validation`** (`ValidationEngine`, `evaluate_trajectory`, condition language, scene YAML). This folder holds **example YAML tasks** and short docs. Deeper API notes: `unisis/validation/README.md`. Trajectory logging: `TRAJECTORY.md`.

The mini benchmark is a **touch-centric** evaluation scaffold (see also `examples/unisis_example/tactile/franka_demo.py`). It focuses on:

- **Basic task success** (did the robot complete the task?)
- **Quality & efficiency** (how well and how fast was it done?)
- **Safety** (was the process and result physically safe, especially for fragile objects?)

Design philosophy:

- **Protocol style**: task specs live in **YAML files**, inspired by LIBERO / BDDL-style declarative tasks.
- **Touch as a first-class signal**: tasks reference **derived tactile scalars** (not only poses or gripper width).
- **Composable levels**: low / mid / high tasks reuse the same building blocks (signals, conditions, stages, safety).

**Operational notes (current codebase):**

- **Trajectory recording:** `Unisis.enable_trajectory_recording` (default **off**). See `TRAJECTORY.md` and `unisis/validation/README.md`.
- **Evaluation JSON** written by the example scripts uses **`safe`** (episode did **not** hit a `fail_if` hard safety), alongside `success`, `termination_reason`, etc.
- **`task.termination.max_steps`:** caps **offline** trajectory length in `evaluate_trajectory`. Teleop scripts use `--steps` for sim length (ESC to quit earlier).
- **Shared 3D assets:** `assets/` (next to `bundles/`). Bundles reference paths like `../assets/tray.glb`.
- **Genesis visuals:** optional `surface_color` on mesh entities; omit to keep embedded GLB materials (see `unisis/engine/genesis_engine.py`).
- **Teleop runners** (manual control + optional trajectory / eval; `-v` = keyboard + viewer):
  - `runners/franka_egg_validation_teleop.py` → `bundles/franka_egg_bundle.yaml`
  - `runners/franka_tray_scissors_validation_teleop.py` → `bundles/franka_tray_scissors_bundle.yaml`
  - `runners/franka_medicine_bottle_validation_teleop.py` → `bundles/franka_medicine_bottle_bundle.yaml`
  - `runners/franka_cups_validation_teleop.py` → `bundles/franka_cups_bundle.yaml`
  - `runners/franka_blocks_teleop.py` → `bundles/franka_blocks_bundle.yaml`
- **Non-interactive smoke:** `run_franka_egg_validation_smoke.py`

---

## 1. Data model overview

The benchmark assumes per-step records (keys are suggestions):

- **Time & indexing:** `t`, `step`
- **Robot / object:** `object_pos`, optional `eef_*`, `gripper_width` / closure extras from recording hooks
- **Tactile:** `tactile.left.displacement`, `tactile.right.displacement` (arrays of probe displacements)

The framework does not dictate logging; evaluation consumes a Python `list` of per-step dicts.

---

## 2. Protocol: YAML (`unisis.validation/v1`)

Each task typically defines:

- **`signals`**: aliases → **registered scalar primitives** (see `unisis/validation/signals.py`)
- **`stages`**: named milestones with `when` conditions
- **`success`**: top-level condition (often `stage.reached` + height / tactile windows)
- **`safety`**: `fail_if` (hard), optional `warn_if`
- **`termination`**: e.g. `success_hold_steps`, `max_steps`, `stop_on_unsafe`

**Authoritative examples:** `bundles/franka_egg_bundle.yaml`, `bundles/level3_safety_egg_grasp.yaml`.

The informal sketch below is illustrative; real tasks must use primitives that exist in `signals.py`:

```yaml
schema: unisis.validation/v1

task:
  name: example
  termination:
    success_hold_steps: 8
  signals:
    obj_height: object.height
    max_press_any: tactile.max_norm_any
  success:
    all:
      - stage.reached: safe_grasp
      - "obj_height: > 0.02"
  safety:
    fail_if:
      - "max_press_any: > 0.0035"
```

### 2.1 Conditions (implemented)

- Scalar comparisons on signal aliases, optional **`for N steps`** = **last N consecutive steps** (including current) must all satisfy the comparison.
- Logic: `all: [...]`, `any: [...]`
- Stages: `stage.reached: name`

See `unisis/validation/conditions.py` for exact semantics.

---

## 3. Example bundles under `bundles/`

- **Level 1 – Basic success:** `level1_simple_pick_and_place.yaml`
- **Level 2 – Quality & efficiency:** `level2_quality_soft_block_lift.yaml`
- **Level 3 – Fragile safety:** `level3_safety_egg_grasp.yaml`
- **Level 3 – Multi-stage:** `level3_multi_stage_insert_and_close.yaml`
- **Bundled scene + task (Franka + props):**
  - `franka_egg_bundle.yaml`
  - `franka_tray_scissors_bundle.yaml`
  - `franka_medicine_bottle_bundle.yaml`
  - `franka_cups_bundle.yaml`
  - `franka_blocks_bundle.yaml`
- Task-only YAMLs (e.g. `level3_blocks_grasp.yaml`, `level3_cup_grasp.yaml`, …) mirror bundle tasks without embedded `scene:`.

---

## 4. Implementation source of truth

- **Production evaluator:** `unisis/validation/` (`spec.py`, `conditions.py`, `evaluator.py`, `signals.py`, `scene.py`, `engine.py`).
- This folder **does not** ship a separate `protocol.py` prototype; older docs referring to it are obsolete.

---

## 5. How to use this folder

- Copy YAML from `bundles/`, adjust signals, success, safety.  
- Add primitives in `unisis/validation/signals.py` when you need new scalars.  
- When the schema stabilizes, consider a dedicated package and larger datasets.

This folder stays small on purpose so you can iterate on **protocol and examples** before a full benchmark freeze.
