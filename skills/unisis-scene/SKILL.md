---
name: unisis-scene
description: Construct, inspect, verify, and iteratively repair Unisis YAML scenes with world-space cameras, asset/robot catalog queries, cross-backend physics stability gates, and api/agent staged workspaces.
---

# Unisis Scene Construction & Verification

## Scope and Entry Points

- `uv run unisis scene catalog [--kind all|robots|objects] [--query TEXT] [--assets-dir PATH] [--with-bounds]`: discover built-in robot presets (`file_preset`, `robot_adapter`, `default_qpos`) and local object meshes/MJCF files.
- `uv run unisis scene validate <scene.yaml> [--strict-llm-contract]`: static schema, quaternion/scale, asset resolution, and `scope: scene` / `entity_id` sensor validation without launching physics.
- `uv run unisis scene check <scene.yaml> [--backend genesis|mujoco|newton] [--steps 200] [--tolerance 0.05] [--static-only] [--output DIR]`: static checks + real physics settle check + initial/final multi-view PNG capture + SHA-256 evidence digests (`validation.json`, `physics_check.json`, `images.json`, `scene_check.json`).
- `uv run unisis scene build|respond|repair|finalize|status`: staged build-check-repair-finalize workspace with frozen `input/task.json`, round history `builds/round_NN/`, and tamper-verified `final/scene.yaml`.

## Scene YAML Sensor Contract

`scene.sensors` supports two scopes uniformly in both `materialize_scene` and `UnisisBaseEnv.load_scene_from_yaml`:

- **World-space scene camera (`scope: scene`)**: omits `entity_id`, requires unique optional `alias` and `config.type: camera` (`pos`, `lookat`, `up`, `res`, `fov`, `near`, `far`, `output`). Wait-free world framing; registered via `sim.add_scene_camera(cfg)`. For downward top-down views, set `up: [0.0, 1.0, 0.0]` so `up` is not collinear with `(lookat - pos)`.
- **Link-attached sensor (`scope: entity`, default)**: requires `entity_id` and `config` (`type: camera` or `type: tactile`, `link`, ...); registered via `sim.add_entity_sensor(entity, cfg)`.

## Dual `api` / `agent` Workflow & Anti-Bypass Invariants

- `--backend auto` selects `api` when `LLMConfig.from_env` is configured and otherwise selects `agent`. Once initialized for an `--output` directory, `backend` and `input/task.json` are locked.
- In `agent` mode, `uv run unisis scene build` pauses with `status: "awaiting_response"` and outputs `request_path` (`builds/round_NN/agent/request.json` containing the prompt, schema, catalog excerpt, and prior failure evidence/images during repair). The host agent submits `response.json` via `uv run unisis scene respond --output ... --response ...`, then resumes `uv run unisis scene build --output ...`.
- **Anti-bypass enforcement**:
  - Repair rounds reject deleting `required_entities`, changing dynamic entities (`fixed: false`) to `fixed: true`, disabling entity/global collisions (`collision: false` / `enable_collision: false` / `disable_constraint: true`), zeroing gravity, or path traversal outside allowed roots.
  - `passed=true` and `finalize` verify SHA-256 digests across `scene.yaml`, referenced assets, `images.json`, view PNGs, and `state.json`. Any post-check edit flips `status` back to `failed` (`evidence_mismatch`).

## Known Constraints

- Newton backend renders `plane` / primitive `surface_color` via `NewtonSceneCamera`, while MuJoCo offscreen cameras require OpenGL/OSMesa on headless hosts (`camera_render_failed` warnings are reported explicitly and only fail `check` when `--require-cameras` is set).
- `check` runs in headless CPU mode with Unity sync disabled; use `uv run python examples/synthesis/scene_yaml/load_scene_yaml.py --scene-yaml <file> -b g|m|n [--headless] [--save-views DIR]` for interactive or scriptable multi-backend previewing.
