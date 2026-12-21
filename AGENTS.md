# AGENTS.md

## Project Skills

Read the relevant repository skill when performing these tasks:

- Environment setup, dependency upgrades or compatibility failures:
  [unisis-setup](skills/unisis-setup/SKILL.md).
- Scene construction, `scope: scene` cameras, asset catalogs, physics check gates, or `api`/`agent` build-repair workflows:
  [unisis-scene](skills/unisis-scene/SKILL.md).
- Simulation execution, Newton solver integration, `DecisionBackend` AI teleop, or YAML scene preview:
  [unisis-simulation](skills/unisis-simulation/SKILL.md).
- Scene validation, three-layer synthesis agents, primitive specs or named LLM profiles:
  [unisis-synthesis](skills/unisis-synthesis/SKILL.md).
- Isolated LIBERO CLI workflows (`collect`/`train`/`eval`), SmolVLA/X-VLA/PI05 adapters, or policy transfer:
  [unisis-workflows](skills/unisis-workflows/SKILL.md).

## Architecture & Module Boundaries

| Module | Responsibility & Boundary |
| --- | --- |
| `unisis/engine/` | Unified `Unisis` facade (`unisis.py`), backend registry (`registry.py`), `BaseEngine` adapters (`genesis_engine.py`, `newton_engine.py`, `mujoco_engine.py`), sensor runtime (`sensor_runtime.py`), viewer debug gizmos (`debug/`), and Unity sync (`sync/`). Never expose backend-specific objects in public `Unisis` APIs. |
| `unisis/scene/` | Engine-agnostic `BaseEntity` wrappers (`entities/`, including `mjcf_links.py` and `mujoco_ik.py` helpers), `SceneManager` / `EntityManager` (`manager/`), and `position.py`. |
| `unisis/sensors/` | Camera and tactile sensor abstractions, layouts, backend adapters, and `compat.py`. |
| `unisis/teleop/` | Teleoperation device drivers (`devices/`), retargeting (`retarget/`), and shared `DecisionBackend` contracts (`contracts.py`). |
| `unisis/synthesis/` | Task environments (`env/base_env.py`), robot adapters (`adapters/`), manipulation API (`api/`), planning engines (`engines/`), LIBERO goal checker (`libero_goal_checker/`), and three-layer `TaskAgentRunner` (`agent/`). |
| `unisis/validation/` | Declarative `unisis.validation/v1` scene YAML loading/materialization (`scene.py`, `spec.py`) and two-round bundle synthesis (`agent/pipeline.py`). |
| `unisis/workflows/` | Production `unisis` CLI workflows (`collect`, `train`, `eval`) using `unisis.policy.v1` typed gRPC (`policies/rpc/`) and isolated `profiles/`. |
| `unisis/policies/` | Protocol-isolated remote policy bridges (`json_rpc/` for `unisis.json_policy` JSON-over-gRPC and `lerobot_async/` for legacy LeRobot 0.6.1 in `profiles/lerobot-async`) and shared `output.py` action extraction. Never mix endpoints across `unisis.policy.v1`, `unisis.json_policy`, and `lerobot_async`. |
| `unisis/utils/` | Pure leaf utilities (`paths.py`, `llm_config.py`, `llm_client.py`). Never import domain or physics-backend packages from `unisis/utils/`. |

## Environment & Verification

- Keep environments isolated: root `.venv` runs simulation (`genesis`, `mujoco`, optional `--extra newton`); `.venv-workflows` (`--no-default-groups`) runs CLI inspection and spawns isolated `profiles/<name>` subprocesses. Do not export `UV_PROJECT_ENVIRONMENT` across automatic profile launches.
- When re-syncing or upgrading packages in a root `.venv` that already contains optional extras (`newton`, `dev`, `train`), pass `--inexact` (`uv sync --locked --inexact`) to preserve existing extras. Native LIBERO belongs exclusively in the isolated `profiles/libero` environment (`uv sync --locked --project profiles/libero`).
- Run lint checks with `uv run ruff check unisis tests examples`.
- Run targeted tests with `uv run python -m unittest <test_module>` or `uv run python -m unittest discover -s tests`.

### Agentic CLI Inspection & Validation

- `uv run unisis capabilities`: machine-readable backends, primitives, profiles, and discovered skills.
- `uv run unisis doctor [--profile <name>] [--llm-profile <name>] [--live-llm]`: non-destructive check of backends, Git LFS asset pointers, profile `.venv` readiness, redacted LLM config, and renderer ports (`9888` / `9889`).
- `uv run unisis primitives [--name <tool>]`: inspect `PrimitiveSpec` parameters and engine constraints.
- `uv run unisis scene validate <scene.yaml> [--strict-llm-contract]`: validate `unisis.validation/v1` YAML and referenced asset paths.
- `uv run unisis scene catalog [--kind all|robots|objects] [--query ...] [--assets-dir ...]`: discover local robot presets and scene assets.
- `uv run unisis scene check <scene.yaml> [--backend genesis|mujoco|newton] [--steps N] [--output DIR]`: run static checks, cross-backend physics stability gate, and camera capture.
- `uv run unisis scene build|respond|repair|finalize|status --output <dir>`: drive the `api`/`agent` staged scene workflow with tamper-verified evidence.
- `uv run unisis validate --kind <collect|train|eval> --config <file|-> [--set k=v] [--preflight]`: validate config schemas, runtime lock/venv readiness, dataset provenance, and `run-dir` availability; inspect runs via `run status|events|stop <run_dir>`.

## Commit Guidelines

### Commit Messages

- Use the Conventional Commits format: `<type>(<scope>): <summary>`. Omit `(<scope>)` when a change spans multiple modules or has no clear scope.
- Write titles in English. Start the summary with a lowercase imperative verb, describe the specific change concisely, and omit the trailing period. Aim for at most 72 characters per title.
- Use the affected module or directory as the scope, such as `engine`, `teleop`, `benchmarks`, `assets`, or `editor`. Keep scope names consistent for each module.
- Avoid vague titles such as `update`, `fix bugs`, or `misc changes`.

Common types:

| Type | Purpose |
| --- | --- |
| `feat` | Add a feature |
| `fix` | Fix a bug |
| `refactor` | Restructure code without changing external behavior |
| `perf` | Improve performance |
| `docs` | Update documentation |
| `test` | Add or update tests |
| `style` | Adjust formatting without changing behavior |
| `build` | Change the build system or dependencies |
| `ci` | Change continuous integration configuration |
| `chore` | Perform other maintenance |
| `revert` | Revert an existing commit |

Examples:

```text
feat(teleop): add motion recording support
fix(engine): preserve imported mesh materials
refactor(benchmarks): simplify scene loading
docs: document commit conventions
```

### Commit Bodies and Special Cases

- A title is sufficient for simple changes. For complex changes, add a body after a blank line explaining the motivation, main behavior changes, and any relevant compatibility details.
- Mark breaking changes with `!` after the type or scope, for example `feat(engine)!: change scene configuration format`. Add a `BREAKING CHANGE:` footer explaining the impact and migration steps.
- For revert commits, include the reverted commit hash and the reason in the body.
- Merge and revert messages generated by Git may retain their default format.

### Commit Scope

- Keep each commit focused on one clear purpose. Include related code, tests, and documentation in the same commit.
- Separate unrelated features, fixes, refactors, and large formatting changes into distinct commits.
- Commit only changes relevant to the current task. Do not include, overwrite, or revert existing unrelated changes without authorization.
- Commit or push only when the user requests the corresponding action. Permission to edit files does not imply permission to commit or push.
