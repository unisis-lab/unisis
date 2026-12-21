# Validation

`ValidationEngine.from_yaml(path)` loads a `unisis.validation/v1` bundle.
Use `materialize_scene(sim)` to create its scene and `evaluate_trajectory(steps)`
to evaluate success, safety and termination conditions.

## Bundle authoring

- [Bundle template](reference_default_template.yaml)
- [Scene YAML reference](scene_yaml_full_reference.yaml)
- [Path and metadata conventions](template_conventions.md)
- [Reusable sub-templates](subtemplates/)

Scene asset paths are relative to the bundle YAML. Object signals require
`tracked_entity_id` and, where needed, `tracked_entity_allowlist`.
Tactile signals aggregate simulated displacement, not force in Newtons.

## LLM authoring

`unisis.validation.agent.ValidationScenarioAgent` generates a plan and then a
bundle. Configure it through environment variables or
[`unisis/ai.example.yaml`](../ai.example.yaml):

| Variable | Purpose |
| --- | --- |
| `UNISIS_LLM_API_KEY` | Provider credential; keep it out of Git |
| `UNISIS_LLM_BASE_URL` | API endpoint; default `https://api.openai.com/v1` |
| `UNISIS_LLM_MODEL` | Model ID |
| `UNISIS_LLM_TIMEOUT_S` | Request timeout; default 120 seconds |
| `UNISIS_AGENT_VERBOSE` | `1` logs full prompts and replies to stderr |

## Scene CLI and staged workflow

- `scene.sensors` supports both link-attached entity sensors (`entity_id`) and world-space scene cameras (`scope: scene`, `alias`, `config.type: camera`).
- `uv run unisis scene validate <scene.yaml>`: validate general scene structure, normalized quaternions, and asset references without starting physics.
- `uv run unisis scene catalog [--kind all|robots|objects] [--query ...]`: inspect built-in robot presets and local object assets.
- `uv run unisis scene check <scene.yaml> [--backend mujoco|newton|genesis]`: run static checks, multi-view PNG capture, positional/rotational stability checks, and SHA-256 report binding.
- `uv run unisis scene build|respond|repair|finalize|status --output <dir>`: drive the `api`/`agent` staged build-check-repair-finalize workflow; see [unisis-scene skill](../../skills/unisis-scene/SKILL.md).
