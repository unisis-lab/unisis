# Unisis validation engine

Declarative evaluation (success, safety, stages) plus optional scene materialization from YAML (`schema: unisis.validation/v1`).

## Four-layer model (benchmark authoring)

| Layer | Role | Code |
|-------|------|------|
| 1 — Ontology | Stable hazard kind ids for filtering and tags | `unisis.validation.ontology` |
| 2 — Catalog | Index of existing bundles; **ontology-filtered** excerpts for agents | `unisis.validation.task_catalog` |
| 3 — Sub-templates | Human-maintained reusable patterns (above raw YAML) | `unisis/validation/subtemplates/*.yaml`, `subtemplate_registry.py` |
| 4 — YAML | Executable bundle consumed by `load_bundle` / `ValidationEngine` | `spec.py`, `engine.py` (unchanged contract) |

**Agent** (`unisis.validation.agent.ValidationScenarioAgent`): **two LLM rounds** — (1) plan JSON (`task_definition`, unique `task_name`, mesh, sub-template, vs **full catalog** dedup) — (2) executable `bundle` JSON only; round 2 must copy plan `task_definition` / `task_name` verbatim. Set **`UNISIS_AGENT_VERBOSE=1`** or **`--verbose`** to print full SYSTEM / USER / raw response each round to stderr. Requires `UNISIS_LLM_*`. CLI: `benchmarks/tactile_benchmark_mini/scripts/run_validation_agent.py`.

Authoring aids: `reference_default_template.yaml`, `template_conventions.md`.

## Task metadata (optional)

`task` may include:

- `ontology_tags`: list of ids from `ontology.ALL_KINDS`
- `task_definition`: one-line intent (for catalog deduplication)
- `subtemplate_id`: provenance link to a sub-template file

These fields do not change `evaluate_trajectory` semantics.

## Components (runtime)

| Piece | Role |
|--------|------|
| `ValidationEngine` | Load YAML; `materialize_scene(sim)`; `evaluate_trajectory(steps)` |
| Scene `file:` paths | Resolved relative to the YAML file directory when using `ValidationEngine.from_yaml` |
| `evaluate_trajectory` | Scan trajectory with hold-steps and termination rules |

## LLM configuration

Set environment variables (do not commit keys):

- `UNISIS_LLM_API_KEY` — required for the agent CLI
- `UNISIS_LLM_BASE_URL` — default `https://api.openai.com/v1`; DashScope compatible: `https://dashscope.aliyuncs.com/compatible-mode/v1`
- `UNISIS_LLM_MODEL` — e.g. `qwen-plus` or your OpenAI model id
- `UNISIS_LLM_TIMEOUT_S` — optional, default `120`
- `UNISIS_AGENT_VERBOSE` — set to `1` / `true` to log full LLM I/O to stderr (same as CLI `--verbose`)

See `unisis/ai.example.yaml`.

## Task YAML (summary)

- `termination`: `max_steps`, `stop_on_unsafe`, `success_hold_steps`
- `signals`: alias → primitive name (see `unisis.validation.signals`)
- If any signal uses `object.*`: set `tracked_entity_id` and, if needed, `tracked_entity_allowlist`
- Conditions: string or structured; `safety.fail_if` / `warn_if`

Trajectory steps should include `tracked_entity_id` when applicable (see main README notes).

## Tactile units

Primitive names such as `tactile.max_norm_any` are **not** Newtons. They aggregate displacement norms from the simulator (see `benchmarks/tactile_benchmark_mini/README.zh-CN.md`).

## Scene YAML (`scene:` block)

- `entities`, `sensors`, `camera`, `sim_options`, `rigid_options`, `create_scene`

Examples: `benchmarks/tactile_benchmark_mini/bundles/`.
