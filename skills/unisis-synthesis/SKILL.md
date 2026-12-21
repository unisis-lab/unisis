---
name: unisis-synthesis
description: Run and extend Unisis scene validation, multi-stage task synthesis agents, primitive registries, and named LLM profiles. Use for LLM-driven manipulation planning, unisis.validation/v1 YAML scenario generation, or primitive schemas; exclude standard simulation execution and native LIBERO policy workflows.
---

# Unisis synthesis and validation agents

Use this skill when running, debugging, or extending the built-in task
synthesis agent (`unisis.synthesis.agent`), YAML scenario generation
(`unisis.validation.agent`), or shared OpenAI-compatible LLM configuration
(`unisis.utils.llm_config`).

## Architecture overview

- **Three-layer task agent** ([runner.py](../../unisis/synthesis/agent/runner.py)):
  `TaskAgentRunner` coordinates `TaskLayer` (task decomposition into ordered
  subgoals), `SubtaskLayer` (primitive sequence planning and subtask-level
  evaluation/retry), and `PrimitiveLayer` (preflight preview, execution,
  multiview capture, and bounded LLM parameter revision).
- **Primitive metadata & registry** ([primitive_registry.py](../../unisis/synthesis/agent/primitive_registry.py)):
  `PrimitiveParamSpec`, `PrimitiveEngineSpec`, and `PrimitiveSpec` (defined in
  `primitive_types.py`) are the single source of truth shared between LLM prompt
  construction and `execute_primitive()` validation in `tools.py`.
- **Two-round scenario generation** ([pipeline.py](../../unisis/validation/agent/pipeline.py)):
  `ValidationScenarioAgent.generate_bundle()` generates a task plan (round 1)
  and a validated `unisis.validation/v1` YAML bundle (round 2) checked against
  `SceneSpec`, `validate_llm_scene_contract`, and the task catalog.

## Named LLM profile contracts

[ai.example.yaml](../../unisis/ai.example.yaml) defines local OpenAI-compatible
endpoint configuration. `unisis/ai.yaml` is gitignored; real API keys are not
tracked configuration.

- The config file is selected by `UNISIS_AI_CONFIG` (defaults to `unisis/ai.yaml`).
- Named profiles under `ai.profiles` are selected by `UNISIS_LLM_PROFILE` or
  `LLMConfig.from_env(profile=...)`.
- Field overrides are `UNISIS_LLM_API_KEY`, `UNISIS_LLM_BASE_URL`,
  `UNISIS_LLM_MODEL`, `UNISIS_LLM_TIMEOUT_S`, `UNISIS_LLM_MAX_TOKENS`,
  `UNISIS_LLM_MAX_RETRIES`, and `UNISIS_LLM_EXTRA_BODY`.
- Unauthenticated local endpoints need an explicit placeholder such as
  `api_key: "EMPTY"` — `LLMConfig` never invents credentials.

## Result boundaries

Primitive prompt metadata and execution validation share the same schema; a
primitive exposed to the LLM must have the same parameter and engine constraints
at execution. Generated bundles satisfy `SceneSpec`, the LLM scene contract, and
the task catalog. Schema validity does not establish physical task completion.

Offline configuration, SDK loopback, decision backend, and runner tests cover
configuration precedence, request handling, and orchestration without external
credentials or live simulation. Their implementations are in
`tests/test_llm_config.py`, `tests/test_openai_sdk.py`,
`tests/test_llm_decision_backend.py`, and `tests/test_agentic_runner.py`.
The `unisis.synthesis.agent.llm_smoke` entrypoint provides live named-profile
connectivity evidence; connectivity alone does not establish planning quality.
For machine-readable preflight and schema inspection without starting physics:

- `uv run unisis primitives [--name <tool>]`: emit `PrimitiveSpec` schemas and engine constraints.
- `uv run unisis scene validate <scene.yaml> [--strict-llm-contract]`: validate `unisis.validation/v1` YAML structure and asset references.
- `uv run unisis doctor --llm-profile <name> [--live-llm]`: check named LLM profile resolution (secrets redacted) and optional live connectivity.
