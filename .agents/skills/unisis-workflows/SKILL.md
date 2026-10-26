---
name: unisis-workflows
description: Run and diagnose Unisis native LIBERO policy evaluation, rollout collection, and SmolVLA checkpoint fine-tuning using the unisis CLI and isolated runtime profiles. Use for executing these experiments or inspecting their results, not generic scene authoring, teleoperation, or unrelated Unisis code edits.
---

# Unisis workflows

Use the repository's `unisis` command (`unisis.cli:main`, also `python -m unisis.cli`). Workflow implementation lives in `unisis.workflows`. Commands below assume the repository root and an interpreter/environment with the package installed. Prefer an existing suitable environment; avoid synchronizing the default simulation stack just to inspect a config. If `unisis` is not on PATH, use that environment's Python with `-m unisis.cli`. For a separate lightweight launcher, follow the guide's `.venv-workflows` setup, not bare `uv run` from the root.

## Select the operation and environment

Read the [workflow guide](../../../docs/workflows/README.md) for environment setup, troubleshooting, or dataset compatibility. Use `unisis capabilities`, `unisis schema <collect|train|eval>`, and the selected command's `--help` to inspect the current interface. Capabilities describe supported operations and installed metadata, not tested hardware availability.

Run only the requested portion of the loop. Evaluation does not require collecting a dataset or training first. Choose trials, frame/step limits, and training steps from the user's request; when running a smoke check, describe its small budget and do not present it as a learning benchmark.

The supplied runtime profiles require Python 3.12:

| Operation | Execution environment | Starting config |
| --- | --- | --- |
| Native LIBERO evaluation | `--runtime libero`, `policy.runtime: smolvla` | `examples/workflows/eval-libero-smolvla.json` |
| Policy rollout collection | `--runtime libero`, `policy.runtime: smolvla` | `examples/workflows/collect-native-policy.json` |
| SmolVLA fine-tuning | `--runtime lerobot-training` | `examples/workflows/train-native-finetune.json` |

Synchronize only needed profiles with `uv sync --locked --project profiles/<name>`. Root `uv sync` installs the default simulation dependencies. Profiles are separate environments and must remain separate: native LIBERO's MuJoCo version differs from the main Newton environment. If running an installed wheel outside the checkout, set `UNISIS_RUNTIME_ROOT` to this checkout's absolute `profiles/` directory. No SSH or upload is performed by `--runtime`.

## Configure and execute

Copy the relevant example to an experiment-specific config, adapting it to the requested task/model/data. Training has direct `dataset`, `checkpoint`, `steps`, `batch_size`, `seed`, and `learning_rate` fields; there is no generic trainer registry or `--resume`. Current built-ins are native LIBERO, LeRobot policies, and SmolVLA fine-tuning. Other tasks and arbitrary Unisis scenes require implementation work rather than an invented provider name.

Run `unisis validate --kind <operation> --config <config.json>` before launching. It validates configuration, not dependency availability, model assets, device support, or task/policy semantic compatibility. Do not change action semantics, camera resolution, control frequency, or the physical engine just to make a config pass. Preserve pinned model/backbone revisions unless changing the model is part of the task.

Execute with a fresh run directory, for example:

```bash
unisis eval --runtime libero --config examples/workflows/eval-libero-smolvla.json --run-dir outputs/my-eval
```

Use `collect` or `train` and the corresponding profile/config for those operations. Runtime and model startup can take time; retain stdout/stderr when using host-managed background jobs. Commands return structured JSON on stdout and diagnostics on stderr.

Collection defaults to keeping successful episodes only. An `empty_dataset` result means no completed episodes met that selection rule. Retain timeout/failure episodes only when that matches the requested dataset, by explicitly setting `dataset.success_only=false`; do not silently relax it. Cancelled/error episodes are discarded. Training requires semantic provenance in `meta/workflows.json` (legacy `meta/harness.json` is accepted); ordinary LeRobot or Unisis recordings are not automatically compatible.

After training, use the emitted `policy-spec.json` as the evaluation config's `policy`, then set `policy.runtime` to the appropriate inference profile (`smolvla` for the supplied example). Check that evaluation actually loads the emitted checkpoint. Training's checkpoint spec must not contain a policy runtime or endpoint.

## Inspect results and recover

Use `unisis run status <run-dir>` and inspect `run.json` plus its artifact references. `events.jsonl` and `trainer.log` may not exist when no event was emitted or training failed before launch. For evaluation, inspect `evaluation.json`, trial statuses, completion rate, success rate, and available trajectories/videos. A completed run with timeout episodes is not task success; a few optimizer steps do not demonstrate improved policy performance.

Use `unisis run stop <run-dir>` for cooperative cancellation. RPC connection/loading/inference waits observe stop requests and managed local workers are cleaned up; same-process native calls may need to return first. Do not retry a stateful RPC action after a timeout. Diagnose its structured error and run state before starting a new run. Explicit endpoint services remain managed by their owner.

Before a real run in a restricted environment, check the relevant OS access and writable caches. On macOS LIBERO uses `MUJOCO_GL=glfw` and needs the window/graphics service; a sandbox denial is blocked execution, not permission to switch engines. Process-cleanup tests need `ps`; record denied tests as blocked rather than silently skipping them.

Use `NUMBA_CACHE_DIR` for Numba when reusing read-only dependencies and `HF_DATASETS_CACHE` for dataset/parquet caches; model `HF_HOME` / `HF_HUB_CACHE` and `UV_CACHE_DIR` are separate. Set affected overrides before imports, keeping existing usable caches where possible. A cached snapshot directory does not establish that all weights and backbone/tokenizer assets are present. Offline mode requires the complete pinned files. Do not export one `UV_PROJECT_ENVIRONMENT` for multiple automatic runtime profiles: it would point their separate projects at the same environment.

For dependency/cache failures, inspect the error's `code`, `stage`, `details`, and `suggested_action`. Configure writable uv/Hugging Face caches where needed rather than deleting caches or weakening locks. Stop repeating a failed launch until its dependency, configuration or asset cause is resolved. The synchronous workflow RPC is not compatible with `unisis.learning` AsyncInference; do not interchange their endpoints.

Report the actual config/runtime, run path, completed versus attempted trials, task outcomes, and any skipped or unverified work. Link generated artifacts. Distinguish pipeline execution from measured policy quality.
