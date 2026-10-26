# Unisis workflows

`unisis.workflows` runs the existing native LIBERO → policy rollout / LeRobot dataset → SmolVLA checkpoint fine-tuning → evaluation loop. It is part of the Unisis package. It does not yet turn arbitrary Unisis scenes into trainable tasks or provide online RL.

The implementation uses direct task and policy construction, concrete configuration schemas, and one shared `rollout.run_trials` executor for collection and evaluation. There is no entry-point plugin registry or generic trainer framework. Robot observations remain separate from simulator snapshots and task success signals.

For agent-driven operation, use the repository skill [unisis-workflows](../../.agents/skills/unisis-workflows/SKILL.md).

## Environments and commands

The default `uv sync` still installs the simulation environment. The package's mandatory dependencies are only NumPy and Pydantic; simulation dependencies live in the default `simulation` dependency group. For a lightweight workflow-only checkout use `uv sync --no-default-groups`. A plain wheel / `pip install unisis` now installs the lightweight core; use the repository's default `uv sync` for simulation.

The three checked-in profiles require Python 3.12 and install this same package without the root project's development groups. Keep them separate: native LIBERO uses MuJoCo 3.8.0, while the main Newton environment requires the 3.12 series.

For a separate lightweight launcher, run the following from the checkout. The
command-scoped environment variable leaves the existing root `.venv` alone; do
not export it globally, since task and policy profiles need different environments.

```bash
UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups
uv sync --locked --project profiles/libero
uv sync --locked --project profiles/smolvla
uv sync --locked --project profiles/lerobot-training

.venv-workflows/bin/unisis capabilities
.venv-workflows/bin/unisis schema train
.venv-workflows/bin/unisis validate --kind eval --config examples/workflows/eval-libero-smolvla.json
.venv-workflows/bin/unisis eval --runtime libero --config examples/workflows/eval-libero-smolvla.json --run-dir outputs/libero-eval
.venv-workflows/bin/unisis collect --runtime libero --config examples/workflows/collect-native-policy.json --run-dir outputs/native-collection
.venv-workflows/bin/unisis train --runtime lerobot-training --config examples/workflows/train-native-finetune.json --run-dir outputs/native-finetune
```

`python -m unisis.cli` is equivalent to `unisis`. Each run needs a new output directory. The example collection keeps successful episodes only; an unsuccessful rollout can produce an `empty_dataset` error. Set `dataset.success_only=false` explicitly to retain normally completed timeout/failure episodes. Cancelled and execution-error episodes are discarded.

Top-level `--runtime` selects the task or training environment; `policy.runtime` selects the policy environment. Runtime profiles are discovered under the checkout's `profiles/`. For a wheel installed elsewhere, set `UNISIS_RUNTIME_ROOT` to an absolute directory containing these profiles. They are deployment configuration, not bundled wheel data. A runtime profile's `uv.lock` must exist and match its project.

Training JSON contains `dataset`, `checkpoint`, `steps`, `batch_size`, `seed`, and `learning_rate` directly, without `trainer/options` wrappers. There is one built-in fine-tuner (SmolVLA); `--resume` is not supported. Task options are validated as LIBERO options at config loading time. `validate` has one level and does not initialize simulators, load models, check device availability, or prove task/policy semantic compatibility.

After training, put the resulting `policy-spec.json` object into an evaluation config's `policy` field and set `policy.runtime` to `smolvla`. The file refers to the new checkpoint; it does not choose an inference environment automatically.

## Local execution and caches

The profiles isolate Python dependencies, not OS permissions. On macOS, native
LIBERO rendering needs access to the window/graphics service (`MUJOCO_GL=glfw`).
If a sandbox blocks that service, report rendering as blocked or use an authorized
host execution environment; changing the task or engine is not a workaround.
Process-cleanup tests also require `ps` access. These are environment limitations,
not passing tests or proof of a process cleanup defect.

The LIBERO profile supplies CMake 3 specifically to the isolated builds of
`egl-probe` and `hf-egl-probe`; no global CMake downgrade is needed. A C/C++
compiler and make are still required (Xcode Command Line Tools on macOS).

For read-only dependency/cache locations, set only the affected overrides before
starting Python, using writable directories selected for the run:

- `NUMBA_CACHE_DIR`: Numba compiled functions, which otherwise may be cached beside dependencies.
- `HF_DATASETS_CACHE`: dataset/parquet readback caches, separate from model weights.
- `HF_HOME` / `HF_HUB_CACHE`: model/config/tokenizer caches; an existing `HF_HUB_CACHE` overrides the Hub location under `HF_HOME`.
- `UV_CACHE_DIR`: uv downloads and build caches.

Changing cache roots can require downloading assets again. A snapshot directory
alone does not prove all pinned weights and backbone/tokenizer files are cached.
Use `policy.local_files_only=true` for an offline run only after checking that
those files are complete. Preserve network/TLS failure evidence and the user's
selected endpoint rather than silently replacing it or repeating stateful actions.

## Data and execution boundaries

- Action order, units, bounds, control frequency, state features and camera shapes are checked explicitly. Equal tensor sizes do not establish compatibility.
- New datasets contain `meta/workflows.json` with the task/policy contract, source trials and applied-action provenance. Training and visualization also read legacy `meta/harness.json`. When both exist, the new file takes precedence. Ordinary Unisis recordings need this semantic metadata before they can be used by this fine-tuner.
- `run.json` and its artifact references are the source of run status. `events.jsonl` is created only when needed. Evaluation records frozen trials, snapshots, actions, completion rate and success rate; success rate excludes cancelled/error trials and must be read alongside completion rate.
- `unisis run status <directory>` inspects a run; `unisis run stop <directory>` requests cooperative cancellation. RPC waits check stop requests and local workers are reaped. Same-process model or simulator calls must return before cancellation can be observed.
- Policy RPC is the synchronous `unisis.policy.v1` protocol. It is separate from the existing `unisis.learning` AsyncInference service and is not wire-compatible. Local workers use UDS; explicit TCP endpoints require a trusted network or secure tunnel and remain managed by their owner.
- Optional libraries and model assets are loaded lazily. Set writable `UV_CACHE_DIR`, `HF_HOME` / `HF_HUB_CACHE` when required by your execution environment. No fallback silently replaces an engine, task or model.

## Development

```bash
uv sync --locked --no-default-groups --group workflow-dev --extra rpc
uv run --no-default-groups --group workflow-dev --extra rpc pytest tests/workflows -m 'not integration' -q
uv run --no-default-groups --group workflow-dev --extra rpc python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. unisis/workflows/policies/proto/policy.proto
```

Core tests cover native collection, fine-tuning, rollout semantics, local RPC and process cleanup. For native LIBERO adapter checks after synchronizing its profile:

```bash
uv run --locked --project profiles/libero pytest tests/workflows/test_tasks.py -q
```

## Migration provenance

Imported from `embosys/unisis-harness` at `bb255c9af2eb3fa15074b4fb4c01cf6aabc8e87c`, including its working-tree cancellation fixes in collection, rollout and policy RPC, and their regression tests. The source checkout was not modified. Research papers, output datasets/checkpoints, screenshots, generated Unity assets, local environments and historical review artifacts are not part of this code migration.

The source project's historical tiny-budget training runs establish that its earlier pipeline executed; they are not validation of this migration or evidence of improved policy performance. Migration checks are reported in the PR.
