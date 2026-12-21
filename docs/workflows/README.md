# Unisis workflows

`unisis.workflows` collects LeRobot datasets from native LIBERO tasks, fine-tunes
SmolVLA checkpoints and evaluates policies. It does not provide online RL or
training from arbitrary Unisis scenes.

## Environments and commands

The workflow profiles use Python 3.12. LIBERO and the root simulation environment
require different MuJoCo versions, so they run in separate environments.
From the repository root:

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

Each run requires a new output directory. `python -m unisis.cli` is equivalent
to `unisis`.

`--runtime` selects the task or training environment; `policy.runtime` selects
the policy environment. Profiles are discovered under `profiles/`. For a package
installed outside the checkout, set `UNISIS_RUNTIME_ROOT` to the directory
containing the profiles and their lockfiles.

`validate` checks configuration without loading models or simulators. Training
configuration contains `dataset`, `checkpoint`, `steps`, `batch_size`, `seed` and
`learning_rate`. Training resume is not supported.

After training, copy the resulting `policy-spec.json` object into an evaluation
config's `policy` field and set `policy.runtime` to `smolvla`.

## Data and run status

- Collection keeps successful episodes by default. Set `dataset.success_only=false`
  to retain completed timeout or failure episodes. Cancelled and execution-error
  episodes are discarded; no retained episodes produces an `empty_dataset` error.
- Fine-tuning requires the collection metadata in `meta/workflows.json`.
  Completed episodes are retained if a later trial fails or is interrupted.
- `run.json` contains run status and artifact paths. Evaluation reports completion
  and success rates; the success rate excludes cancelled and error trials.
- `unisis run status <directory>` inspects a run.
  `unisis run stop <directory>` requests cancellation. Same-process model or
  simulator calls finish before observing a stop request.

Policy workers use the synchronous `unisis.policy.v1` protocol, which is not
compatible with the LeRobot AsyncInference service. Local workers communicate
through Unix-domain sockets. TCP endpoints require a trusted network or secure
tunnel.

## Platform and caches

LIBERO builds require a C/C++ compiler and make (Xcode Command Line Tools on
macOS). On macOS, rendering uses `MUJOCO_GL=glfw` and needs access to the window
service. Process-cleanup tests require `ps` access.

Cache locations can be overridden with:

| Variable | Cache |
| --- | --- |
| `NUMBA_CACHE_DIR` | Compiled Numba functions |
| `HF_DATASETS_CACHE` | Dataset and parquet readback |
| `HF_HOME` / `HF_HUB_CACHE` | Model, tokenizer and configuration files |
| `UV_CACHE_DIR` | uv downloads and builds |

`HF_HUB_CACHE` overrides the Hub location under `HF_HOME`.
`policy.local_files_only=true` disables model downloads and requires all model,
backbone and tokenizer files to be available locally.

## Development

```bash
uv sync --locked --no-default-groups --group workflow-dev --extra rpc
uv run --no-default-groups --group workflow-dev --extra rpc python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. unisis/workflows/policies/proto/policy.proto
```

For agent-assisted operation, see the
[workflow skill](../../skills/unisis-workflows/SKILL.md).
