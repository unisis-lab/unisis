---
name: unisis-workflows
description: Run and adapt LeRobot policy inference (SmolVLA, X-VLA, PI05), PI05 simulation transfer, native LIBERO evaluation/collection, and SmolVLA fine-tuning through Unisis runtime profiles. Use for model/runtime compatibility and isolated CLI policy experiments; exclude unrelated code edits, installation, and teleoperation.
---

# Unisis workflows

## Expected result

Configuration validity, real execution, physical task completion, and measured
policy quality are different outcomes. Evaluation does not require new collection
or training. A smoke run establishes pipeline readiness; optimizer steps alone do
not establish improved policy quality.

The implementation is `unisis.workflows`. CLI `capabilities`, `schema`, and
`validate` describe metadata and configuration, not installed dependencies, model
assets, device access, or runtime policy compatibility. Commands and procedures
live in the [workflow guide](../../docs/workflows/README.md).

## Runtime and configuration contracts

The supplied profiles use Python 3.12:

| Operation | Runtime selection | Example / Profile |
| --- | --- | --- |
| `eval` | `--runtime libero`, `policy.runtime: smolvla\|xvla` | `eval-libero-smolvla.json` |
| `collect` | `--runtime libero`, `policy.runtime: smolvla` | `collect-native-policy.json` |
| `train` | `--runtime lerobot-training` | `train-native-finetune.json` |
| `policy` (standalone worker) | `profiles/pi05`, `profiles/smolvla`, `profiles/xvla` | Isolated `unisis.policy.v1` gRPC workers |
| `legacy-async` | `profiles/lerobot-async` | Legacy LeRobot 0.6.1 gRPC client (incompatible with `unisis.policy.v1`) |

Preflight validation supports `--preflight` (checking profile lock/venv readiness,
dataset `meta/workflows.json` provenance, and `run-dir` availability), `--config -`
(stdin JSON), and `--set key=value` overrides on `validate`, `collect`, `train`, and `eval`.
Use `unisis run events <directory> [--tail N]` alongside `unisis run status <directory>`
to inspect `events.jsonl` progress without polling raw files.

Native LIBERO and the root Newton environment require different MuJoCo versions.
Profiles isolate dependencies, not OS graphics or process permissions.
`.venv-workflows` omits the default simulation dependency group; bare root
`uv run` or `uv sync` includes it. An exported `UV_PROJECT_ENVIRONMENT` can break
automatic profile isolation. Outside the checkout, `UNISIS_RUNTIME_ROOT` identifies
the absolute `profiles/` directory. `--runtime` launches locally, not over SSH.

Built-ins cover native LIBERO, LeRobot policies, and SmolVLA fine-tuning; arbitrary
scenes require additional implementation. Training accepts direct `dataset`,
`checkpoint`, `steps`, `batch_size`, `seed`, and `learning_rate` fields, with no
`--resume`; `checkpoint.runtime` and `checkpoint.endpoint` are unset for training.

Pinned model/backbone revisions, action order and units, camera shapes, control
frequency, and engine selection are part of compatibility. Equal tensor shapes
are insufficient. Offline readiness requires all weights, backbone, tokenizer,
and normalization assets, not just a snapshot directory.
[Policy runtime compatibility](references/policy-runtime-compatibility.md) covers
LeRobot inference and experimental PI05 transfer. Simulation policy examples have
their own parsers and are separate from native LIBERO CLI operations.

## Dataset and checkpoint outcomes

Collection retains successful episodes by default. `empty_dataset` means no
eligible episodes met that rule. `dataset.success_only=false` includes normally
completed timeout/failure episodes, but cancelled/error episodes remain excluded.
Training requires semantic provenance in `meta/workflows.json`; ordinary LeRobot
or Unisis recordings are not automatically compatible.

The emitted `policy-spec.json` identifies the trained checkpoint for evaluation;
its inference profile is supplied through `policy.runtime`. An evaluation that
still loads the original checkpoint does not measure the trained result.

## Run artifacts and failure semantics

`run.json` artifact references and `unisis run status` define run status.
`evaluation.json` contains trial outcomes, completion rate, and success rate.
Success rate excludes cancelled/error trials, so it is incomplete without
completion rate. A completed run containing timeouts is not task success.
`events.jsonl` and `trainer.log` may be absent before their stages begin.
Structured stdout and diagnostic stderr carry different evidence; fresh run
paths prevent stale artifacts from appearing to be current results.

`unisis run stop` requests cooperative cancellation. RPC waits observe it;
same-process native calls may return later. Managed local workers are cleaned up,
while explicit endpoints remain owned by their existing service manager.
Stateful RPC retries after a timeout can duplicate work. Error `code`, `stage`,
`details`, and `suggested_action` identify the failing boundary.

Workflow RPC is `unisis.policy.v1`; it is incompatible with the lightweight
`unisis.policies.json_rpc` JSON policy protocol and legacy LeRobot AsyncInference endpoints.
A graphics or process-access denial is blocked execution, not a passing result or
justification for changing engines.
