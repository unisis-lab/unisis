---
name: unisis-setup
description: Install, upgrade, or diagnose Unisis runtime dependencies, selected physics backends, assets, and renderer setup. Use for environment changes, lockfile updates, Git LFS assets, and compatibility failures; exclude simulation execution, task synthesis, and policy experiments.
---

# Unisis environment compatibility

## Expected result

A usable environment provides the requested backend or workflow with compatible
installed dependencies, required assets, and runtime evidence for that capability.
CLI metadata, successful imports, loaded weights, and listening ports each prove
only their own boundary; none alone establishes simulation or inference readiness.

The checked-out manifests and locks define dependency constraints. Root and
isolated profiles can have different Python and package requirements. Use
`uv run unisis doctor [--profile <name>]` (or `unisis doctor`)
for a non-destructive JSON readiness check covering installed backends, Git LFS
asset pointer detection, profile `.venv` sync status, redacted LLM configuration,
and renderer TCP/HTTP ports (`9888` / `9889`).

## Environment boundaries

| Capability | Environment |
| --- | --- |
| Simulation and LeRobot recording | Root `.venv`, with the default shared simulation group |
| Newton simulation | Root `.venv`, with the optional `newton` extra |
| CLI/config inspection | `.venv-workflows`, without default dependency groups |
| Native LIBERO, policy inference or fine-tuning | The corresponding isolated `profiles/` environment |

Root synchronization includes a shared simulation bundle even for one engine.
Native LIBERO is a MuJoCo benchmark, not a backend interchangeable with Unisis
scenes. A general setup request does not imply every profile or extra.
`UV_PROJECT_ENVIRONMENT` belongs to a single command: an exported CLI override can
redirect automatic profile launches into the wrong environment.

Existing usable environments, unrelated extras, locks, and caches are valuable
state. Replacing or merging environments can break capabilities outside the task.
When upgrading or re-syncing the root `.venv` that already carries optional
extras (`newton`, `dev`, `train`), pass `--inexact` (`uv sync --locked --inexact`)
so existing extras are preserved. Native LIBERO belongs exclusively in the
isolated `profiles/libero` environment (`uv sync --locked --project profiles/libero`).
Dependency upgrades have coupled constraints and require evidence at the changed
API boundary; see [dependency compatibility](references/dependency-upgrades.md).

## Assets and renderer

Primitive scenes need no robot assets. Robot scenes may require the checkout's
pinned `assets/` submodule with actual Git LFS contents rather than pointer files.
Submodule URL configuration can differ from the checkout's current declaration.

UnisisRender is a separate distribution, normally sourced from `../unisis-render`.
On macOS, a persistent installation on the startup disk avoids issues associated
with mounted images, network shares, or external-volume checkouts. The app and
`connections.yaml` belong together in a dedicated directory such as
`~/Applications/UnisisRender/`; `/tmp` is disposable storage.

Effective host/port settings can differ from files because of environment
variables, example CLI defaults, or an already-running app. TCP defaults to 9888;
mesh HTTP is a separate service on 9889. Renderer readiness means an actual backend
connection and live synchronized scene. Cached display is insufficient; see
[renderer evidence](../unisis-simulation/references/renderer-checks.md).

## Remote inference experience

An existing deployment's protocol, actual model identity, binding, authentication,
and runtime define its compatibility. A model name or open port does not prove
that a client can decode a real inference response. Loopback services can remain
loopback-bound through SSH forwarding.

Zero GPU utilization does not imply available memory or an unused card. Loaded
models and inference allocations can coexist with unrelated workloads. GPU UUID,
PID, port, and log location identify a deployment without adding transient machine
state to tracked source files.

## Documentation

[Installation choices](../../docs/getting-started.md) and the
[rendering guide](../../docs/rendering.md#unisisrender) contain setup procedures.
[Simulation](../unisis-simulation/SKILL.md) and
[workflows](../unisis-workflows/SKILL.md) define capability-specific outcomes.
