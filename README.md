# Unisis

**Build robot scenes, execute tasks, and turn simulation into training data.**

Unisis connects Python task code to Genesis or Newton physics, optional Unity
rendering, and LeRobot dataset recording. Separate experiment workflows support
native LIBERO evaluation, rollout collection, and SmolVLA fine-tuning.

[Quickstart](#quickstart) · [Examples](examples/README.md) · [Experiment workflows](docs/workflows/README.md) · [Rendering](docs/rendering.md)

![A Franka arm, grocery objects and a basket in a simulated lab rendered by UnisisRender](docs/media/unisis-render-scene.webp)

*UnisisRender: a Franka manipulation scene with grocery objects and a basket.
Simulated environment; static capture.*

## From a task to a result

![Task code flows into Unisis, which runs physics and produces rendered views or datasets](docs/media/task-flow.svg)

Describe a task, write its Python controller yourself or with a coding agent,
and execute it against a scene. Unisis runs the physics, exposes observations
and actions, and can stream the scene to UnisisRender or record a LeRobot dataset.

For example, the [agent-task demo source](docs/media/readme_demo/README.md) starts
with “put the alphabet soup can in the basket.” A pi coding agent generated the
Python task; Unisis executes grasp and placement primitives and checks the final
object position. The agent authors the controller—it is not a per-step learned policy.

## What can I do?

| Task | Start here |
| --- | --- |
| Simulate rigid bodies and robot models | [Basic examples](examples/basic/) and [robot index](examples/README.md) |
| Build grasp, placement and stacking tasks | [Manipulation and synthesis](examples/synthesis/README.md) |
| Control a robot with a keyboard, camera or agent | [Teleoperation](examples/teleop/README.md) |
| Record observations and actions for learning | [LeRobot recording](docs/getting-started.md#data-recording) |
| Evaluate policies, collect rollouts and fine-tune checkpoints | [Experiment workflows](docs/workflows/README.md) |
| Inspect scenes in Unity or capture RGB/depth | [Rendering and cameras](docs/rendering.md) |

## Quickstart

Use Python **3.12+** and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run from the repository root:

```bash
git clone https://github.com/unisis-lab/unisis.git
cd unisis
uv sync

# Five colored cubes, Genesis on CPU, no Unity client required.
uv run python -m examples.basic.stack_cubes_gnp -b g --cpu --no-client --steps 300 -v
```

A backend viewer opens and the cubes settle under gravity. Omit `-v` for a
headless smoke check. This primitive scene needs no robot assets or model weights;
the first run may take longer while the backend initializes.

`uv sync` includes the simulation dependencies and LeRobot recording tools.
For Newton, install `uv sync --extra newton` and use `-b n` in this example.
See [installation choices and asset setup](docs/getting-started.md) for other tasks.

### Record your first dataset

```bash
uv run python -m examples.basic.record_lerobot_g --cpu --frames 60
```

This headless example records a small primitive scene to
`outputs/test/LerobotDataset` using the official LeRobot API. See
[recording and visualization](docs/getting-started.md#data-recording) for the next step.

### Use the experiment CLI

For evaluation, rollout collection or fine-tuning, start with a separate, lightweight
CLI environment and add only the runtime profiles your experiment needs:

```bash
UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups
.venv-workflows/bin/unisis --help
```

Follow the [workflow guide](docs/workflows/README.md) for profiles, policy workers,
configs and data contracts. Native LIBERO uses MuJoCo in its own runtime; it is
separate from the Genesis/Newton scene examples.

Prefer an agent-assisted setup? Copy the
[installation prompt](docs/getting-started.md#install-with-an-ai-agent) into your coding agent.

## Explore further

- [Example index](examples/README.md) — task categories, entrypoints and prerequisites.
- [Coverage and known limits](examples/VALIDATION.md) — checks actually run, including engine checks.
- [Rendering guide](docs/rendering.md) — Unity connections, Newton cameras and mesh materials.
- [Development](docs/development.md) — formatting and generated protocol bindings.

Examples involving robot models, learned policies or hardware need the resources
listed at their entrypoints. Unity rendering requires a separate renderer build;
Newton entity-attached cameras are not yet supported.
