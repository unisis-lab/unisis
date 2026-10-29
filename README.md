<h1 align="center">Unisis</h1>

<p align="center"><strong>Give your agent a world to act in.</strong></p>

<p align="center">
Build a scene. Put a robot to work. Capture what happens.<br>
A simulation workspace for robot tasks, visual feedback, and learning data.
</p>

<p align="center">
English · <a href="README_cn.md">简体中文</a><br>
<a href="#quickstart">Get started</a> ·
<a href="examples/README.md">Explore examples</a> ·
<a href="docs/workflows/README.md">Run experiments</a>
</p>

---

## “Put the soup can in the basket.”

A useful agent needs more than an answer. It needs a place to try the task.

![A Franka arm reaches toward a soup can beside a basket in the UnisisRender laboratory scene](docs/media/unisis-render-scene.webp)

<p align="center"><sub>Franka manipulation scene in UnisisRender · simulated environment · static capture</sub></p>

**Describe the goal.** A pi coding agent reads the scene, selects existing manipulation
primitives, and writes the Python task.

**Let physics do the work.** Unisis executes the grasp, lift, and placement in Genesis.
The task checks whether the can ends up inside the basket.

**See what happened.** UnisisRender displays the synchronized scene. For data collection,
Unisis can also record observations and actions through the LeRobot API.

[Read the generated task →](docs/media/readme_demo/agent_task.py) ·
[Explore the scene →](examples/lab/franka_0_alphabet_soup_basket.yaml) ·
[Reproduce the demo setup →](docs/media/readme_demo/README.md)

<details>
<summary>How the agent participates</summary>

In this example, pi generates Python code that calls existing manipulation primitives.
Unisis executes that code; the model does not produce an action at every physics step.
You can also author task scripts directly. The screenshot shows the renderer; a complete
motion recording is not yet published.

</details>

## One scene. More ways to experiment.

### Build the task you actually care about

Start with a few rigid bodies or a robot workspace. Compose grasping, placement,
and stacking tasks, then drive them with Python, a keyboard, a camera, or an agent.
Genesis and Newton provide the physics backends; each example lists its requirements.

[Scene and robot examples](examples/README.md) ·
[Manipulation primitives](examples/synthesis/README.md) ·
[Teleoperation](examples/teleop/README.md)

### Watch the world respond

Inspect a running scene in UnisisRender, or capture RGB and depth with scene cameras.
Use visual feedback to understand the robot's motion, object contacts, and final state.

[Unity rendering and cameras](docs/rendering.md)

### Turn interaction into data—and data into experiments

Record observations and actions directly into LeRobot datasets. For policy experiments,
use the separate native LIBERO workflows to evaluate, collect rollouts, and fine-tune
SmolVLA checkpoints in isolated runtime environments.

[Dataset recording](docs/getting-started.md#data-recording) ·
[Policy evaluation and fine-tuning](docs/workflows/README.md)

---

## Quickstart

**Start with five cubes. No robot assets, model weights, or Unity build required.**

### Let your coding agent handle setup

Use the complete prompt below to inspect your machine, choose the right dependencies,
and verify the installation.

<details>
<summary>Expand the complete installation prompt and copy it into your coding agent</summary>

Copy this prompt into your coding agent in the environment where you want to use
Unisis. The agent inspects that environment, asks only about missing goals or
engine preferences, and installs the dependencies needed for your choice.

```text
Install and verify Unisis in this environment. Execute the setup, rather than
only giving me instructions. Repository: https://github.com/unisis-lab/unisis

1. Reuse the current checkout if it is this repository, preserving local changes.
   Otherwise clone into a suitable new directory, using my requested revision or
   the default branch. Read its README and dependency manifests first; for learning
   workflows also read .agents/skills/unisis-workflows/SKILL.md and
   docs/workflows/README.md. Follow the checked-out version's instructions.
2. Inspect the current OS, architecture, Python/uv, available GPU and drivers,
   existing environments and installed dependencies yourself. Do not ask me to
   repeat information available locally. Do not install packages during discovery.
3. Use any purpose and engine preference I already supplied. If missing, ask what
   I want to do (for example simulation/rendering, data collection, policy
   inference, training/evaluation, or just the CLI) and, where relevant, which
   supported engine I prefer. If I am unsure, recommend a suitable option based
   on this machine and my goal. Ask only unresolved questions and wait for my
   answer before installing. LIBERO is a benchmark using native MuJoCo, not an
   interchangeable simulation engine; do not assume I want LIBERO or SmolVLA.
4. Explain the smallest supported dependency selection for that goal, then install
   it. Do not default to all extras or all workflow profiles. Check actual manifest
   boundaries: if a requested engine shares a larger dependency bundle, explain
   that limitation and ask before expanding beyond my selected scope.
   For CLI-only use, preserve the root .venv and run from the repository root:
   UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups
   For workflows, add only the profiles needed for the selected operation using
   uv sync --locked --project profiles/<profile>. Do not carry the CLI's
   UV_PROJECT_ENVIRONMENT override into profile commands or merge profile venvs.
   Root uv sync includes the simulation group; use it only when that bundle fits
   my choice. Preserve lockfiles and existing environments; do not silently
   replace an environment with a different dependency selection.
5. Verify only the selected features, starting with cheap checks. For the CLI,
   check .venv-workflows/bin/unisis --help, capabilities and the relevant schemas
   and example configs. For an installed native LIBERO runtime, follow the guide's
   reset/render/step check (macOS uses MUJOCO_GL=glfw). For another engine, run its
   documented minimal smoke check. Installing dependencies alone does not prove
   that rendering, a model, or an end-to-end workflow works. Do not download model
   weights or start training unless my selected task requires and authorizes it.
6. Use writable caches as needed, without deleting existing caches. Reuse existing
   authentication without requesting or printing secrets. Report concrete platform,
   permission or dependency blockers instead of changing locks to bypass them.
   Finish with installation paths, checks actually run and their results, anything
   still unverified, and the next command for my selected goal.
```

</details>

### Or run it yourself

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

## Choose your next experiment

- [Example index](examples/README.md) — task categories, entrypoints and prerequisites.
- [Coverage and known limits](examples/VALIDATION.md) — checks actually run, including engine checks.
- [Rendering guide](docs/rendering.md) — Unity connections, Newton cameras and mesh materials.
- [Development](docs/development.md) — formatting and generated protocol bindings.

Examples involving robot models, learned policies or hardware need the resources
listed at their entrypoints. Unity rendering requires a separate renderer build;
Newton entity-attached cameras are not yet supported.
