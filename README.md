<h1 align="center">Unisis</h1>

<p align="center"><strong>Robot simulation, task execution and data collection.</strong></p>

<p align="center">
Configure scenes with Python or YAML, control robots with scripts or teleoperation,<br>
and save camera images and actions as LeRobot datasets.
</p>

<p align="center">
English · <a href="README_cn.md">简体中文</a><br>
<a href="#let-your-coding-agent-handle-setup">Agent setup prompt</a> ·
<a href="#quickstart">Get started</a> ·
<a href="examples/README.md">Explore examples</a> ·
<a href="docs/workflows/README.md">Run experiments</a>
</p>

---

## See Unisis in action

[![Unisis overview: scenes, robot control, task execution, data collection, visualization and policy workflows](docs/media/unisis-preview.gif)](docs/media/unisis-overview.mp4?raw=true)

[Download the full video (60s)](docs/media/unisis-overview.mp4?raw=true) · [Download the agent clip (20s)](docs/media/unisis-agent-dst.mp4?raw=true) · [Footage and validation notes](docs/media/readme_demo/overview/README.md)

The 12-second loop highlights agent-generated scripts, grasping, multi-camera data and rendering.
The full video is 60 seconds, with Chinese captions.

## Features and examples

Write task scripts yourself or have a coding agent call the existing grasping and
placement functions. Teleoperation examples support keyboard and camera input.
UnisisRender displays the synchronized scene.

| Capability | Concrete example | What you can inspect or produce |
| --- | --- | --- |
| **Build scenes** | [YAML lab scenes](examples/lab/README.md), [basic physics examples](examples/README.md) | Configure robots, objects and cameras; run supported scenes in Genesis or Newton |
| **Execute tasks** | [Grasping and placement](examples/synthesis/demo/README.md), [agent-generated task](docs/media/readme_demo/agent_task.py) | Inspectable Python manipulation sequences and goal checks |
| **Teleoperate robots** | [Franka keyboard control](examples/teleop/agentic/README.md), [camera and body tracking](examples/teleop/README.md) | Control end-effector position, orientation and gripper; device requirements depend on the example |
| **Collect and replay** | [LeRobot recording starter](examples/basic/record_lerobot_g.py), [task recording and replay](examples/synthesis/README.md) | Save camera observations and actions, and inspect recorded task trajectories |
| **Run policy experiments** | [Native LIBERO → collection → SmolVLA fine-tuning → evaluation](docs/workflows/README.md) | Datasets, model checkpoints and evaluation records; requires the relevant runtimes and models |
| **Observe and debug** | [UnisisRender and scene cameras](docs/rendering.md) | Synchronized rendering and RGB / depth observations |

Scene simulation uses Genesis / Newton; native LIBERO policy experiments use a
separate MuJoCo runtime. The current fine-tuning workflow targets native LIBERO
data; it does not automatically turn arbitrary custom scenes into training tasks.
See the [example index](examples/README.md) and [validation coverage](examples/VALIDATION.md)
for prerequisites and checks actually run.

## “Put the soup can in the basket.”

In this example, a Franka arm picks up a soup can and places it in the basket beside it.

<p align="center"><sub>Genesis vs UnisisRender · same simulation and camera · 4× speed · 28 seconds</sub></p>

[Download the comparison](docs/media/genesis-vs-unisisrender.mp4?raw=true) · [Recording details](docs/media/readme_demo/comparison.md)

A coding agent reads the scene and writes a Python script using existing grasping,
lifting and placement functions. Unisis runs the script in Genesis and checks
whether the can is inside the basket. UnisisRender displays the motion;
the LeRobot recording API can save observations and actions.

[Read the generated task →](docs/media/readme_demo/agent_task.py) ·
[Explore the scene →](examples/lab/franka_0_alphabet_soup_basket.yaml) ·
[Reproduce the demo setup →](docs/media/readme_demo/README.md)

<details>
<summary>How the agent participates</summary>

In this example, the coding agent generates Python code that calls existing manipulation primitives.
Unisis executes that code; the model does not produce an action at every physics step.
You can also author task scripts directly. The video shows the same simulation in
both renderers, with matched cameras and both recordings played at 4× speed.

</details>

## Quickstart

**Recommended: let your coding agent install and verify Unisis with the complete prompt below.**

For manual setup, follow the five-cube example afterward. No robot assets, model weights, or Unity build required.

### Let your coding agent handle setup

Use the complete prompt below to inspect your machine, choose the right dependencies,
and verify the installation.

<details open>
<summary>Complete installation prompt (expanded below, ready to copy)</summary>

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
   If a selected scene needs assets, initialize the assets submodule from
   https://github.com/unisis-lab/unisis-assets.git using the checked-out revision;
   run git submodule sync -- assets before update and fetch its Git LFS files.
   If my goal needs Unity rendering, check for an installed UnisisRenderApp first.
   If absent, follow docs/rendering.md to download the app and Git LFS files from
   https://github.com/unisis-lab/unisis-render-app.git into ../unisis-render-app,
   reusing an existing checkout. Keep connections.yaml beside the app and match
   its host/port to the backend. This is an optional separate app, not a submodule;
   the current build is macOS-only. Report access/platform blockers if unavailable.
5. Verify only the selected features, starting with cheap checks. For the CLI,
   check .venv-workflows/bin/unisis --help, capabilities and the relevant schemas
   and example configs. For an installed native LIBERO runtime, follow the guide's
   reset/render/step check (macOS uses MUJOCO_GL=glfw). For another engine, run its
   documented minimal smoke check. Installing dependencies alone does not prove
   that rendering, a model, or an end-to-end workflow works. Do not download model
   weights or start training unless my selected task requires and authorizes it.
   For Unity rendering, launch the app and check an actual backend connection
   and synchronized scene; downloading the app alone is not a passing check.
6. Use writable caches as needed, without deleting existing caches. Reuse existing
   authentication without requesting or printing secrets. Report concrete platform,
   permission or dependency blockers instead of changing locks to bypass them.
   Finish with installation paths, checks actually run and their results, anything
   still unverified, and the next command for my selected goal.
```

</details>

### Install and run a simulation manually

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

### Record your first dataset (optional)

```bash
uv run python -m examples.basic.record_lerobot_g --cpu --frames 60
```

This headless example writes 60 frames of scene observations and sample actions to
`outputs/test/LerobotDataset`. It verifies the recording pipeline and contains no
robot manipulation demonstrations. See [recording and visualization](docs/getting-started.md#data-recording) for the next step.

### Only need policy experiments?

You can skip the simulation install above. From the repository root, create a
separate, lightweight CLI environment and add only the runtime profiles your
experiment needs:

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
listed at their entrypoints. For Unity rendering, install **UnisisRenderApp** from
[unisis-lab/unisis-render-app](https://github.com/unisis-lab/unisis-render-app)
if absent; see the [download and connection steps](docs/rendering.md#unisisrender--unity).
The optional app stays in a separate checkout (normally `../unisis-render-app`),
not a submodule. The current build is for macOS; public repository access is planned.
Newton entity-attached cameras are not yet supported.
