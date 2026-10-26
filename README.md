# unisis
[![Format Check](https://github.com/embosys/unisis/actions/workflows/format-check.yml/badge.svg)](https://github.com/embosys/unisis/actions/workflows/format-check.yml)

Unisis: A unified platform for embodied intelligence that enables simulation, rendering, synthesis, learning, validation, and deployment.

## Install with an AI agent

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

## Installation

### Prerequisites

**For the simulation environment:** Before installing the simulation dependencies, please follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) to install PyTorch for your specific platform (CPU/GPU, OS, CUDA version, etc.). This ensures you get the correct PyTorch version optimized for your hardware.

### Basic Installation

Install the base requirements:

```bash
uv sync
```

### Genesis Backend

Genesis is included in the default dependencies:

```bash
uv sync
```

To verify the Genesis installation, you can run:

```bash
uv run python -m examples.basic.record_lerobot_g --cpu
```

### Newton scene cameras

Install Newton with `uv sync --extra newton`. Scene cameras render headlessly
through Newton 1.6's
[SensorTiledCamera](https://newton-physics.github.io/newton/1.6.0/api/_generated/newton.sensors.SensorTiledCamera.html),
on the simulation device, without an OpenGL viewer or Unity:

```python
from unisis import Unisis
from unisis.engine.config import Device

sim = Unisis(backend="newton", device=Device.CPU, service=None)
sim.initialize()
sim.add_entity({"id": "box", "type": "box", "size": [0.5, 0.5, 0.5],
                "position": [0, 0, 0.5]})
sim.create_scene(auto_build=False, show_viewer=False, enable_unity_sync=False)
try:
    camera = sim.add_scene_camera({
        "pos": [0, -3, 1], "lookat": [0, 0, 0.5], "up": [0, 0, 1],
        "res": [320, 240], "fov": 60, "near": 0.05, "far": 100,
        "output": ["rgb", "depth"],
    })
    sim.build_scene()
    sim.step()
    frame = sim.get_sensor_output(camera)
finally:
    sim.close_scene()
```

Register cameras before `build_scene()`. `res` is `[width, height]`; `fov` is
the vertical field of view in degrees. Frames contain NumPy RGB `uint8`
arrays shaped `(height, width, 3)` and optional `float32` depth arrays shaped
`(height, width)`. Depth is distance along the camera's forward axis in meters;
background and far-clipped pixels have depth `far` and black RGB. Omitting
`depth` from `output` returns `depth=None`. Frames reflect the current state,
including after reset. The first read initializes the renderer and may compile
Warp kernels. As with Genesis, `GUI=True` displays RGB and requested depth
previews on each frame read when a display is available, independently of
`show_viewer`. Scene closure releases the camera buffers and preview windows.
`debug=True` labels the preview; Newton uses the same renderer for all cameras.
Entity-attached Newton cameras remain unsupported.

### Mesh colors and textures

Mesh assets retain authored base colors and textures without backend-specific
material-grouping options in the scene YAML. Use the declared Genesis 1.4.3
dependency: older Genesis versions can collapse distinct GLB materials into the
first material. The adapter preserves Genesis's source-node collision grouping;
explicit grouping options still take precedence.

Newton scene cameras enable imported textures. Textured meshes with no authored
base-color factor use neutral white, and RGB textures receive an opaque alpha
channel required by the Newton camera. Existing RGBA textures and base-color
factors are preserved. `surface_color: [r, g, b]` explicitly replaces a mesh's
imported colors and textures on both backends. Lighting and shading can differ
between renderers; these rules preserve asset color inputs, not identical pixels.

### Data recording

LeRobot 0.6.1 dataset recording and visualization are included in `uv sync`.
Recording writes directly through the official `LeRobotDataset` API; there is
no separate export step.

Run the Python API example:

```bash
uv run python examples/basic/record_lerobot_g.py
```

For synthesis workflows, use `UnisisBaseEnv.start_dataset_recording()` (see
`examples/synthesis/recorder/record_cube_dataset.py`). The custom recorder,
exporter, and legacy recording CLI have been removed. The `unisis` command now
provides experiment workflows; it does not replace the recording Python APIs.

To visualize a recorded dataset:

```bash
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id test/LerobotDataset \
  --root outputs/test/LerobotDataset \
  --episode-index 0 \
  --mode local \
  --num-workers 0
```

Model-specific dependencies are installed only when running that model. For
SmolVLA training:

```bash
uv run --extra train --with 'lerobot[smolvla]>=0.6.1' python examples/synthesis/train/train_smolvla_lerobot.py --help
```

### All extras
```bash
CFLAGS="-fno-define-target-os-macros" uv sync --all-extras
```

## Experiment workflows

`unisis.workflows` provides native LIBERO evaluation, policy rollout collection,
SmolVLA checkpoint fine-tuning, and isolated policy workers. After the lightweight
installation above, run `.venv-workflows/bin/unisis --help` and see
[the workflow guide](docs/workflows/README.md) for profiles,
examples, data contracts and current limits. Default `uv sync` still installs
the simulation dependencies; `uv sync --no-default-groups` installs only the
lightweight core. Wheel installs also use the lightweight core.

## Unity Integration

**Requirements:** Your Unity project must be based on the Universal Render Pipeline (URP) to achieve high-quality graphics and better simulation results.

To deploy the code from `unisis/app/unity` to your Unity project, follow these steps:

1. Create an empty GameObject in your scene and attach all scripts from the `simulation` and `visualization` folders to this object.
2. If additional functionality is needed, you can optionally attach the camera controller script from the `camera` folder to your main camera.

## Starting Unisis

To start a scene with Unisis, you can use the following command:

```
uv run python examples/robot/h1_walk_g.py -b g -c -v
```

Use the Python APIs and example scripts to launch simulations. See the
[example index](examples/README.md) for the maintained entrypoints.

## Development
Always run a formatter on your code before committing.
```bash
# import sort
uv run ruff check --select I --fix .

# code format
uv run ruff format
```

To run the formatter automatically before each commit, you can configure a git `pre-commit` hook:

```bash
uv sync --extra dev
cat > .git/hooks/pre-commit <<'EOF'
#!/bin/sh
set -e

echo "Running ruff format..."
uv run ruff check --select I --fix .
uv run ruff format
git add -A
EOF
chmod +x .git/hooks/pre-commit
```

## protobuf & gRPC
```bash
uv run python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. unisis/transport/services.proto
```
