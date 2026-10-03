# unisis
[![Format Check](https://github.com/embosys/unisis/actions/workflows/format-check.yml/badge.svg)](https://github.com/embosys/unisis/actions/workflows/format-check.yml)

Unisis: A unified platform for embodied intelligence that enables simulation, rendering, synthesis, learning, validation, and deployment.

## Installation

### Prerequisites

**Important:** Before installing unisis, please follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) to install PyTorch for your specific platform (CPU/GPU, OS, CUDA version, etc.). This ensures you get the correct PyTorch version optimized for your hardware.

### Basic Installation

Install the base requirements:

```bash
uv sync
```

### Optional: Genesis Backend

If you want to use Genesis as the backend, install the additional dependencies:

```bash
uv sync --extra genesis
```

To verify the Genesis installation, you can run:

```bash
uv run python examples/unisis_example_genesis.py
```

### Data recording

LeRobot 0.6.1 dataset recording and visualization are included in `uv sync`.
Recording writes directly through the official `LeRobotDataset` API; there is
no separate export step.

Run the Python API example:

```bash
uv run python examples/deprecated/record_with_registered_recorder.py
```

For synthesis workflows, use `UnisisBaseEnv.start_dataset_recording()` (see
`examples/synthesis/recorder/record_cube_dataset.py`). The custom recorder,
exporter, and `unisis` CLI have been removed.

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

## Unity Integration

**Requirements:** Your Unity project must be based on the Universal Render Pipeline (URP) to achieve high-quality graphics and better simulation results.

To deploy the code from `unisis/app/unity` to your Unity project, follow these steps:

1. Create an empty GameObject in your scene and attach all scripts from the `simulation` and `visualization` folders to this object.
2. If additional functionality is needed, you can optionally attach the camera controller script from the `camera` folder to your main camera.

## Starting Unisis

To start a scene with Unisis, you can use the following command:

```
!uv run python examples/control_franka_with_plugin.py -v --unity-sync --cpu
```

Use the Python APIs and example scripts to launch simulations.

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
