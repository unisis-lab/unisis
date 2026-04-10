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

### Optioal: Data Record

If you want to use LeRobot data type record, install the additional deps:
```
uv sync --extra record-lerobot
```

And you can use Lerobot Viz to visualize the recorded dataset:
```
python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id user/my_dataset \
  --root outputs/user/my_dataset \
  --episode-index 0 \
  --mode local \
  --num-workers 0 \
  --tolerance-s 10 \
  --display-compressed-images false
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

**Note:** Soon, we will provide a command-line interface based on unisis to launch the backend.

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
