# unisis
Unisis: A unified platform for embodied intelligence that enables simulation, rendering, synthesis, learning, validation, and deployment.


## Unity Integration

**Requirements:** Your Unity project must be based on the Universal Render Pipeline (URP) to achieve high-quality graphics and better simulation results.

To deploy the code from `unisis/app/unity` to your Unity project, follow these steps:

1. Create an empty GameObject in your scene and attach all scripts from the `simulation` and `visualization` folders to this object.
2. If additional functionality is needed, you can optionally attach the camera controller script from the `camera` folder to your main camera.

## Installation

### Prerequisites

**Important:** Before installing unisis, please follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) to install PyTorch for your specific platform (CPU/GPU, OS, CUDA version, etc.). This ensures you get the correct PyTorch version optimized for your hardware.

### Basic Installation

Install the base requirements:

```bash
pip install -r requirements.txt
```

### Optional: Genesis Backend

If you want to use Genesis as the backend, install the additional dependencies:

```bash
pip install -r requirements-genesis.txt
```

**Note:** The Genesis backend requires additional dependencies. Installing `requirements-genesis.txt` will automatically include all base requirements.

To verify the Genesis installation, you can run:

```bash
python examples/unisis_example_genesis.py
```

## Starting Unisis

To start a scene with Unisis, you can use the following command:

```
python control_franka_with_plugin.py -v --unity-sync --cpu
```

**Note:** Soon, we will provide a command-line interface based on unisis to launch the backend.
