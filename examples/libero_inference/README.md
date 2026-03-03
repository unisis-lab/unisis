# Libero Inference (PI05 / SmolVLA)

Run Libero policy inference in a Genesis simulation environment. Supports **PI05** and **SmolVLA** policies using LeRobot dataset format and preprocessing.

## Requirements

- Python ≥ 3.12
- CUDA (recommended) or MPS (macOS)
- Project dependencies: `torch`, `numpy`, `genesis-world`, `lerobot`; use `lerobot[smolvla]` when running SmolVLA
- `torchcodec<=0.5.0` if on mps. And prepair `ffmpeg <= 7.0`
## Install

From the project root:

```bash
cd /path/to/unisis
uv sync
uv sync --extra train   # when using SmolVLA
```

## Run

From the **project root** (so `lerobot` and other packages resolve correctly):

```bash
cd /path/to/unisis
uv run python examples/libero_inference/inference_pi05.py
```

Or run from `examples/libero_inference` with `PYTHONPATH` set:

```bash
cd examples/libero_inference
PYTHONPATH=../.. uv run python inference_pi05.py
```

## Policies and models

Set `model_id` in `inference_pi05.py` to choose the policy:

| model_id | Policy | Notes |
|----------|--------|--------|
| `lerobot/pi05_libero_finetuned` | PI05 | Default PI05 Libero fine-tuned weights |
| `HuggingFaceVLA/smolvla_libero` | SmolVLA | Requires `lerobot[smolvla]` |

Weights are downloaded from Hugging Face on first run.

## Behavior

- **Environment**: `ENV` in `pi05ENV.py` uses the Genesis backend; the viewer can be enabled or disabled.
- **Data**: Frames or full episodes from the LeRobot dataset `lerobot/libero` are used for preprocessing and action testing.
- **Simulation loop**: Observations (arm/top cameras + robot_state) are turned into policy input; the script runs `policy.select_action` → `postprocess` → `env.step`. It supports both “test with dataset actions” and “closed-loop simulation” modes.
- **Device**: You can set `cuda`, `cpu`, or `mps` in the script (e.g. around line 50).

## Output

- The console prints predicted actions, end-effector position, etc., every step or every N steps.
- If recording is enabled, a video is saved to `./video.mp4` in the current working directory when the run finishes.

## Files

| File | Description |
|------|-------------|
| `inference_pi05.py` | Main entry: load policy and dataset, preprocessing, inference, and simulation loop |
| `pi05ENV.py` | Genesis env wrapper (scene, cameras, robot state, `step`/`reset`) |
