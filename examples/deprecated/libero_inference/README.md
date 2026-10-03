# Libero Inference (PI05 / SmolVLA)

Run Libero policy inference in a Genesis simulation environment. Supports **PI05** and **SmolVLA** policies using LeRobot dataset format and preprocessing.

## Requirements

- Python = 3.10
- CUDA (recommended) or MPS (macOS)
- Project dependencies: `torch`, `numpy`, `genesis-world`, `lerobot`; use `lerobot[smolvla]` when running SmolVLA, use `lerobot[pi]` when running pi0.5
- `torchcodec<=0.5.0` if on MPS. Install `ffmpeg <= 7.0`.
- Special transformers build: `pip install "transformers@git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"`
- **Libero asset path**: Set `LIBERO_ASSET_ROOT` at the top of `inference_pi05.py` to your local Libero asset directory (scenes, models, etc. for Genesis).
## Install

From the project root:

```bash
cd /path/to/unisis
uv sync
uv pip install 'lerobot[smolvla]>=0.6.1'   # in the inference environment
```

## Run

From the **project root** (so `lerobot` and other packages resolve correctly):

```bash
cd /path/to/unisis/examples/libero_inference/
python inference_pi05.py
```

Optional: compare env observations with dataset observations (see `verify_obs.py` in **Files**):

```bash
python verify_obs.py
```

## Policies and models

Set `model_id` in `inference_pi05.py` to choose the policy:

| model_id | Policy | Notes |
|----------|--------|--------|
| `lerobot/pi05_libero_finetuned` | PI05 | Default PI05 Libero fine-tuned weights |
| `HuggingFaceVLA/smolvla_libero` | SmolVLA | Requires `lerobot[smolvla]` |

Weights are downloaded from Hugging Face on first run.

## Behavior and configuration

- **test_with_dataset** (in `inference_pi05.py`): When `True`, replays dataset frames and runs policy inference per frame (“test with dataset actions”). When `False`, runs closed-loop simulation where the policy drives the env from current observations.
- **Environment**: `ENV` in `pi05ENV.py` uses the Genesis backend; enable/disable the viewer with `show_viewer`. Supports `image_resolution`, `dt`, and `LIBERO_ASSET_ROOT`.
- **Observations and preprocessing**: The env provides arm and top cameras plus `robot_state`. These go through `preprocess_observation` and `LiberoProcessorStep` (8-dim state for PI05). Genesis renders upright; the script flips images after LiberoProcessorStep so policy input matches the training dataset orientation.
- **Action scale**: If postprocess output does not match pi05ENV’s expected delta (in meters), adjust `ACTION_SCALE` in the script (default `0.01`).
- **Device**: The script picks `cuda` or `mps` from `torch.cuda.is_available()`; change as needed.

## Output

- The console prints predicted actions, end-effector pose, etc., every step or every N steps.
- When recording is on, three videos (main / top / arm) are written in the current working directory:
  - Closed-loop: `./inference_{model_name}_main.mp4`, `_top.mp4`, `_arm.mp4`
  - Dataset test mode: `./inference_dataset_main.mp4`, `inference_dataset_top.mp4`, `inference_dataset_arm.mp4`

## Files

| File | Description |
|------|-------------|
| `inference_pi05.py` | Main entry: load policy and dataset, preprocessing, inference, and simulation loop (dataset-test and closed-loop modes) |
| `pi05ENV.py` | Genesis env wrapper (scene, cameras, robot state, `step`/`reset`) |
| `verify_obs.py` | Diagnostic script: compare pi05ENV observations with `lerobot/libero` dataset (image/image2, state, preprocessing); writes outputs under `./verify_data/` |
| `lerobot.yaml` | Optional Conda env reference (genesis-world, lerobot, etc.) |
