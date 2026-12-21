# Installation and data recording

[Back to README](../README.md)

Run commands from the repository root. Make sure `python` (3.12 or 3.13), `uv`,
`git`, and `git lfs` are installed.
The default installation includes Genesis, MuJoCo, and LeRobot. Choose an
environment below if you need Newton, development tools, or a separate workflow.
For accelerator-specific PyTorch builds, see the
[PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Choose an environment

| Goal | Install |
| --- | --- |
| Genesis, MuJoCo, and LeRobot recording | `uv sync` |
| Add Newton | `uv sync --extra newton` |
| Development tools | `uv sync --extra dev` |
| CLI only, in a separate environment | `UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups` |
| LIBERO evaluation, collection or fine-tuning | [Workflow profiles](workflows/README.md) |

Model weights and hardware requirements are listed with each
[example](../examples/README.md). For agent-assisted installation, use the
[setup skill](../skills/unisis-setup/SKILL.md).

## Scene assets

Robot examples use the `assets/` submodule from
[unisis-lab/unisis-assets](https://github.com/unisis-lab/unisis-assets).
Download the assets, including their large files, before running these examples:

```bash
git lfs install
git submodule sync -- assets
git submodule update --init --recursive assets
git -C assets lfs pull
```

## Optional UnisisRender

[UnisisRender](https://github.com/unisis-lab/unisis-render) is a separate
application for rendering and interactive control. You can run headless
simulations or use the physics backend's native viewer without it. To connect
UnisisRender, follow the [rendering guide](rendering.md#unisisrender).

## Data recording

Record camera frames and actions through the official LeRobot library:

```bash
uv run python -m examples.basic.record_lerobot -b g --cpu --frames 60
```

The dataset is saved to `outputs/test/LerobotDataset`. View episode 0 with:

```bash
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id test/LerobotDataset \
  --root outputs/test/LerobotDataset \
  --episode-index 0 \
  --mode local \
  --num-workers 0
```

For robot recordings, see the [Franka dataset example](../examples/datasets/)
and [synthesis recorder](../examples/synthesis/recorder/record_cube_dataset.py).

When configuring your own recorder, keep `record_hz` equal to the dataset's
`fps`; it uses that value by default. State and action vectors must contain only
finite values. Camera frames must be RGB arrays with dtype `uint8` and shape
`(height, width, 3)`. To resume a recording, use the same FPS and feature definitions.

For training and evaluation, see the [workflow guide](workflows/README.md).
