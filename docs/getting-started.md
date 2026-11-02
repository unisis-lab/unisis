# Installation and data recording

[Back to README](../README.md)

Run commands from the repository root. Python 3.12+ and uv are required.
The default `uv sync` installs the simulation group, including Genesis and LeRobot;
it is not a CLI-only install. Select PyTorch for your OS and CPU/GPU using the
[official installation guide](https://pytorch.org/get-started/locally/) when your
machine needs a specific accelerator build.

## Choose an environment

| Goal | Install |
| --- | --- |
| Genesis simulation and LeRobot recording | `uv sync` |
| Add Newton | `uv sync --extra newton` |
| Development tools | `uv sync --extra dev` |
| CLI only, in a separate environment | `UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups` |
| Native LIBERO evaluation, collection or fine-tuning | Follow the [isolated workflow profiles](workflows/README.md) |

Install only the extras needed for your task. Model weights, hardware and renderer
builds are separate prerequisites where an example requires them.

## Scene assets

The primitive quickstart needs no robot assets. For examples that reference the
`assets/` submodule from [unisis-lab/unisis-assets](https://github.com/unisis-lab/unisis-assets),
install Git LFS before fetching those resources:

```bash
git lfs install
git submodule sync -- assets
git submodule update --init --recursive assets
git -C assets lfs pull
```

Consult the [example index](../examples/README.md) for model and device requirements.

## Optional UnisisRenderApp

If your task needs Unity rendering and UnisisRenderApp is not installed, obtain
it from [unisis-lab/unisis-render-app](https://github.com/unisis-lab/unisis-render-app),
normally checked out at `../unisis-render-app`. Follow the
[download, launch and connection steps](rendering.md#unisisrender--unity).
It is a separate optional application, not a submodule or a Python dependency.
The current bundle supports macOS; repository public access is planned.
Headless simulation and physics-engine viewers do not require this app.

## Data recording

LeRobot 0.6.1 dataset recording and visualization are included in `uv sync`.
Recording writes directly through the official `LeRobotDataset` API; there is
no separate export step.

Run the Python API example:

```bash
uv run python examples/basic/record_lerobot_g.py
```

For synthesis workflows, use `UnisisBaseEnv.start_dataset_recording()` (see
[the synthesis recorder](../examples/synthesis/recorder/record_cube_dataset.py)). The custom recorder,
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

