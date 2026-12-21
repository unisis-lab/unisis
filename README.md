<h1 align="center">Unisis</h1>

<p align="center"><b>AI Agent for Embodied Intelligence that Enables Simulation, Rendering, Synthesis, Learning, Validation, and Deployment</b></p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://arxiv.org/abs/2612.34431">Paper (arXiv)</a> · <a href="#system-architecture">Architecture</a> · <a href="#installation">Installation</a> · <a href="#quickstart">Quickstart</a> · <a href="#core-capabilities">Capabilities</a> · <a href="#cli-and-agent-tooling">CLI &amp; Skills</a> · <a href="#documentation">Docs</a></p>

---

**Unisis** is a robotics platform for coding agents and engineers. Use its Python API, JSON CLI, and five [repository skills](skills/README.md) to build scenes, simulate robots, validate tasks, and evaluate policies.

Unisis supports MuJoCo (included by default), Newton (optional via `--extra newton`), and Genesis (included by default) behind a shared API. Sensor support, controllers, and contact dynamics vary across engines. Native LIBERO tasks and policy workers run in separate environments.

---

## System Architecture

[![Unisis System Architecture](docs/media/unisis-architecture-full.svg)](docs/media/unisis-architecture-full.svg)

- **(a) Scene construction** starts with a local catalog of robots and objects. The scene workflow checks YAML and asset paths, tests stability on a selected engine, and reports failures for repair. Finalization verifies the recorded evidence.
- **(b) Simulation and rendering** use the `Unisis` API for scene setup, physics stepping, and sensor reads. The optional UnisisRender application displays the same simulation state in Unity.
- **(c) Learning workflows** use native LIBERO for collection and evaluation. The task worker exchanges observations and actions with an inference worker over gRPC. The SmolVLA trainer reads the recorded dataset and exports a checkpoint for evaluation.

---

## Installation

**Prerequisites**: Python 3.12 or 3.13, [`uv`](https://docs.astral.sh/uv/getting-started/installation/), `git`, and `git lfs`. Choose **Option A** or **Option B**:

### Option A: Install with an AI Agent

Paste the following prompt into your coding agent to set up and verify Unisis via [`unisis-setup`](skills/unisis-setup/SKILL.md):

```text
Clone https://github.com/unisis-lab/unisis.git (skip if already in a checkout),
then read AGENTS.md, skills/unisis-setup/SKILL.md, and docs/getting-started.md:
1. Sync the default root .venv with uv.
2. Initialize the assets submodule and pull Git LFS files.
3. Check environment readiness with `uv run unisis doctor`.
Ask before installing optional extras (`newton`) or isolated `profiles/<name>`.
```

### Option B: Manual Setup

```bash
# 1. Clone repository and install default simulation environment
git clone https://github.com/unisis-lab/unisis.git
cd unisis
uv sync --locked

# 2. Initialize robot and scene assets (Git LFS)
git lfs install
git submodule sync -- assets
git submodule update --init --recursive assets
git -C assets lfs pull

# 3. Check backends, assets, and profile environments
uv run unisis doctor
```

### Environment Isolation

| Environment | Sync Command | Scope |
| --- | --- | --- |
| Root `.venv` | `uv sync --locked` | MuJoCo, Genesis, LeRobot, synthesis, validation, teleop |
| Root `.venv` + Newton | `uv sync --locked --inexact --extra newton` | Adds Newton, Warp, and USD support |
| Workflow CLI (`.venv-workflows`) | `UV_PROJECT_ENVIRONMENT=.venv-workflows uv sync --locked --no-default-groups --extra rpc` | Lightweight CLI validation, gRPC client, and profile subprocess launcher |
| Isolated Profiles (`profiles/<name>`) | `uv sync --locked --project profiles/<name>` | `libero`, `lerobot-training`, `smolvla`, `xvla`, `pi05`, `lerobot-async` |

> [!NOTE]
> Use `uv sync --locked --inexact` when updating a root `.venv` so installed optional extras are preserved. Do not export `UV_PROJECT_ENVIRONMENT` globally when running isolated profiles. `profiles/microduck` is a standalone macOS Apple Silicon (Python 3.12) pinned Genesis 1.2.2 example rather than a general workflow profile.

---

## Quickstart

### 1. Multi-Backend Simulation & Manipulation

```bash
# Interactive IK. Close the viewer to exit. Use -b m for MuJoCo or -b n after installing Newton.
uv run python -m examples.robot.franka.ik -b g --cpu -v --steps 0

# Franka / SO-101 pick-and-place
uv run python -m examples.robot.franka.pick_place_cube -b g -v --keep-open
uv run python -m examples.robot.so101.pick_place_cube -b g -v --keep-open
```

### 2. Scene Validation & Task Synthesis

```bash
# Check scene YAML syntax and referenced asset paths
uv run unisis scene validate examples/lab/franka_0_cube.yaml

# Run static checks and a 60-step MuJoCo physics stability check
uv run unisis scene check examples/validation/lift_safety_bundle.yaml --backend mujoco --steps 60 --output outputs/scene-check

# Load a YAML scene and step physics
uv run python -m examples.synthesis.scene_yaml.load_scene_yaml --scene-yaml examples/lab/franka_0_cube.yaml --steps 20

# Scripted Genesis pick-and-place loop with Unity sync enabled. Stop with Ctrl+C.
uv run python -m examples.synthesis.demo.franka_alphabet_soup_basket_demo
```

### 3. LeRobot Dataset Recording & Rerun Visualization

```bash
# Record 60 frames of front-camera RGB, joint states, and targets at 20 Hz. Use a new output path.
uv run python -m examples.datasets.lerobot_franka record -b g --frames 60 --output outputs/readme-franka

# Replay recorded targets in simulation
uv run python -m examples.datasets.lerobot_franka replay -b g --output outputs/readme-franka

# Inspect recorded dataset in Rerun
uv run unisis viz --dataset outputs/readme-franka/local/franka_motion --episode 0
```

### 4. Isolated Policy Collection, Fine-Tuning & Evaluation

The examples below use SmolVLA. The sample collection config keeps successful episodes only. Continue to training after at least one success. The training config runs two steps to check the workflow. Use fresh run directories and keep the dataset path in [the training config](examples/workflows/train-native-finetune.json) consistent with the collection directory.

```bash
# Prepare isolated runtime profiles
uv sync --locked --project profiles/libero
uv sync --locked --project profiles/smolvla
uv sync --locked --project profiles/lerobot-training

# Inspect capabilities and check configuration readiness before running
uv run unisis capabilities
uv run unisis validate --kind eval --config examples/workflows/eval-libero-smolvla.json --preflight --runtime libero

# Collect native LIBERO episodes and fine-tune SmolVLA.
uv run unisis collect --runtime libero --config examples/workflows/collect-native-policy.json --run-dir outputs/native-collection
uv run unisis train --runtime lerobot-training --config examples/workflows/train-native-finetune.json --run-dir outputs/native-finetune

# Replace the base policy in the evaluation config with the exported checkpoint.
uv run unisis eval --runtime libero --config examples/workflows/eval-libero-smolvla.json \
  --set "policy=$(cat outputs/native-finetune/policy-spec.json)" \
  --set policy.runtime=smolvla --run-dir outputs/libero-eval

# In another terminal, inspect a training run or request cancellation.
uv run unisis run status outputs/native-finetune
uv run unisis run events outputs/native-finetune --tail 20
# uv run unisis run stop outputs/native-finetune
```

---

## Core Capabilities

### 1. Simulation

Examples that support backend selection use `-b m` for MuJoCo, `-b n` for Newton, and `-b g` for Genesis. Check the table before switching engines.

| Capability | MuJoCo (`-b m`) | Newton (`-b n`) | Genesis (`-b g`) | Notes |
| --- | :---: | :---: | :---: | --- |
| **Franka / SO-101 Pick-and-Place** | Supported | Supported | Supported | Grasp, lift, transport, and release verification |
| **Cartesian IK & Joint Control** | Supported | Supported | Supported | Unified joint-position, velocity, and force interfaces |
| **Newton `SolverSteel` Articulated Solver** | — | Supported | — | Enable with `--newton-solver steel` |
| **Scene checks and task validation** | Supported | Supported | Supported | Reset-time dynamic pose randomization in validation is limited to MuJoCo and Genesis |
| **3-Layer Action Planning** | Unsupported | Unsupported | Supported | `TaskAgentRunner` task, subtask, and primitive loop |
| **Fixed Multi-View RGB Cameras** | Supported | Supported | Supported | Synchronized multi-camera capture |
| **Wrist Camera & Tactile Sensing** | Unsupported | Unsupported | Supported | Wrist RGB and contact-depth maps |
| **LeRobot Dataset Recording** | Supported | Supported | Supported | Synchronized multi-view RGB, states, and actions |

This headless example records a falling cube’s position in LeRobot format under `outputs/local/demo`. There is no controller, so the action is a zero placeholder. For real joint targets and RGB frames, use the Franka recording example above.

```python
from unisis import Unisis

sim = Unisis(backend="mujoco", service=None)
sim.initialize()
sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
cube = sim.add_entity({"type": "box", "size": [0.1, 0.1, 0.1], "position": [0.4, 0.0, 0.3]})
sim.create_scene(show_viewer=False, auto_build=False)
try:
    sim.register_recorder(
        repo_id="local/demo", output_dir="outputs", task="Drop a cube", fps=30,
        observation_state_provider=lambda: cube.get_pos(),
    )
    sim.build_scene()
    sim.start_recording_episode()
    for _ in range(200):
        sim.set_recorder_action([0.0])
        sim.step()
    print(sim.stop_recording_episode())
    print(sim.finalize_recorder())
finally:
    sim.close_scene()
```

### 2. Rendering

The optional Unity application [UnisisRender](https://github.com/unisis-lab/unisis-render) receives pose updates over TCP (default port `9888`) and fetches meshes and textures over HTTP (`9889`). It handles lighting, camera navigation, and RGB capture separately from the physics engine.

[![Franka scene rendered in UnisisRender](docs/media/franka-unisis-render.jpg)](docs/media/franka-unisis-render.jpg)

### 3. Synthesis

Scene authoring and motion planning have separate entry points. `ValidationScenarioAgent` generates and checks `unisis.validation/v1` scene YAML from task prompts, and `TaskAgentRunner` breaks manipulation instructions down across three closed-loop layers. All underlying motion primitives share a single `PrimitiveSpec` registry for prompt signatures, CLI inspection (`uv run unisis primitives`), and argument checks.

| Stage / Layer | Module | Responsibility |
| --- | --- | --- |
| **Scene Authoring** | `unisis.validation.agent` | Two-round LLM generation of task plans and scene YAML with schema, asset, and deduplication checks |
| **`TaskLayer`** | `unisis.synthesis.agent` | Splits high-level instructions into ordered subgoals and tracks stage progress |
| **`SubtaskLayer`** | `unisis.synthesis.agent` | Plans primitive sequences per subgoal and replans failed subtasks within retry limits |
| **`PrimitiveLayer`** | `unisis.synthesis.agent` | Executes 8 typed primitives for grasping, placement, relative motion, and gripper control with preview and VLM refinement |

### 4. Learning

The Franka recorder writes LeRobot datasets for inspection in Rerun. Native LIBERO collection also stores provenance in `meta/workflows.json`, which the fine-tuning workflow checks. [Separate transfer examples](examples/policies/README.md) run π₀.₅ on Newton and Genesis with engine-specific controllers.

| Workflow Profile | Protocol & Stack | Primary Scope |
| --- | --- | --- |
| **`profiles/libero`** | `unisis.policy.v1` gRPC · MuJoCo | Native LIBERO rollout collection (`unisis collect`) and closed-loop evaluation (`unisis eval`) |
| **`profiles/lerobot-training`** | LeRobot Trainer | SmolVLA fine-tuning (`unisis train`) with dataset source checks and `policy-spec.json` export |
| **`profiles/smolvla` · `xvla` · `pi05`** | `unisis.policy.v1` gRPC · PyTorch | Isolated `SmolVLA`, `X-VLA`, and `π0.5` inference workers |

[![LeRobot dataset inspected in Rerun](docs/media/franka-dataset-preview.png)](docs/media/franka-dataset-preview.png)

### 5. Validation

`ValidationEngine` evaluates task rules during simulation or from recorded signals. In the separate LIBERO workflow, `unisis eval` writes `run.json`, `events.jsonl`, and `evaluation.json`. A timeout counts as a completed trial and an unsuccessful task.

Task excerpt from [lift_safety_bundle.yaml](examples/validation/lift_safety_bundle.yaml). Use the complete file for scene checks.

```yaml
task:
  name: lift_container_safely
  description: "Lift cup_target vertically off the table to at least 0.24 m without exceeding a 25 deg tilt limit."
  tracked_entity_id: cup_target
  ontology_tags: [tilt, drop]
  signals:
    lift_h: object.height
    tilt_deg: object.tilt_deg
  stages:
    - name: stable_lift
      when: "lift_h: >= 0.24 for 10 steps"
  success:
    stage.reached: stable_lift
  safety:
    fail_if:
      - "tilt_deg: > 25.0 for 5 steps"
    warn_if:
      - "tilt_deg: > 10.0 for 3 steps"
  termination:
    max_steps: 200
    stop_on_unsafe: true
    success_hold_steps: 10
```

### 6. Deployment

`unisis.policies` provides remote inference bridges. `unisis.teleop` defines discrete decisions and device interfaces. The SO-101 examples require an explicit local port or remote endpoint for hardware commands. The local Feetech driver checks calibration and reads joint positions before enabling torque. Mock motor-bus tests cover local driver behavior. Physical closed-loop control remains unverified.

| Mode | Module | Scope |
| --- | --- | --- |
| **Remote Policy Serving** | `unisis.policies` | `unisis.json_policy` JSON-over-gRPC policy server (such as SmolVLA) and a separate, protocol-incompatible `profiles/lerobot-async` client |
| **Decision Model Backends** | `unisis.teleop.contracts` | Unified `DecisionBackend` for local `laya-mlx`, OpenAI-compatible chat models, and HTTP decision services |
| **SO-101 Sim2Real & Mirroring** | `unisis.teleop.devices` | Local USB Feetech follower control, remote Sim2Real bridge, and read-only live state mirroring from a real arm |
| **Teleoperation & Retargeting** | `unisis.teleop.retarget` | RealSense and MediaPipe vision tracking, AnyTeleop dexterous retargeting, and multi-backend keyboard control |

---

## CLI and Agent Tooling

The CLI returns structured results for inspection and workflow commands. Configuration errors include a code and stage. Workflow commands accept stdin (`--config -`) and dotted overrides (`--set key=value`) so agents can adjust a run without modifying tracked configuration files.

| Interface | Purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Module boundaries, environment rules, and verification commands |
| [`skills/`](skills/README.md) | Domain skills: [`unisis-setup`](skills/unisis-setup/SKILL.md), [`unisis-scene`](skills/unisis-scene/SKILL.md), [`unisis-simulation`](skills/unisis-simulation/SKILL.md), [`unisis-synthesis`](skills/unisis-synthesis/SKILL.md), [`unisis-workflows`](skills/unisis-workflows/SKILL.md) |
| `unisis capabilities` | Lists backend installation status, manipulation primitives, and runtime profiles |
| `unisis doctor` | Checks backends, Git LFS assets, profile environments, and LLM config |
| `unisis primitives` | Exports `PrimitiveSpec` parameter schemas and engine constraints |
| `unisis scene validate` | Checks `unisis.validation/v1` YAML syntax and asset paths |
| `unisis scene catalog` | Lists built-in robot presets and local scene object assets |
| `unisis scene check` | Runs static checks, a stability test on the selected backend, and camera capture |
| `unisis scene build\|respond\|repair\|finalize\|status` | Generate, check, and repair scenes in `api` or `agent` mode, then verify evidence before export |
| `unisis validate --preflight` | Checks workflow config, profile `.venv`, dataset source metadata, and `run-dir` before starting a run |
| `unisis collect\|train\|eval` | Runs dataset collection, policy fine-tuning, or benchmark evaluation in an isolated profile |
| `unisis viz` | Opens or exports a local LeRobot dataset episode in Rerun |
| `unisis run status\|events\|stop` | Queries run status, tails `events.jsonl`, or stops a running job |

---

## Documentation

| Topic | Reference |
| --- | --- |
| **Installation & Data Recording** | [docs/getting-started.md](docs/getting-started.md) |
| **Examples Index** | [examples/README.md](examples/README.md) · [examples/advanced.md](examples/advanced.md) |
| **UnisisRender & Camera Setup** | [docs/rendering.md](docs/rendering.md) |
| **Workflow Profiles & Policy Transfer** | [docs/workflows/README.md](docs/workflows/README.md) · [examples/policies/README.md](examples/policies/README.md) |
| **Validation YAML Specification** | [unisis/validation/README.md](unisis/validation/README.md) |
| **Teleoperation & SO-101 Sim2Real** | [unisis/teleop/README.md](unisis/teleop/README.md) · [examples/teleop/README.md](examples/teleop/README.md) |
| **Agent Guidelines & Skills** | [`AGENTS.md`](AGENTS.md) · [skills/README.md](skills/README.md) |
| **Development & Testing** | [docs/development.md](docs/development.md) |

## Citation

**Paper** · [arXiv:2612.34431](https://arxiv.org/abs/2612.34431)

```bibtex
@misc{lai2026unisis,
  title         = {{Unisis}: AI Agent for Embodied Intelligence that Enables Simulation, Rendering, Synthesis, Learning, Validation, and Deployment},
  author        = {Lai, Yongzheng and Wang, Tao and Liu, Kaiyuan and Zhang, Hengyu and Dong, Daoguo},
  year          = {2026},
  eprint        = {2612.34431},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.34431}
}
```

**Software**

```bibtex
@software{unisis,
  author    = {{unisis-lab}},
  title     = {Unisis: AI Agent for Embodied Intelligence that Enables Simulation, Rendering, Synthesis, Learning, Validation, and Deployment},
  publisher = {GitHub},
  url       = {https://github.com/unisis-lab/unisis}
}
```
