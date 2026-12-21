---
name: unisis-simulation
description: Run and diagnose Unisis simulations, integrate or select Newton solvers, preview scenes, and verify simulated teleoperation (including DecisionBackend AI teleop) or LeRobot recording. Exclude isolated native LIBERO CLI workflows (unisis-workflows), installation (unisis-setup), and task-synthesis agent internals (unisis-synthesis).
---

# Unisis simulation

## Expected result

Simulation success is the requested physical behavior supported by measured state
and, when relevant, rendered output. Scene loading, physics stepping, viewer
startup, camera output, and task completion are separate outcomes. A successful
process exit or a completed action budget does not establish manipulation success.
User acceptance criteria define success; absent criteria do not justify an
invented threshold or a visual substitute for physical behavior.

## Runtime boundaries

The [example index](../../examples/README.md) documents entrypoints and commands.
Examples run as modules from the repository root using the simulation environment.
`uv run` can synchronize dependencies; direct environment Python preserves an
already suitable installation.

- Common basic and robot examples support Genesis (`-b g`), Newton (`-b n`), and
  MuJoCo (`-b m`), but flags are entrypoint-specific.
- Synthesis examples default to Genesis through `UnisisBaseEnv`.
  `examples.policies.pi05_newton` explicitly selects Newton/Steel and its policy
  camera/controller configuration. `load_scene_yaml` uses CPU and a viewer with
  no backend or headless flag.
- Agentic keyboard teleoperation needs the Genesis viewer; `run_ai_teleop`
  supports bounded headless execution.
- Native LIBERO uses isolated profiles. LIBERO-named YAML/synthesis scenes are
  not native benchmark evaluations.

`--no-client` disables UnisisRender synchronization, not physics or the backend
viewer. A headless result does not verify either viewer. Many demos otherwise run
until interrupted, so an unbounded default is unsuitable as a smoke-check limit.
Newton solver constraints and comparison evidence are in
[solver compatibility](references/newton-solvers.md).

### Entrypoint and flag matrix

| Task | Module (`python -m ...`) | Key flags / preflight |
| --- | --- | --- |
| Pick-and-place | `examples.robot.franka.pick_place_cube` | `-b g\|m\|n`, `-v`, `--slow`, `--keep-open`, `--iterations N`, `--output` |
| IK tracking | `examples.robot.franka.ik` | `-b g\|m\|n`, `--newton-solver auto\|xpbd\|mujoco\|steel`, `-v`, `-c` / `--gpu`, `--steps N`, `--client` / `--no-client`, `--screenshot` |
| Scene YAML validation & preview | `unisis.cli scene validate <yaml>` then `examples.synthesis.scene_yaml.load_scene_yaml` | `--scene-yaml <path>`, `--steps N`, `--add-ground` |
| AI / HTTP teleop | `examples.teleop.agentic.run_ai_teleop`, `examples.teleop.agentic.evaluate_models` | `run_ai_teleop`: `--backend laya\|llm\|decision\|combined`, `--llm-profile`, `--decision-endpoint`, `--task`, `--headless`; `evaluate_models`: `--output`, `--profile`, `--decision-endpoint`, `--repeats`, `--tasks` |
| LeRobot recording | `examples.datasets.lerobot_franka record` | `-b g\|m\|n --frames N --output <dir>` |

## Scene, rendering, and device experience

Relative YAML asset paths depend on the scene location. Robot assets can require
both the pinned submodule and LFS files; primitive scenes need neither.
UnisisRender is a separate app whose effective connection must match the Python
service. Backend listening, client connection, synchronized motion, and returned
camera frames are independent evidence; see
[renderer evidence](references/renderer-checks.md).

Video recording normally uses the physics camera. `record_unity_video --unity-rgb`
requires UnisisRender and is incompatible with `--no-client`.
RealSense UDP examples rely on an external tracker; `anyteleop` hosts its tracker
in process. Some SO101 examples drive real followers, so simulation-only scope
requires a matching device/output mode. The
[teleop notes](../../unisis/teleop/README.md) describe these device contracts.

## HTTP decision backend experience

[HTTP decision backends](../../examples/teleop/README.md#http-model-decisions)
select discrete actions rather than PI05 continuous policies. Chat Completions
returns action JSON; System One returns typed choices and probabilities. A model
name containing “decision” does not establish its API. System One accepts a
`model` field without using it for routing. Model-specific chat options belong in
named profiles rather than model-ID branches.

Both backends share measured TCP, world units, allowed actions, and execution
feedback. `--backend combined` supplies a chat-planned subtask to System One and
traces both stages. Composition is not inherently more effective: a planner's
explanation can mark a stage complete while its actual selector instruction still
names the old stage. HTTP decoding and measured motion are separate outcomes.

[Paired task comparisons](../../examples/teleop/README.md#paired-task-evaluation)
are meaningful with fixed prompts, task criteria, source/configuration, action
budgets, and retained failures. Final coordinates cannot erase stage-order
violations or restarts after completion. A return-to-start task has identical
initial/final observations; current-frame-only and history-bearing backends have
different information. Results therefore describe complete backends.

Latency separates model/network wait, controller time, physics stepping, and
startup, with actual recorded step counts as denominators. Malformed output is
distinct from physical failure; truncation needs finish-reason/token evidence,
not a JSON parse error alone. Retrying timed-out stateful inference can duplicate
an action and invalidate the trajectory.

## Recording outcomes

The [minimal recorder](../../examples/basic/record_lerobot.py) produces sample
actions without robot manipulation; its dataset does not demonstrate task success.
Cameras and recorders must exist before `build_scene()`. The minimal recorder uses
`auto_build=False`, and finalized episode data plus frame counts establish that
recording completed. Reused output paths risk confusing old artifacts with new
results. Ordinary scene datasets do not automatically meet native LIBERO training
semantics.
