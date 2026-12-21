# Examples

Run commands from the repository root.

## Start here

Run either example to make a robot grasp, move, and place a cube:

```sh
uv run python -m examples.robot.franka.pick_place_cube -b g -v --keep-open
uv run python -m examples.robot.so101.pick_place_cube -b g -v --keep-open
```

These commands use Genesis. Replace `g` with `m` for MuJoCo or `n` for Newton.
For Newton, first install the optional dependency with `uv sync --extra newton`.
Each example exits with a nonzero status if the task fails. Newton's XPBD solver
is slower on CPU.

### Newton solvers

Newton 1.9 includes the experimental Steel solver for articulated rigid bodies.
Select it explicitly in the Franka IK or fixed-camera examples:

```sh
uv run --extra newton python -m examples.robot.franka.ik -b n --newton-solver steel --steps 30
uv run --extra newton python -m examples.sensors.camera.capture -b n --newton-solver steel --output outputs/cameras-steel
```

The Python API accepts `sim.create_scene(newton_solver="steel", steel_options={...})`.
Steel enables joint limits by default in this adapter. Options are passed to the
installed Newton `SolverSteel`; unsupported options fail explicitly.
The default `auto` selection remains XPBD for ordinary primitive/URDF scenes
and MuJoCo for MJCF/USD scenes. Explicit solver selection is never silently
replaced by another solver.

On macOS, Steel runs on CPU, with no Metal/MPS acceleration. CUDA is needed for
its additional contact/joint-friction modes and high-throughput GPU execution.
Steel does not simulate particles, cloth, soft bodies or gradients; XPBD remains
a separate option. See [Newton's solver matrix](https://newton-physics.github.io/newton/stable/solvers/index.html)
and [Steel API](https://newton-physics.github.io/newton/stable/api/_generated/newton.solvers.SolverSteel.html).
The published Steel-versus-PhysX GPU benchmarks are not an XPBD comparison or
a prediction of performance on an Apple Silicon CPU.

## Recommended examples

| Goal | Module (`python -m …`) | Guide / result |
| --- | --- | --- |
| Franka pick-and-place | `examples.robot.franka.pick_place_cube` | [Franka](robot/franka/): physical task, trajectory JSON |
| SO101 pick-and-place | `examples.robot.so101.pick_place_cube` | [SO101](robot/so101/): physical task, stable grasp/placement checks |
| Named-joint control / reaching | `examples.robot.so101.joint_control` | [SO101](robot/so101/): measured tracking and reach error |
| Cartesian IK tracking | `examples.robot.franka.ik` | [Franka](robot/franka/): moving-target demonstration |
| Fixed scene cameras | `examples.sensors.camera.capture` | [Cameras](sensors/camera/): RGB images from one scene |
| Robot-mounted cameras | `examples.sensors.camera.robot_views` | [Cameras](sensors/camera/): synchronized front, side and wrist images |
| Tactile grasp | `examples.sensors.tactile.grasp_sphere` | [Tactile](sensors/tactile/): contact-depth maps and physical lift |
| Keyboard control | `examples.teleop.keyboard.cartesian` | [Teleop](teleop/): live input or deterministic `--replay-input` |
| Record and replay | `examples.datasets.lerobot_franka record` / `replay` | [Datasets](datasets/): joint targets, RGB and trajectory comparison |

## Examples by Unisis value

Each example below isolates one core architectural capability that Unisis adds on top of standalone physics engines or policy libraries:

| Value | Module (`python -m …`) | What it verifies |
| --- | --- | --- |
| **Multi-backend parity** | `examples.basic.cross_backend_parity` | Runs identical Franka IK + box drop across MuJoCo, Newton (`steel`), and Genesis in isolated processes and compares error/throughput |
| **Declarative validation & safety** | `examples.validation.validate_safety_rules` | Loads `unisis.validation/v1`, randomizes position on `reset_scene()`, and grades `success_hold`, `unsafe`, and `timeout` ([guide](validation/)) |
| **Agent-native JSON control plane** | `examples.agent.cli_control_plane` | Exercises JSON-only CLI inspection, stdin `--config - --set` overrides, and structured `WorkflowError` recovery ([guide](agent/)) |
| **Typed manipulation primitives** | `examples.agent.primitive_plan_demo` | Executes a declarative `PrimitiveSpec` plan (`grasp_object`, `move_relative_pose`, etc.) via `execute_primitive` ([guide](agent/)) |
| **Protocol-isolated policy serving** | `examples.policies.json_rpc_closed_loop` | Connects simulation (`-b m|n|g`) to a `unisis.json_policy` gRPC server in a closed loop without large checkpoints ([guide](policies/)) |
| **Pluggable `DecisionBackend` contract** | `examples.teleop.agentic.custom_decision_backend` | Plugs a custom stateful `DecisionBackend` into `AgenticTeleopRunner` and grades traces against `task_suite` ([guide](teleop/)) |
| **Declarative soft-body (`<flexcomp>`)** | `examples.basic.soft_body_flex` | Materializes `jelly_flex.yaml` in MuJoCo and measures real vertex compression and lateral spread |

### Runtime options

- By default, these examples run on CPU without a viewer or UnisisRender connection.
- `-v` / `--vis` opens the native backend viewer. Live keyboard control requires
  `-v` or `--client`; `--replay-input` works headlessly.
- `-b m|n|g` selects a supported backend. Genesis-only sensor examples accept only `g`.
- `--client` enables UnisisRender synchronization where supported; `--no-client` disables it.
  Pick-and-place and tactile-grasp tasks do not expose client options.
- `--gpu` is available on joint-control, IK and fixed-camera examples. The verified
  manipulation, recording and robot-camera examples use CPU.
- Pick-and-place runs stop after the task; `--keep-open` keeps the viewer open.
  Tracking examples use `--steps`; Franka IK defaults to 500 steps (`0` runs until exit).
- Use `--help` for task-specific options and output paths. Older experiments may
  retain different flags; the defaults above apply to this recommended set.

## Backend and renderer support

| Recommended capability | MuJoCo | Newton | Genesis | UnisisRender |
| --- | --- | --- | --- | --- |
| Both pick-and-place tasks | Fixed task passed | Fixed task passed; slow CPU XPBD | Fixed task passed | Not enabled |
| Joint control, reaching, Franka IK | Checked | Checked | Checked | Opt-in |
| Fixed scene cameras | RGB checked | RGB checked | RGB checked | Opt-in; client RGB requires updated capture protocol |
| Attached wrist cameras | Not implemented | Not implemented | Checked | Optional scene streaming |
| Tactile grasp | Not implemented | Not implemented | Contact + lift checked | Not enabled |
| Keyboard control | Input replay checked | Input replay checked | Input replay checked | Opt-in |
| LeRobot recording / replay | 60 frames + RGB checked | 60 frames + RGB checked | 60 frames + RGB checked | Optional streaming; not validated for this task |

UnisisRender capture requires the `scene_ready` protocol. See
[rendering requirements](../docs/rendering.md#camera-output).

## Experiments and advanced workflows

- [Policies](policies/): π0.5 reference-scene transfer to Newton/Steel and Genesis;
  transfer remains experimental. SO101 async `--smoke` checks transport
  with mock actions, not task success.
- [Camera/hardware teleoperation](teleop/): webcam, RealSense, AnyTeleop and real-arm
  bridges require extra setup. They are not part of the portable recommended set.
- [Advanced examples](advanced.md): synthesis, training, benchmark workflows,
  older robot demos and their entrypoints.
- [Gallery](gallery/): compose images and measurements from completed runs.

## Native-backend references

These preserve upstream or backend-specific runtimes rather than demonstrating
portable Unisis control:

- [Microduck](robot/microduck/): pinned upstream Genesis + ONNX, isolated environment.
- `robot/locomotion/h1_native_newton.py`: native Newton H1 reference.
- `teleop/keyboard/franka_cable_keyboard_teleop.py`: native Newton cable reference.
- `workflows/`: native LIBERO configs; see [advanced workflows](advanced.md).
