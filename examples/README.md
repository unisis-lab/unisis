# Examples

Run the following modules from the repository root with `uv run python -m MODULE`.
Use `--help` for arguments where supported. Install the backend or model extras
required by the example; the default environment contains Genesis and LeRobot
recording/visualization, not every policy or physics backend.

## Recording and learning

| Module | Purpose |
| --- | --- |
| `examples.basic.record_lerobot_g` | Minimal `Unisis.register_recorder()` lifecycle; use `--cpu --frames 60`. |
| `examples.synthesis.recorder.record_cube_dataset` | Franka cube recording through `UnisisBaseEnv`. |
| `examples.synthesis.recorder.replay_cube_dataset` | Replay recorded cube actions. |
| `examples.synthesis.libero.record_libero_dataset` | LIBERO task dataset recording. |
| `examples.synthesis.libero.replay_libero_dataset` | Replay LIBERO datasets. |
| `examples.synthesis.eval.eval_smolvla_libero` | Evaluate a LeRobot policy on LIBERO synthesis scenes. |
| `examples.synthesis.agent.debug.debug_smolvla_gripper` | Inspect a checkpoint's outputs on a recorded Agent frame. |
| `examples.learning.smolvla_policy_server` | SmolVLA gRPC policy server for `unisis.learning.RemotePolicyClient`. |

Run the SmolVLA server with its model dependencies:

```bash
uv run --with 'lerobot[smolvla]>=0.6.1' python -m examples.learning.smolvla_policy_server --help
```

The gRPC server and `examples.smolvla_policy_worker` serve different protocols:
the latter is the stdin/stdout subprocess used by `libero_mujoco_backend_demo`.

## Robot models and policies

| Module | Purpose / prerequisites |
| --- | --- |
| `examples.robot.h1_walk_g` | H1 policy demo; supports `-b g`, `-b p`, and `-b n`. |
| `examples.robot.check_h1_policy` | Run the H1 checkpoint on synthetic observations, without simulation. |
| `examples.robot.h1_native_n` | Native Newton comparison with optional H1 policy; requires the `newton` extra. |
| `examples.robot.g1_29dof_walk_n` | Existing G1 TorchScript policy demo. |
| `examples.robot.g1_gr00t_walk_gnp` | Separate GR00T WholeBodyControl ONNX policy; requires `onnxruntime`. |
| `examples.robot.go2_walk_gnp` | Go2 walking policy; requires the `go2` extra and `cfgs.pkl` / `model_400.pt`; use `--log-dir` and `--checkpoint` for other checkpoints. |
| `examples.robot.go2_backflip_g` | Genesis backflip; provide `--policy-path /path/to/single.pt`, optionally `--experiment double`. Checkpoints are not bundled. |
| `examples.robot.atlas_ik_g` | Atlas arm IK tracking. |
| `examples.robot.icub_ik_g` | iCub arm IK tracking. |
| `examples.robot.r1_ik_g` | R1 arm/head tracking. |
| `examples.robot.r2_ik_g` | R2 arm IK tracking. |
| `examples.robot.ur5_ik_g` | UR5 IK tracking. |
| `examples.robot.g1_dual_arm_ik_g` | G1 upper-body/dual-arm IK. |

Policy runners live in `examples/robot/runners`. Model assets are resolved from
the repository `assets` directory; loading a model does not imply its walking
policy is validated on every physics backend.

## Cameras and soft contact

- `examples.teleop.webcam_shadow_hand_g`: ordinary webcam + MediaPipe control,
  or a scripted finger-wave demo. Webcam mode uses `--openpose-teleop`.
- `examples.teleop.realsense.realsense_shadow_hand_genesis`: measured RealSense RGB-D
  packets from the native tracker. This does not replace the webcam example.
- `examples.basic.so101_soft_contact_g`: native Genesis SO101 + elastic MPM
  block. Supports `--cpu`, `--headless`, `--frames`, and `--output`; saves video.

## Directory guide

Choose examples by task or backend. Numbered LIBERO suites and paper
experiments describe different tasks; their numbers are not revision suffixes.

| Directory | Contents |
| --- | --- |
| `basic/` | Small simulation, recording, and contact examples. |
| `robot/` | Robot models, walking policies, and shared policy runners. |
| `ik/` | Inverse kinematics and interactive robot controls. |
| `sensors/tactile/` | Tactile sensors and visualization. |
| `benchmarks/` | Simulation acceptance and performance benchmarks. |
| `newton/` | Examples using Newton-specific APIs. |
| `teleop/` | Webcam, RealSense, and AnyTeleop control; see its README. |
| `AgenticRobotic/` | Keyboard and LLM-driven teleoperation; see its README. |
| `synthesis/API/` | Manipulation primitives and grasp-engine debugging. |
| `synthesis/demo/` | Task demonstrations and interactive/batch launchers. |
| `synthesis/agent/` | Agent execution, repair, recording, and replay tools. |
| `synthesis/libero/` | LIBERO task scripts and dataset workflows. |
| `synthesis/recorder/` | Recording and replay examples. |
| `synthesis/eval/` | Policy evaluation and result summaries. |
| `synthesis/train/` | Training entrypoints. |
| `synthesis/diff_sim_test/` | Backend comparison and diagnostic scenes. |
| `synthesis/debug/` | Manipulation preview and diagnostic tools. |
| `synthesis/scene_yaml/` | Synthesis scenes and scene generation tools. |
| `lab/` | Shared lab environments, robot scene variants, and local assets. |
| `learning/` | Remote policy serving. |
| `inference/` | Recorded-policy inference examples. |
| `paper_tools/` | Rendering, video recording, and figure preparation. |
| `demo/` | Asset-specific demonstrations and scene validation tools. |

## Manipulation and grasp debugging

| Module | Purpose |
| --- | --- |
| `examples.ik.ik_franka_control_g` | Interactive native Genesis Franka control. |
| `examples.synthesis.demo.franka_stack_cups` | Stack three cups from the bundled reference scene. |
| `examples.synthesis.API.grasp.local_aabb_grasp_engine_debug` | Inspect local AABB grasp candidates. |
| `examples.synthesis.API.grasp.obb_grasp_engine_debug` | Inspect oriented bounding-box grasp candidates. |
| `examples.synthesis.API.grasp.world_center_up_grasp_engine_debug` | Inspect world-center-up grasp axes. |
| `examples.synthesis.API.grasp.rim_grasp_engine_debug` | Inspect rim grasps; set CUP_MESH_PATH to a generated mug asset first. |

Earlier layouts and retired entrypoints remain available in Git history.
Use the active entrypoints above for current APIs.
