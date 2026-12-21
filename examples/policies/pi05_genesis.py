"""Experimental PI05-LIBERO transfer using explicit simulation control adapters."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from examples.policies.libero_contract import (
    PlacementTarget as PlacementTarget,
)
from examples.policies.libero_contract import (
    placement_streak as placement_streak,
)
from examples.policies.libero_contract import (
    validate_scene_contract as validate_scene_contract,
)
from examples.policies.libero_gripper import GRASP_CENTER_IN_HAND
from examples.policies.prepare_pi05 import CONFIG

SCENE = Path(__file__).resolve().parent / "scenes/libero_object_0.yaml"
ARM_CONTROLLER_DEFAULTS = {"genesis": "ik", "newton": "osc"}


class PolicyEpisodeIncomplete(RuntimeError):
    """The policy reached the step limit; its completed rollout is retained."""

    def __init__(self, report):
        super().__init__(
            f"PI05 did not complete the {report['backend']} task; rollout saved, not counted as success"
        )
        self.report = report


def normalized_to_delta(action):
    """LIBERO OSC_POSE input scaling for the selected simulation pose controller.

    Reference: robosuite 1.4.1 controllers/config/osc_pose.json.
    This scales action units; the selected controller determines the dynamics.
    """
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected seven finite normalized action values")
    return action.clip(-1, 1) * [0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 1]


def format_observation(raw, task):
    import torch
    from lerobot.processor.env_processor import LiberoProcessorStep
    from scipy.spatial.transform import Rotation

    # Reuse the official quaternion -> axis-angle conversion. Native LIBERO's
    # processed images mirror the horizontal axis of upright Genesis renders.
    robot = raw["robot_state"]
    hand_pos = np.asarray(robot["eef"]["pos"], dtype=np.float64).reshape(1, 3)
    hand_quat = np.asarray(robot["eef"]["quat"], dtype=np.float64).reshape(1, 4)
    grasp_pos = hand_pos + Rotation.from_quat(hand_quat).apply(GRASP_CENTER_IN_HAND)
    # Robosuite uses opposite signs for the two finger sliders. Genesis's
    # mirrored right-finger body uses positive opening for both joints.
    fingers = np.asarray(robot["gripper"]["qpos"], dtype=np.float64).reshape(1, 2) * [
        1,
        -1,
    ]
    state = (
        LiberoProcessorStep()
        .observation(
            {
                "observation.robot_state": {
                    "eef": {
                        "pos": torch.as_tensor(grasp_pos, dtype=torch.float32),
                        "quat": torch.as_tensor(hand_quat, dtype=torch.float32),
                    },
                    "gripper": {"qpos": torch.as_tensor(fingers, dtype=torch.float32)},
                },
            }
        )["observation.state"][0]
        .numpy()
    )
    return {
        "observation.state": state,
        "observation.images.image": np.ascontiguousarray(
            raw["pixels"]["image"][:, ::-1]
        ),
        "observation.images.image2": np.ascontiguousarray(
            raw["pixels"]["image2"][:, ::-1]
        ),
        "task": task,
    }


def policy_to_hand_delta(action, hand_quat_xyzw):
    """Convert a world-frame grasp-point delta to a world-frame hand-pose delta."""
    from scipy.spatial.transform import Rotation

    delta = normalized_to_delta(action)
    current = Rotation.from_quat(np.asarray(hand_quat_xyzw).reshape(4))
    target = Rotation.from_rotvec(delta[3:6]) * current
    delta[:3] += current.apply(GRASP_CENTER_IN_HAND) - target.apply(
        GRASP_CENTER_IN_HAND
    )
    return delta


def parse_args(argv=None, *, backend="genesis"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--steps", type=int, default=280)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--simulation-seed", type=int,
        help="Simulator seed (defaults to --seed); independent of policy noise",
    )
    parser.add_argument(
        "--execution-horizon", type=int,
        help="Actions executed before replanning (defaults to the checkpoint)",
    )
    parser.add_argument(
        "--noise-device", choices=("cpu", "policy"),
        help="Override PI05's configured initial-noise source",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument(
        "--arm-controller", choices=("ik", "osc"), default=ARM_CONTROLLER_DEFAULTS[backend],
        help=f"Arm controller (default: {ARM_CONTROLLER_DEFAULTS[backend]}); osc uses Newton's official controller",
    )
    parser.add_argument(
        "--newton-lighting", choices=("directional", "ambient"),
        help="Newton policy-camera lighting (default: ambient)",
    )
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument(
        "--check-scene",
        action="store_true",
        help="Validate observations only; no policy loading or task-success claim",
    )
    parser.add_argument("--output", type=Path, default=Path(f"outputs/pi05-{backend}"))
    parser.add_argument(
        "--screenshot",
        type=Path,
        help="Original 1280x960 overview render, separate from policy cameras",
    )
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False, help="Enable UnisisRender synchronization")
    parser.add_argument("--screenshot-source", choices=("physics", "unity"), default="physics")
    args = parser.parse_args(argv)
    args.backend = backend
    if args.arm_controller == "osc" and backend != "newton":
        parser.error("--arm-controller osc requires the Newton entrypoint")
    if args.newton_lighting is not None and backend != "newton":
        parser.error("--newton-lighting requires the Newton entrypoint")
    args.newton_lighting = args.newton_lighting or "ambient"
    if args.screenshot_source == "unity" and not args.client:
        parser.error("--screenshot-source unity requires --client and a connected UnisisRender")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be a uint32")
    if args.simulation_seed is not None and not 0 <= args.simulation_seed < 2**32:
        parser.error("--simulation-seed must be a uint32")
    if args.execution_horizon is not None and args.execution_horizon < 1:
        parser.error("--execution-horizon must be positive")
    return args


def policy_spec(args):
    from unisis.workflows.policies.config import PolicySpec

    config = json.loads(CONFIG.read_text())["policy"]
    config["device"] = args.device
    if args.execution_horizon is not None:
        config["execution_horizon"] = args.execution_horizon
    if args.noise_device is not None:
        config["options"]["noise_device"] = args.noise_device
    # Keep native LIBERO's osc_pose_delta contract distinct from both transfers.
    if args.arm_controller == "osc":
        from examples.policies.libero_osc import CONTROL_MODE

        config["contract"]["control_mode"] = CONTROL_MODE
    else:
        config["contract"]["control_mode"] = "ik_pose_delta"
    return PolicySpec.model_validate(config)


def arm_controller_metadata(env, controller):
    if controller == "osc":
        return env.controller_metadata()
    adapter = env.require_robot_adapter()
    cls = type(adapter)
    return {"kind": "inverse_kinematics", "adapter_class": f"{cls.__module__}.{cls.__qualname__}"}


def loaded_entity_xml_fingerprints(env):
    """Hash the resolved top-level XML paths immediately after scene build.

    These are the entity configs given to the importer, including resolved
    presets. Included XML, mesh and texture dependencies are not fingerprinted.
    """
    fingerprints = {}
    for entity in env.sim.get_entity_manager().get_all_entities():
        if entity.type not in {"mjcf", "urdf"}:
            continue
        file = entity.config.get("file")
        if not isinstance(file, (str, Path)) or not str(file):
            raise ValueError(f"Entity {entity.id!r} has no resolved {entity.type} XML path")
        path = Path(file)
        if not path.is_absolute():
            raise ValueError(
                f"Entity {entity.id!r} XML path is still relative: {path}; "
                "cannot identify the loaded asset without a resolved path"
            )
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise RuntimeError(f"Cannot hash loaded XML for entity {entity.id!r}: {path}") from exc
        fingerprints[entity.id] = {
            "type": entity.type,
            "path": str(path),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    return fingerprints


def run_episode(args, *, policy=None):
    """Run one scene, optionally reusing a caller-owned policy worker.

    Batch callers must reinitialize Genesis between episodes to apply distinct
    simulator seeds; closing a scene alone leaves its global runtime initialized.
    """

    from examples.policies.libero_gripper import LiberoPolicyEvalEnv
    from examples.synthesis.eval.eval_common import build_policy_eval_env
    from examples.synthesis.libero.libero_common import load_libero_scene_spec
    from unisis.synthesis.engines.grasp.geometry import to_numpy
    from unisis.synthesis.libero_goal_checker import check_libero_success
    from unisis.workflows.observations import policy_observation
    from unisis.workflows.policies import load_policy
    spec = policy_spec(args)
    source_checkpoint_control = json.loads(CONFIG.read_text())["policy"]["contract"]["control_mode"]
    env_class = LiberoPolicyEvalEnv
    if args.arm_controller == "osc":
        from examples.policies.libero_osc import NewtonOSCPolicyEvalEnv

        env_class = NewtonOSCPolicyEvalEnv
    scene_spec = load_libero_scene_spec(args.scene)
    placement = validate_scene_contract(scene_spec)
    task = placement.language
    simulation_seed = args.seed if args.simulation_seed is None else args.simulation_seed
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Episode output is not empty; choose a fresh directory: {args.output}")
    owns_policy = policy is None
    env = None
    trace = None
    actions = []
    success = False
    try:
        if not args.check_scene:
            if policy is None:
                print(
                    "Loading cached PI05 in profiles/pi05; downloads are disabled.",
                    flush=True,
                )
                policy = load_policy(spec, spec.contract)
            policy.reset(seed=args.seed)
        env = build_policy_eval_env(
            scene_yaml=args.scene,
            enable_unity_sync=args.client,
            show_viewer=args.vis,
            camera_res=(256, 256),
            libero_y_flip=False,
            replay_hz=20,
            seed=simulation_seed,
            capture_overview=args.screenshot is not None,
            env_class=env_class,
            backend=args.backend,
            camera_options=(
                {"light_direction": LiberoPolicyEvalEnv.NEWTON_LIGHT_DIRECTION}
                if args.backend == "newton" and args.newton_lighting == "directional" else None
            ),
            scene_kwargs=(
                {
                    "newton_solver": "steel",
                    "steel_options": {"drive_mode": "rows", "articulation_constraint_max": 1024},
                    "add_ground_plane": False,
                    "nan_recovery": "raise",
                }
                if args.backend == "newton" else None
            ),
        )
        entity_xml = loaded_entity_xml_fingerprints(env)
        env.reset_episode(settle_steps=200, num_steps_wait=10)
        raw = env.get_raw_observation()
        observation = policy_observation(format_observation(raw, task), spec.contract)
        np.savez(
            args.output / "initial_observation.npz",
            state=observation["observation.state"],
            front=observation["observation.images.image"],
            wrist=observation["observation.images.image2"],
            raw_front=raw["pixels"]["image"],
            raw_wrist=raw["pixels"]["image2"],
        )
        if args.check_scene:
            if args.screenshot:
                from examples._capture import save_camera

                save_camera(env.sim, env.overview_camera_handle, args.screenshot, source=args.screenshot_source)
            print(
                "Scene/observation check passed: 8D state and two 256x256 RGB images; no model ran."
            )
            return
        if check_libero_success(env, scene_yaml=args.scene):
            raise RuntimeError("Task is already satisfied before policy actions")
        target = env.require_entity(placement.target_object)
        previous_object_pos = to_numpy(target.get_pos()).reshape(3).copy()
        stable_steps = 0
        first_goal_step = None
        trace = (args.output / "trace.jsonl").open("w", buffering=1)
        for step in range(args.steps):
            started = time.monotonic()
            action = policy.act(observation)
            policy_seconds = time.monotonic() - started
            delta = policy_to_hand_delta(action, raw["robot_state"]["eef"]["quat"])
            # OSC deltas are relative to the measured pose each control tick,
            # not accumulated across the model's open-loop action chunk.
            state = env.step_action(delta, sync_reference=True)
            actions.append(action.copy())
            if not np.isfinite(state["actual_ee_pos"]).all():
                raise RuntimeError("Simulation produced nonfinite end-effector state")
            goal_met = bool(check_libero_success(env, scene_yaml=args.scene))
            if goal_met and first_goal_step is None:
                first_goal_step = step + 1
            object_pos = to_numpy(target.get_pos()).reshape(3).copy()
            if not np.isfinite(object_pos).all():
                raise RuntimeError("Simulation produced a nonfinite object position")
            motion = float(np.linalg.norm(object_pos - previous_object_pos))
            stable_steps = placement_streak(
                stable_steps,
                goal_met=goal_met,
                gripper_command=float(action[6]),
                opening_m=state["actual_gripper_opening"],
                motion_m=motion,
            )
            previous_object_pos = object_pos
            success = stable_steps >= 20  # One second at the 20 Hz policy control rate.
            trace.write(
                json.dumps(
                    {
                        "step": step + 1,
                        "success": success,
                        "benchmark_goal": goal_met,
                        "released_stable_steps": stable_steps,
                        "object_position": object_pos.tolist(),
                        "object_motion_m": motion,
                        "gripper_opening_m": state["actual_gripper_opening"],
                        "target_gripper_opening_m": state["target_gripper_opening"],
                        "policy_seconds": policy_seconds,
                        "action": action.tolist(),
                        "hand_delta": delta.tolist(),
                        "state_before": observation["observation.state"].tolist(),
                        "actual_hand_pos": state["actual_ee_pos"].tolist(),
                        "target_hand_pos": state["target_ee_pos"].tolist(),
                    }
                )
                + "\n"
            )
            print(
                f"step={step + 1} benchmark_goal={goal_met} released_stable_steps={stable_steps} success={success}",
                flush=True,
            )
            if success:
                break
            raw = env.get_raw_observation()
            observation = policy_observation(
                format_observation(raw, task), spec.contract
            )
        from PIL import Image

        raw = env.get_raw_observation()
        for name, pixels in raw["pixels"].items():
            Image.fromarray(pixels).save(args.output / f"final_{name}.png")
        if args.screenshot:
            from examples._capture import save_camera

            save_camera(env.sim, env.overview_camera_handle, args.screenshot, source=args.screenshot_source)
        np.save(args.output / "actions.npy", np.asarray(actions))
        report = {
            "success": success,
            "seed": args.seed,
            "policy_seed": args.seed,
            "simulation_seed": simulation_seed,
            "steps": len(actions),
            "benchmark_goal": goal_met,
            "first_benchmark_goal_step": first_goal_step,
            "released_stable_steps": stable_steps,
            "completion_criterion": "native goal + model-commanded release + opening >= 0.07 m + object motion <= 0.001 m/tick for 20 ticks",
            "task": task,
            "placement_target": asdict(placement),
            "scene": str(args.scene),
            "scene_sha256": hashlib.sha256(args.scene.read_bytes()).hexdigest(),
            "entity_xml": {
                "scope": "top-level entity MJCF/URDF XML only; excludes included XML, meshes and textures",
                "captured_at": "after_scene_build_before_reset",
                "entities": entity_xml,
            },
            "native_reference": scene_spec.native_reference,
            "grasp_center_in_hand_m": GRASP_CENTER_IN_HAND.tolist(),
            "backend": args.backend,
            "solver": "steel" if args.backend == "newton" else None,
            "gripper_joint_frictionloss": env.libero_gripper.joint_frictionloss,
            "camera_lighting": env.policy_camera_lighting,
            "transfer_differences": [
                "Panda hand/finger geometry differs from native LIBERO; physical TCP is 6.5 mm farther along the hand axis",
                *(["Steel CPU joint dry friction is disabled"] if args.backend == "newton" else []),
            ],
            "control_mode": spec.contract.control_mode,
            "arm_controller": args.arm_controller,
            "controller": arm_controller_metadata(env, args.arm_controller),
            "source_checkpoint_control": source_checkpoint_control,
            "gripper_control": "libero_panda_position_servo",
            "experimental_sim_transfer": True,
            "policy": policy.metadata(),
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if not success:
            raise PolicyEpisodeIncomplete(report)
        return report
    finally:
        if trace is not None:
            trace.close()
        if env is not None:
            env.close()
        if owns_policy and policy is not None:
            policy.close()


def main():
    run_episode(parse_args())


if __name__ == "__main__":
    main()
