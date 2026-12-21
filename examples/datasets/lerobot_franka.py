"""Record LeRobot v3 joint targets + RGB, then replay those targets in Unisis."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

FPS = 20
DT = 0.002
TASK = "Move the Franka arm sideways and close its gripper"
REPO_ID = "local/franka_motion"


def validate_frame(frame, index):
    state = np.asarray(frame["observation.state"], dtype=np.float32)
    action = np.asarray(frame["action"], dtype=np.float32)
    if (
        state.shape != (9,)
        or action.shape != (9,)
        or not np.isfinite([state, action]).all()
    ):
        raise ValueError(f"Invalid state/action in frame {index}")
    if int(frame["episode_index"]) != 0 or int(frame["frame_index"]) != index:
        raise ValueError("Expected one contiguous episode starting at frame zero")
    if abs(float(frame["timestamp"]) - index / FPS) > 1e-5:
        raise ValueError("Dataset timestamps do not match the 20 Hz control period")
    return state, action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "replay"))
    parser.add_argument("-b", "--backend", choices=("g", "m", "n"), default="g")
    parser.add_argument("--output", type=Path, default=Path("outputs/datasets"))
    parser.add_argument("--evidence", type=Path, default=Path("outputs/lerobot-franka"))
    parser.add_argument(
        "--frames", type=int, default=60, help="Recorded frames at 20 Hz"
    )
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least two")
    # This example only creates/reads local datasets; no Hub access or model downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    root = args.output / REPO_ID
    backend = {"g": "genesis", "m": "mujoco", "n": "newton"}[args.backend]
    if args.mode == "record" and root.exists():
        parser.error(f"Refusing to overwrite {root}; choose a new --output")
    if args.mode == "replay" and not (root / "unisis_episode.json").is_file():
        parser.error(f"Missing local episode manifest at {root}")

    from examples._capture import save_camera
    from examples.robot.franka._model import JOINTS_FR3
    from examples.robot.franka._scene import FrankaScene
    from unisis.engine.data.recording import RecordingSpec, register_standard_recorder

    dataset = None
    manifest = None
    if args.mode == "replay":
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        manifest = json.loads((root / "unisis_episode.json").read_text())
        if (
            manifest["backend"] != backend
            or manifest["joint_names"] != list(JOINTS_FR3)
            or manifest["control"] != "absolute_joint_position"
            or manifest["fps"] != FPS
            or manifest["dt"] != DT
            or manifest["scene"] != "franka_teleop_v1"
        ):
            raise ValueError(
                "Replay requires the recorded backend, scene, joint order and timing"
            )
        dataset = LeRobotDataset(REPO_ID, root=root, video_backend="pyav", token=False)
        if len(dataset) != manifest["frames"] or dataset.fps != FPS:
            raise ValueError("Dataset length or FPS differs from the recorded episode")
        for key in ("observation.state", "action"):
            if dataset.features[key]["names"] != list(JOINTS_FR3):
                raise ValueError(f"Dataset {key} has a different joint order")

    env = FrankaScene(backend, client=args.client, vis=args.vis, capture=True)
    args.evidence.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "record":
            spec = RecordingSpec(
                repo_id=REPO_ID,
                task=TASK,
                robot_type="franka_fr3",
                output_dir=str(args.output),
                fps=FPS,
                record_hz=FPS,
                camera_keys=("front",),
                image_height=480,
                image_width=640,
                state_names=tuple(JOINTS_FR3),
                action_names=tuple(JOINTS_FR3),
                record_timing="before",
                backend_config={"vcodec": "h264"},
            )
            # Capture obs[t] before physics, paired with the target held over [t,t+1).
            register_standard_recorder(
                env.sim,
                spec,
                camera_handles={"front": env.sensor_handles_by_name["overview"]},
                observation_state_provider=env.get_current_qpos,
                align_action_with_previous_observation=False,
            )
            initial = env.get_current_qpos().copy()
            env.sim.start_recording_episode(episode=0, task=TASK)
            for index in range(args.frames):
                phase = index / (args.frames - 1)
                action = initial.copy()
                action[0] += 0.5 * np.sin(phase * np.pi / 2)
                action[7:] = 0.04 * (1 - phase)
                action = action.astype(np.float32)
                env.robot.control_joint_positions(action, env.indices)
                env.sim.set_recorder_action(action)
                env.step(1000 / FPS)
            count = env.sim.stop_recording_episode()
            env.sim.finalize_recorder()
            if count != args.frames:
                raise RuntimeError(
                    f"Expected {args.frames} samples, recorder wrote {count}"
                )
            manifest = {
                "scene": "franka_teleop_v1",
                "backend": backend,
                "fps": FPS,
                "dt": DT,
                "frames": count,
                "joint_names": list(JOINTS_FR3),
                "control": "absolute_joint_position",
                "units": ["rad"] * 7 + ["m"] * 2,
                "observation_timing": "before action integration",
                "initial_qpos": initial.tolist(),
                "final_qpos": env.get_current_qpos().tolist(),
            }
            (root / "unisis_episode.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            save_camera(
                env.sim,
                env.sensor_handles_by_name["overview"],
                args.evidence / "record.png",
            )
            print(f"Recorded {count} frames: {root}")
        else:
            errors = []
            recorded_states = []
            for index in range(len(dataset)):
                frame = dataset[
                    index
                ]  # Official reader also decodes the recorded RGB video.
                state, action = validate_frame(frame, index)
                rgb = np.asarray(frame["observation.images.front"])
                if (
                    rgb.shape != (3, 480, 640)
                    or not np.isfinite(rgb).all()
                    or np.ptp(rgb) == 0
                ):
                    raise ValueError(
                        f"Invalid decoded RGB at frame {index}: {rgb.shape}"
                    )
                errors.append(env.get_current_qpos() - state)
                recorded_states.append(state)
                # Replay recorded commands through the controller.
                env.robot.control_joint_positions(action, env.indices)
                env.step(1000 / FPS)
            errors = np.asarray(errors)
            final_error = env.get_current_qpos() - np.asarray(manifest["final_qpos"])
            arm_error = max(
                float(np.abs(errors[:, :7]).max()), float(np.abs(final_error[:7]).max())
            )
            finger_error = max(
                float(np.abs(errors[:, 7:]).max()), float(np.abs(final_error[7:]).max())
            )
            passed = arm_error <= 1e-4 and finger_error <= 1e-5
            report = {
                "passed": passed,
                "backend": backend,
                "frames": len(dataset),
                "fps": FPS,
                "decoded_rgb_frames": len(dataset),
                "dataset_root": str(root.resolve()),
                "max_arm_error_rad": arm_error,
                "max_finger_error_m": finger_error,
                "arm_tolerance_rad": 1e-4,
                "finger_tolerance_m": 1e-5,
            }
            np.savez(
                args.evidence / "replay-errors.npz",
                time_s=np.arange(len(errors)) / FPS,
                error=errors,
                recorded_state=np.asarray(recorded_states),
            )
            (args.evidence / "report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            save_camera(
                env.sim,
                env.sensor_handles_by_name["overview"],
                args.evidence / "replay.png",
            )
            if not passed:
                raise RuntimeError(f"Action replay diverged: {report}")
            print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
