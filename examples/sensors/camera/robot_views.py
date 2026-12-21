"""One Franka, two fixed cameras and a physically attached wrist camera (Genesis)."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--backend", choices=("g",), default="g", help="Wrist cameras require Genesis")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/gallery/raw/robot-cameras")
    )
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    args = parser.parse_args()
    from examples._capture import save_camera
    from examples.robot.franka._scene import FrankaScene

    env = FrankaScene("genesis", client=args.client, vis=args.vis, camera_rig=True)
    try:
        initial_hand = np.asarray(env.get_ee_pose()[0]).copy()
        target = np.array([0.5, 0, 0.25])
        q = env.solve_ik_to_pose(
            target_pos=target,
            target_quat=[0, 1, 0, 0],
            init_qpos=env.get_current_qpos(),
        )
        env.control_motion_qpos(q)
        env.step(2000)
        hand = np.asarray(env.get_ee_pose()[0])
        if not np.isfinite(hand).all() or np.linalg.norm(hand - target) > 0.02:
            raise RuntimeError(
                f"Robot failed to reach the camera demonstration pose: {hand}"
            )
        # Capture all three views at the same physics state.
        for name in ("front", "side", "wrist"):
            save_camera(
                env.sim, env.sensor_handles_by_name[name], args.output / f"{name}.png"
            )
        args.output.joinpath("report.json").write_text(
            json.dumps(
                {
                    "backend": "genesis",
                    "time_s": 2.2,
                    "physics_steps_between_captures": 0,
                    "robot": "Franka FR3",
                    "initial_hand_position": initial_hand.tolist(),
                    "hand_position": hand.tolist(),
                    "wrist_link": "fr3_hand",
                    "cameras": {
                        "front": {
                            "mount": "world",
                            "position": [1.25, -1.15, 0.95],
                            "purpose": "Whole-arm workspace",
                        },
                        "side": {
                            "mount": "world",
                            "position": [0.8, 0.75, 0.6],
                            "purpose": "Gripper-to-object clearance",
                        },
                        "wrist": {
                            "mount": "fr3_hand",
                            "local_position": [0.09, 0, 0.02],
                            "purpose": "Near-field gripper and object",
                        },
                    },
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
