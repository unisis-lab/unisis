"""Move the SO101 arm and gripper using named joints, in radians."""

import argparse
import math
import time
from pathlib import Path

import numpy as np

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
MODEL = Path(__file__).resolve().parents[3] / "assets/SO101/so101_new_calib.urdf"


def target_at(t):
    return np.array(
        [
            0.3 * math.sin(t),
            -0.6,
            0.8,
            0.5,
            0.0,
            0.5 + 0.4 * math.sin(t),
        ]
    )


# World position of gripper_link at REACH_Q, computed from the authored URDF FK.
REACH_Q = np.array([0.3, -0.6, 0.8, 0.5, 0.0, 0.9])
REACH_POS = np.array([0.20111610, -0.05038472, 0.16425206])


def reach_target(t):
    u = np.clip(t / 2.0, 0, 1)
    return target_at(0) + (REACH_Q - target_at(0)) * u * u * (3 - 2 * u)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--backend", choices=("g", "m", "n"), default="g")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--task", choices=("tracking", "reach"), default="tracking",
                        help="reach: move the gripper frame to B and hold for one second")
    parser.add_argument(
        "--substeps", type=int, default=10,
        help="Explicit physics steps per 10ms control tick, identical on every backend",
    )
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--screenshot", type=Path, help="Save an unmodified 1280x960 scene render"
    )
    parser.add_argument(
        "--screenshot-source", choices=("physics", "unity"), default="physics"
    )
    parser.add_argument(
        "--client",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable UnisisRender synchronization",
    )
    args = parser.parse_args()
    if args.screenshot_source == "unity" and not args.client:
        parser.error(
            "--screenshot-source unity requires --client and a connected UnisisRender"
        )
    if args.steps < 1 or args.substeps < 1:
        parser.error("--steps and --substeps must be positive")
    if args.task == "reach" and args.steps < 301:
        parser.error("reach requires at least 301 ticks (2s motion + 1s hold)")
    if not MODEL.is_file():
        parser.error(f"Missing {MODEL}; initialize the assets submodule")

    from unisis import Unisis
    from unisis.engine.config import (
        CameraConfig,
        Device,
        RigidOptionsConfig,
        SimOptionsConfig,
        load_default,
    )

    sim = Unisis(
        backend={"g": "genesis", "m": "mujoco", "n": "newton"}[args.backend],
        device=Device.GPU if args.gpu else Device.CPU,
        service=load_default()["service"] if args.client else None,
    )
    sim.initialize()
    sim.start_sync()
    try:
        sim.add_entity({"type": "plane"})
        robot_config = {"type": "urdf", "file": str(MODEL), "use_fixed_base": True}
        if args.backend == "n":
            # Match convex collision meshes used by the other rigid backends;
            # raw CAD triangle–triangle contacts are prohibitively slow on CPU.
            robot_config["approximate_meshes"] = "convex_hull"
        robot = sim.add_entity(robot_config)
        sim.create_scene(
            auto_build=False,
            # Explicit outer stepping avoids MuJoCo ignoring SimOptions.substeps.
            sim_options=SimOptionsConfig(dt=0.01 / args.substeps, substeps=1),
            rigid_options=RigidOptionsConfig(iterations=100),
            camera=CameraConfig(
                camera_pos=(0.7, -0.7, 0.5), camera_lookat=(0, 0, 0.15)
            ),
            show_viewer=args.vis,
            enable_unity_sync=args.client,
            add_default_ground=False,
        )
        camera = None
        if args.screenshot:
            from examples._capture import add_camera

            camera = add_camera(sim, (0.6, -0.6, 0.45), (0, 0, 0.14))
        sim.build_scene()
        indices = robot.get_joint_indices(list(JOINTS))
        if len(indices) != len(JOINTS):
            raise RuntimeError("SO101 model is missing required joints")
        robot.set_joint_gains([40.0] * 6, [2.0] * 6, indices)
        # Start at the declared pose; a step from the all-zero URDF pose
        # saturates the tiny finger actuator before trajectory tracking begins.
        robot.set_dofs_position(target_at(0), joint_indices=indices)
        trajectory = reach_target if args.task == "reach" else target_at
        reach_errors = []
        for step in range(args.steps):
            tick = time.monotonic()
            robot.control_joint_positions(trajectory(step * 0.01), joint_indices=indices)
            for _ in range(args.substeps):
                sim.step()
            measured = np.asarray(
                robot.get_dof_positions(joint_indices=indices)
            ).reshape(-1)
            error = np.abs(measured - trajectory(step * 0.01))
            if (
                measured.size != 6
                or not np.isfinite(measured).all()
                or error.max() > 0.15
            ):
                raise RuntimeError(
                    f"SO101 tracking failed at step {step}: error (rad)={error}"
                )
            if args.task == "reach" and step >= 200:
                pos = np.asarray(robot.get_link_pose("gripper_link")[0]).reshape(3)
                reach_errors.append(float(np.linalg.norm(pos - REACH_POS)))
            if args.vis and not sim.is_interactive_viewer_running():
                return
            if args.client or args.vis:
                time.sleep(max(0.0, 0.01 - (time.monotonic() - tick)))
        q = np.asarray(robot.get_dof_positions(joint_indices=indices)).reshape(-1)
        if q.size != 6 or not np.isfinite(q).all():
            raise RuntimeError(f"Invalid simulated joint state: {q}")
        print(
            f"SO101 completed {args.steps} steps; measured joints (rad): {q.round(4)}"
        )
        if args.task == "reach":
            maximum = max(reach_errors[-100:])
            if not np.isfinite(maximum) or maximum > 0.015:
                raise RuntimeError(f"SO101 reach failed: final hold error={maximum:.4f}m")
            print(f"SO101 reach SUCCESS: last 1s maximum error={maximum:.4f}m; B={REACH_POS}")
        if camera is not None:
            from examples._capture import save_camera

            save_camera(sim, camera, args.screenshot, source=args.screenshot_source)
    finally:
        sim.stop_sync()
        sim.close_scene()


if __name__ == "__main__":
    main()
