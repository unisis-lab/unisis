"""Track a moving Cartesian target with Franka IK on Genesis, MuJoCo or Newton.

Run: uv run python -m examples.robot.franka.ik -b g -v
Camera capture examples live under examples.sensors.camera.
"""

import argparse
import math
import time

import numpy as np

from examples.robot.franka._model import FR3_INITIAL_POSE, FR3_URDF, JOINTS_FR3
from unisis import Unisis, simulation_substep
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)

DT = 0.002
EE_LINK = "fr3_link7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--backend", choices=("g", "m", "n"), default="g")
    parser.add_argument("--newton-solver", choices=("auto", "xpbd", "mujoco", "steel"))
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("-c", "--cpu", dest="gpu", action="store_false", help="Use CPU (default)")
    device.add_argument("--gpu", action="store_true", help="Use GPU")
    parser.set_defaults(gpu=False)
    parser.add_argument("--steps", type=int, default=500, help="Simulation steps; 0 runs until exit")
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--screenshot", help="Save an overview image at exit")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps cannot be negative")
    if args.newton_solver is not None and args.backend != "n":
        parser.error("--newton-solver requires --backend n")
    scene_kwargs = {"newton_solver": args.newton_solver} if args.newton_solver else {}

    backend = {"g": "genesis", "m": "mujoco", "n": "newton"}[args.backend]
    sim = Unisis(
        backend=backend,
        service=load_default()["service"] if args.client else None,
        device=Device.GPU if args.gpu else Device.CPU,
    )
    try:
        sim.initialize()
        sim.start_sync()
        sim.add_entity({"type": "plane"})
        robot = sim.add_entity({"type": "urdf", "file": FR3_URDF, "use_fixed_base": True})
        target = sim.add_entity({
            "type": "box", "size": [0.05] * 3, "position": [0.5, 0, 0.3],
            "gravity_compensation": 1.0, "surface_color": [0.9, 0.2, 0.2],
            "collision": False,
        })
        sim.create_scene(
            auto_build=False,
            camera=CameraConfig(camera_pos=(0, -3.5, 2.5), camera_lookat=(0, 0, 0.5),
                                camera_fov=40, max_FPS=60),
            sim_options=SimOptionsConfig(dt=DT, substeps=1, gravity=(0, 0, -9.81)),
            rigid_options=RigidOptionsConfig(
                iterations=100, ls_iterations=100, noslip_iterations=5,
                constraint_timeconst=0.01, tolerance=1e-6, dt=DT,
                enable_collision=True, enable_joint_limit=True, max_collision_pairs=1024,
            ),
            show_viewer=args.vis,
            enable_unity_sync=args.client,
            **scene_kwargs,
        )
        camera = None
        if args.screenshot:
            from examples._capture import add_camera

            camera = add_camera(sim, (1.6, -1.6, 1.25), (0.25, 0, 0.35))
        sim.build_scene(sync_entity_pose=True)
        indices = robot.get_joint_indices(list(JOINTS_FR3))
        if len(indices) != 9 or robot.get_link(EE_LINK) is None:
            raise RuntimeError("FR3 model is missing required joints or end-effector link")
        robot.set_dofs_position(FR3_INITIAL_POSE, indices)
        robot.set_joint_gains(
            [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
            [450, 450, 350, 350, 200, 200, 200, 10, 10], indices,
        )
        step = 0
        while args.steps == 0 or step < args.steps:
            started = time.monotonic()
            if args.vis and not sim.is_interactive_viewer_running():
                break
            phase = 2 * math.pi * 0.6 * step * DT
            position = [0.5, 0.2 * math.sin(phase), 0.15 + 0.15 * (1 - math.cos(phase))]
            target.set_position(position)
            target.set_velocity([0, 0, 0])
            target.sync_to_backend()
            q, *_ = robot.inverse_kinematics(
                position, EE_LINK, init_qpos=np.asarray(robot.get_dof_positions()).reshape(-1),
            )
            q = np.asarray(q).reshape(-1)
            if q.size <= max(indices) or not np.isfinite(q).all():
                raise RuntimeError(f"Invalid IK solution at step {step}: {q}")
            robot.control_joint_positions(q[indices], joint_indices=indices)
            simulation_substep(sim, backend=backend, substep_index=0, substeps_per_policy_frame=1)
            step += 1
            if args.vis or args.client:
                time.sleep(max(0, DT - (time.monotonic() - started)))
        if camera is not None:
            from examples._capture import save_camera

            save_camera(sim, camera, args.screenshot)
        print(f"Franka IK completed {step} steps on {backend}")
    finally:
        sim.stop_sync()
        sim.close_scene()


if __name__ == "__main__":
    main()
