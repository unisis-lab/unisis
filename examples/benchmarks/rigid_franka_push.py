"""Unisis rigid-body demo: a Franka hand pushes a cube with a fixed IK trajectory."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-B", "--n-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=800)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Use CPU (default).")
    device_group.add_argument("--gpu", action="store_true", help="Use GPU.")
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show the Genesis viewer."
    )
    args = parser.parse_args()
    if args.n_envs < 1 or args.steps < 1:
        parser.error("--n-envs and --steps must be positive")

    import genesis as gs
    import numpy as np
    from genesis.utils.misc import tensor_to_array

    from unisis import Unisis
    from unisis.engine.config import (
        Device,
        RigidOptionsConfig,
        SimOptionsConfig,
    )

    try:
        import quadrants as runtime
    except ImportError:
        import taichi as runtime

    sim = Unisis(
        backend="genesis", device=Device.GPU if args.gpu else Device.CPU, service=None
    )
    sim.initialize(precision="32", logging_level="warning")
    try:
        ground = sim.add_entity({"id": "ground", "type": "plane"})
        franka = sim.add_entity(
            {
                "id": "franka",
                "type": "mjcf",
                "file": "xml/franka_emika_panda/panda.xml",
            }
        )
        cube = sim.add_entity(
            {
                "id": "cube",
                "type": "box",
                "size": [0.06, 0.06, 0.06],
                "position": [0.50, 0.0, 0.03],
                "density": 500.0,
                "collision": True,
                "surface_color": [0.9, 0.4, 0.25],
            }
        )
        sim.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.7, -1.8, 1.0),
                camera_lookat=(0.55, 0.0, 0.12),
                camera_fov=45,
            ),
            sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, -9.81)),
            rigid_options=RigidOptionsConfig(box_box_detection=True),
            show_viewer=args.vis,
            enable_unity_sync=False,
            add_default_ground=False,
        )
        sim.build_scene(
            sync_entity_pose=True, n_envs=args.n_envs, env_spacing=(1.0, 1.0)
        )
        runtime.sync()

        def positions() -> np.ndarray:
            value = cube.backend_entity.get_pos()
            if hasattr(value, "cpu"):
                value = value.cpu()
            if hasattr(value, "numpy"):
                value = value.numpy()
            return np.asarray(value, dtype=np.float64).reshape(-1, 3)

        start_pos = positions()
        arm_dofs = np.arange(7)
        finger_dofs = np.arange(7, 9)
        franka_backend = franka.backend_entity
        franka_backend.set_qpos([0, -0.4, 0, -2, 0, 1.6, 0.785, 0, 0])

        # Seed each IK solve from its predecessor to keep one continuous branch.
        # A closed gripper pushes the cube's center; its fingertips stay above the floor.
        path = []
        max_ik_error = 0.0
        for x in np.linspace(0.38, 0.65, 40):
            q, error = franka.inverse_kinematics(
                target_pos=[float(x), 0.0, 0.15],
                ee_link_name="hand",
                target_quat=[0.0, 1.0, 0.0, 0.0],
                init_qpos=tensor_to_array(franka_backend.get_qpos()),
                return_error=True,
            )
            max_ik_error = max(
                max_ik_error,
                float(np.linalg.norm(tensor_to_array(error)[..., :3], axis=-1).max()),
            )
            if not np.isfinite(q).all() or max_ik_error > 0.002:
                raise RuntimeError("Push trajectory IK failed its position tolerance.")
            q = np.asarray(q).copy()
            q[7:9] = 0.0
            franka_backend.set_qpos(q)
            path.append(q[:7])
        path = np.asarray(path)

        # Start at the safe pre-push pose rather than swinging down from a different pose.
        franka_backend.set_qpos(np.r_[path[0], 0.0, 0.0])
        franka_backend.control_dofs_position(path[0], arm_dofs)
        franka_backend.control_dofs_position([0.0, 0.0], finger_dofs)
        ee_links = [
            franka_backend.get_link(name)
            for name in ("hand", "left_finger", "right_finger")
        ]
        ee_link_indices = [link.idx for link in ee_links]
        finger_link_indices = [link.idx for link in ee_links[1:]]
        movable_link_indices = [
            link.idx for link in franka_backend.links if not link.is_fixed
        ]
        touched_cube = np.zeros(args.n_envs, dtype=bool)
        touched_ground = False
        robot_touched_ground = False
        min_gripper_z = float("inf")
        max_cube_z = float(start_pos[:, 2].max())
        sim.step()  # Compile the step path before measuring.
        runtime.sync()
        started = time.perf_counter()
        approach_steps = max(1, args.steps // 5)
        sweep_steps = max(1, args.steps * 3 // 5)
        for step in range(args.steps):
            progress = np.clip((step - approach_steps + 1) / sweep_steps, 0.0, 1.0)
            waypoint = progress * (len(path) - 1)
            index = min(int(waypoint), len(path) - 2)
            blend = waypoint - index
            q_target = path[index] * (1.0 - blend) + path[index + 1] * blend
            franka_backend.control_dofs_position(q_target, arm_dofs)
            sim.step()
            # Displacement alone cannot distinguish a push from a collision or a launch.
            contacts = franka_backend.get_contacts(
                with_entity=cube.backend_entity, is_padded=True
            )
            finger_contact = np.isin(
                tensor_to_array(contacts["link_a"]), finger_link_indices
            ) | np.isin(tensor_to_array(contacts["link_b"]), finger_link_indices)
            touched_cube |= (
                (finger_contact & tensor_to_array(contacts["valid_mask"]))
                .reshape(args.n_envs, -1)
                .any(axis=1)
            )
            contacts = franka_backend.get_contacts(
                with_entity=ground.backend_entity, is_padded=True
            )
            ee_contact = np.isin(tensor_to_array(contacts["link_a"]), ee_link_indices)
            ee_contact |= np.isin(tensor_to_array(contacts["link_b"]), ee_link_indices)
            touched_ground |= bool(
                (ee_contact & tensor_to_array(contacts["valid_mask"])).any()
            )
            moving_contact = np.isin(
                tensor_to_array(contacts["link_a"]), movable_link_indices
            ) | np.isin(tensor_to_array(contacts["link_b"]), movable_link_indices)
            robot_touched_ground |= bool(
                (moving_contact & tensor_to_array(contacts["valid_mask"])).any()
            )
            for link in ee_links:
                bounds = tensor_to_array(link.get_AABB()).reshape(-1, 2, 3)
                min_gripper_z = min(min_gripper_z, float(bounds[:, 0, 2].min()))
            max_cube_z = max(max_cube_z, float(positions()[:, 2].max()))
        runtime.sync()
        elapsed = time.perf_counter() - started

        final_pos = positions()
        displacement = np.linalg.norm(final_pos - start_pos, axis=1)
        finite = bool(np.isfinite(final_pos).all())
        above_ground = bool(np.all(final_pos[:, 2] > -0.02))
        moved = bool(np.all(final_pos[:, 0] - start_pos[:, 0] >= 0.05))
        kept_low = max_cube_z < 0.08
        clear_of_ground = not robot_touched_ground and min_gripper_z > 0.01
        print(
            f"rigid_franka_push: backend=genesis device={gs.device} n_envs={args.n_envs} "
            f"steps={args.steps} elapsed={elapsed:.3f}s "
            f"env_fps={args.steps / elapsed:.1f} total_fps={args.steps * args.n_envs / elapsed:.1f}"
        )
        print(
            f"cube_displacement_mean={displacement.mean():.3f}m "
            f"cube_x_range=[{final_pos[:, 0].min():.3f}, {final_pos[:, 0].max():.3f}] "
            f"finite={finite} above_ground={above_ground} moved={moved} "
            f"cube_contact={bool(touched_cube.all())} gripper_ground_contact={touched_ground} "
            f"robot_ground_contact={robot_touched_ground} "
            f"min_gripper_z={min_gripper_z:.3f}m max_cube_z={max_cube_z:.3f}m "
            f"max_ik_error={max_ik_error:.6f}m"
        )
        if not (
            finite
            and above_ground
            and moved
            and touched_cube.all()
            and clear_of_ground
            and kept_low
        ):
            raise RuntimeError(
                "Franka push check failed: require cube contact, forward motion, and floor clearance."
            )
    finally:
        sim.close_scene(sync_state=False)


if __name__ == "__main__":
    main()
