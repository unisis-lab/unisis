"""
Franka: entry-level Unisis example. Syncs with Unity by default; mesh/EE handled by engine.
Usage: uv run python examples/unisis_example/franka_demo.py -v --cpu
"""

import argparse

import numpy as np

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root, resolve_asset_path_preset

_root = get_example_root(__file__)

# ---------- Config (edit here; sync host/port in unisis/config.yaml) ----------
JOINTS_NAME = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "finger_joint1",
    "finger_joint2",
)

# Joint target poses for position control (Unisis API)
POSE_FIRST = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.04])
POSE_SECOND = np.array([-1.0, 0.8, 1.0, -2.0, 1.0, 0.5, -0.5, 0.04, 0.04])
POSE_ZERO = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

RESET_STEPS = 500
RESET_PHASE_STEPS = (166, 167, 167)  # three reset phases
MAIN_LOOP_STEPS = 500_000  # ~16+ min @ dt=0.002; start Unity then observe
ACTION_SWITCH_INTERVAL = 10_000  # switch pose every 10k steps


def main():
    parser = argparse.ArgumentParser(description="Franka Unisis example")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (enabled by default)",
    )
    args = parser.parse_args()

    cfg = load_default()
    service = cfg["service"] if args.client else None
    if not args.client:
        print(
            "[Unity] Sync disabled with --no-client; remove it and start this demo first, then run Unity."
        )

    sim = Unisis(
        backend="genesis",
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    franka_file = resolve_asset_path_preset("franka", project_root=_root)
    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    franka_entity = sim.add_entity({"type": "mjcf", "file": franka_file})
    target_entity = sim.add_entity(
        {
            "type": "box",
            "position": [0.5, 0.0, 0.15],
            "size": [0.04, 0.04, 0.04],
            "collision": False,
            "gravity_compensation": 1.0,
            "surface_color": [1, 0.5, 0.5],
        }
    )
    sim.set_ee_tracking(franka_entity, target_entity, ee_link_name="hand")

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(0, -3.5, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=0.002, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        ),
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )
    sim.build_scene(sync_entity_pose=True)

    if franka_entity.get_joint_count() == 0:
        raise RuntimeError("Franka entity has no joints after build (check model)")

    motors_dof_idx = franka_entity.get_joint_indices(JOINTS_NAME)
    franka_entity.set_joint_gains(
        np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
        np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
        motors_dof_idx,
    )
    franka_entity.set_joint_force_range(
        np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
        np.array([87, 87, 87, 87, 12, 12, 12, 100, 100]),
        motors_dof_idx,
    )

    # Reset: cycle through three poses
    reset_poses = [POSE_FIRST, POSE_SECOND, POSE_ZERO]
    phase_ends = [
        RESET_PHASE_STEPS[0],
        RESET_PHASE_STEPS[0] + RESET_PHASE_STEPS[1],
        RESET_STEPS,
    ]
    print(f"[Reset] {RESET_STEPS} steps, 3 poses")
    for i in range(RESET_STEPS):
        pose_idx = next(j for j, end in enumerate(phase_ends) if i < end)
        franka_entity.control_joint_positions(
            reset_poses[pose_idx].tolist(), joint_indices=motors_dof_idx
        )
        sim.step()

    # Main loop: switch pose every ACTION_SWITCH_INTERVAL (first -> second -> zero -> first ...)
    poses = [POSE_FIRST, POSE_SECOND, POSE_ZERO]
    pose_names = ["first", "second", "zero"]
    phase = 0
    print(
        f"[Main] {MAIN_LOOP_STEPS} steps, switch every {ACTION_SWITCH_INTERVAL} steps"
    )
    try:
        for i in range(MAIN_LOOP_STEPS):
            if i > 0 and i % ACTION_SWITCH_INTERVAL == 0:
                phase = (phase + 1) % len(poses)
                print(f"[Main] Step {i} -> pose: {pose_names[phase]}")
            franka_entity.control_joint_positions(
                poses[phase].tolist(), joint_indices=motors_dof_idx
            )
            sim.step()
            if (i + 1) % 1000 == 0:
                print(f"Step {i + 1}/{MAIN_LOOP_STEPS}")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
