"""
G1 upper body (dual arms) demo: g1_dual_arm simulation under Unisis; optional 'chest-front moving target + inverse kinematics tracking' to guide arm touching.

1) Unisis motion inverse kinematics (IK) encapsulation:
   - Encapsulated: entity.inverse_kinematics(target_pos, ee_link_name, target_quat=None, **kwargs)
   - Given target point target_pos [x,y,z], end-effector link name ee_link_name, can pass dofs_idx_local, init_qpos, etc.;
   - Returns (q, err) or q, used for control_joint_positions / control_dofs_position, to make the specified end-effector attempt to touch the target.
   - See unisis/scene/entities/genesis_entity.py and unisis/engine/commands/handler/target_tracking.py.

2) This demo: a target object smoothly translates left-right in front of the chest, right hand tracks the target through IK, achieving guided arm touch area change.
Usage: uv run python -m examples.robot.ik.g1_dual_arm_ik -v --cpu [--no-ik disable IK tracking]
"""

import argparse
import math
import time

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

_root = get_example_root(__file__, path_depth=3)

# ---------- Config ----------
SIM_DT = 0.02
# Upper body without legs, base fixed; place higher to simulate table/support height
G1_DUAL_ARM_BASE_Z = 0.3
# Chest front moving target: distance, left-right amplitude(m), angular frequency(rad/s); vertical from low to high for easy hand observation
TARGET_DISTANCE_X = 0.4
TARGET_AMP_Y = 0.25
TARGET_OMEGA = 2.0 * math.pi * 0.1  # Speed halved (original 0.2 Hz -> 0.1 Hz)
TARGET_Z_LOW = 0.4
TARGET_Z_HIGH = 0.65
# Right hand end link name (for IK)
RIGHT_EE_LINK = "right_wrist_yaw_link"


def get_arm_joint_names_and_pose():
    """
    14 revolute joints in g1_dual_arm.urdf: left/right shoulder(3)+elbow(1)+wrist(3); names consistent with URDF (with _joint suffix).
    Returns (joint_names, default_pose).
    """
    names = [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ]
    # Default pose: arms naturally hanging slightly open, elbows slightly bent (close to arm default angles in g1_policy_runner)
    default_pose = [
        0.0,
        0.0,
        0.0,
        -0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.5,
        0.0,
        0.0,
        0.0,
    ]
    return names, default_pose


def main():
    parser = argparse.ArgumentParser(
        description="G1 upper body (g1_dual_arm) Unisis example, no policy"
    )
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "n", "m"),
        default="g",
        metavar="g|n|m",
        help="g=Genesis, n=Newton, m=MuJoCo (default: g)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Max simulation steps (0 = run until Ctrl+C)",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (enabled by default)",
    )
    parser.add_argument(
        "--no-ik",
        dest="ik",
        action="store_false",
        default=True,
        help="Disable IK tracking (only hold default pose)",
    )
    args = parser.parse_args()

    backend = {"g": "genesis", "n": "newton", "m": "mujoco"}[args.backend]
    cfg = load_default()
    service = cfg["service"] if args.client else None
    if not args.client:
        print(
            "[Unity] Sync disabled with --no-client; remove it and start this demo first, then run Unity."
        )

    sim = Unisis(
        backend=backend,
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    g1_dual_arm_urdf = resolve_asset_path_preset("g1_dual_arm", project_root=_root)
    # fixed=True: base fixed in world frame, upper body won't fall or lean forward (Genesis URDF baselink fixed option)
    entity = sim.add_entity(
        {
            "type": "urdf",
            "file": g1_dual_arm_urdf,
            "position": [0.0, 0.0, G1_DUAL_ARM_BASE_Z],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "prioritize_urdf_material": True,
            "fixed": True,
        }
    )
    # Chest front moving target: small box, gravity compensation for smooth translation on each step set_position
    target_entity = None
    if args.ik:
        target_entity = sim.add_entity(
            {
                "type": "box",
                "size": [0.05, 0.05, 0.05],
                "position": [
                    TARGET_DISTANCE_X,
                    0.0,
                    (TARGET_Z_LOW + TARGET_Z_HIGH) * 0.5,
                ],
                "gravity_compensation": 1.0,
                "surface_color": [0.9, 0.2, 0.2],
                "tags": ["hidden"],
            }
        )

    rigid = RigidOptionsConfig(
        iterations=100,
        ls_iterations=100,
        noslip_iterations=5,
        constraint_timeconst=0.01,
        tolerance=1e-6,
    )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.0, -2.0, 1.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=50,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=rigid,
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )
    sim.build_scene(sync_entity_pose=True)

    if entity.get_joint_count() == 0:
        print("[ERROR] g1_dual_arm has no joints (backend not ready?)")
        return

    arm_names, default_pose = get_arm_joint_names_and_pose()
    # Joint names in URDF may have _joint suffix, get_joint_indices will do matching
    motors_dof_idx = entity.get_joint_indices(arm_names)
    if len(motors_dof_idx) != 14:
        print(
            f"[WARNING] Expected 14 arm joints, got {len(motors_dof_idx)}; continuing with available."
        )
    if not motors_dof_idx:
        print("[ERROR] No arm revolute joints found")
        return

    # Only control joints that can be resolved, pose truncated to corresponding length
    n = len(motors_dof_idx)
    pose = (default_pose + [0.0] * 14)[:n]

    # Optional: set PD and force limits for easier pose maintenance
    try:
        kp = [500.0] * n
        kv = [50.0] * n
        entity.set_joint_gains(kp, kv, motors_dof_idx)
        entity.set_joint_force_range([-50.0] * n, [50.0] * n, motors_dof_idx)
    except Exception as e:
        print(f"[WARNING] set_joint_gains/force_range not supported: {e}")

    entity.set_dofs_position(pose, motors_dof_idx)

    # Right arm 7 joints correspond to entity local dof indices 7..13 (for IK dofs_idx_local)
    right_arm_dof_indices = list(range(7, min(14, n)))
    use_ik = args.ik and target_entity is not None and len(right_arm_dof_indices) == 7
    if args.ik and not use_ik and target_entity is not None:
        print(
            "[WARNING] IK enabled but right_arm_dof_indices != 7, skipping IK tracking."
        )
    if use_ik:
        # Confirm end-effector link exists
        if entity.get_link(RIGHT_EE_LINK) is None:
            use_ik = False
            print(f"[WARNING] EE link '{RIGHT_EE_LINK}' not found, IK disabled.")
        else:
            print(
                f"[INFO] IK tracking: right arm -> target at {TARGET_DISTANCE_X}m front, Y=±{TARGET_AMP_Y}m, Z={TARGET_Z_LOW}~{TARGET_Z_HIGH}m."
            )

    step_count = 0
    print(
        "[INFO] g1_dual_arm loaded. Ctrl+C to exit."
        + (" (IK tracking on)" if use_ik else " (hold pose only)")
    )
    try:
        while True:
            if use_ik and target_entity is not None:
                t = step_count * SIM_DT
                # Y left-right translation; Z from low to high then back to low (0.5+0.5*sin(ωt-π/2) makes first half cycle go from low to high)
                z_frac = 0.5 + 0.5 * math.sin(TARGET_OMEGA * t - math.pi / 2)
                target_z = TARGET_Z_LOW + (TARGET_Z_HIGH - TARGET_Z_LOW) * z_frac
                target_pos = [
                    TARGET_DISTANCE_X,
                    TARGET_AMP_Y * math.sin(TARGET_OMEGA * t),
                    target_z,
                ]
                target_entity.set_position(target_pos)
                target_entity.set_velocity(
                    [0.0, 0.0, 0.0]
                )  # Prevent physics step from integrating position with velocity
                target_entity.sync_to_backend()  # Ensure position/velocity pushed to backend, then step and send state
                try:
                    current_qpos = entity.get_dof_positions(motors_dof_idx)
                    if current_qpos is not None:
                        current_qpos = np.asarray(current_qpos).flatten()
                    else:
                        current_qpos = np.array(pose)
                    result = entity.inverse_kinematics(
                        target_pos,
                        RIGHT_EE_LINK,
                        dofs_idx_local=right_arm_dof_indices,
                        init_qpos=current_qpos[:n] if len(current_qpos) >= n else None,
                    )
                    q = np.asarray(result[0], dtype=np.float64).flatten()
                    if len(q) >= n:
                        entity.control_joint_positions(q[:n].tolist(), motors_dof_idx)
                    else:
                        entity.control_joint_positions(pose, motors_dof_idx)
                except Exception as e:
                    if step_count % 50 == 0:
                        print(f"[WARNING] IK step failed: {e}")
                    entity.control_joint_positions(pose, motors_dof_idx)
            else:
                entity.control_joint_positions(pose, motors_dof_idx)
            sim.step()
            step_count += 1
            if args.steps > 0 and step_count >= args.steps:
                break
            time.sleep(SIM_DT)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
