"""
Unitree R1 humanoid robot demo: load R1 model from unitree_ros/r1_description, fixed base standing.
Optional: red IK guide cube + right arm end-effector inverse kinematics tracking.

Usage: uv run python -m examples.robot.ik.r1_ik -v --cpu [--no-ik disable red cube and right arm IK]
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

# R1 links that can be colored separately (full list see assets/r1_description/r1_links.py)
R1_HEAD_LINKS = ("head_pitch_link", "head_yaw_link")
R1_WAIST_LINKS = ("waist_roll_link", "waist_yaw_link")
R1_HAND_LINKS = ("left_wrist_roll_link", "right_wrist_roll_link")  # Palm/wrist end
R1_FOOT_LINKS = (
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
)  # Sole/ankle

_root = get_example_root(__file__, path_depth=3)

SIM_DT = 0.002

# ---------- Top switches for easy toggling ----------
ENABLE_IK = True  # Whether to enable red cube + right arm IK tracking
ROBOT_STATIC = True  # Whether robot is static (True=no physics/no control, model stays still; False=participates in physics/controllable)

# Model scale factor, can be changed
R1_SCALE = 1.0
# Base height (pelvis z): lift up so feet stand on ground z=0, can fine-tune per model
R1_BASE_HEIGHT = 0.73

# Right-arm IK target trajectory at chest height.
TARGET_DISTANCE_X = 0.30 * R1_SCALE
# R1's right arm is on the -Y side.
TARGET_AMP_Y_OFFSET = -0.50 * R1_SCALE  # Right side, pull fully to the right
TARGET_AMP_Y_RANGE = 0.40 * R1_SCALE  # Right side swing range increased
# Red cube movement speed (Hz): change this to change how fast cube moves, currently 3x original
TARGET_SPEED_HZ = 1.05
TARGET_OMEGA = 2.0 * math.pi * TARGET_SPEED_HZ
# Target height: 0.9–1.15 m; pelvis height is approximately 0.73 m.
TARGET_Z_LOW = 0.90 * R1_SCALE
TARGET_Z_HIGH = 1.15 * R1_SCALE
R1_RIGHT_ARM_EE_LINK = "right_wrist_roll_link"
R1_RIGHT_ARM_JOINT_NAMES = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
)
R1_RIGHT_ARM_POSE_FALLBACK = [0.0, 0.0, 0.0, 0.0, 0.0]

# Head rotation parameters
HEAD_YAW_JOINT_NAME = "head_yaw_joint"
HEAD_PITCH_JOINT_NAME = "head_pitch_joint"
HEAD_LINK_NAME = "head_yaw_link"  # Head link, used to get position


def compute_head_angles_to_target(head_pos, target_pos):
    """
    Calculate the angles the head needs to rotate to face the target position

    Args:
        head_pos: head position [x, y, z]
        target_pos: target position [x, y, z]

    Returns:
        (yaw_angle, pitch_angle): yaw and pitch angles (radians)
        According to R1 URDF definition:
        - head_yaw_joint: axis="0 0 1" (around z-axis, left-right rotation)
        - head_pitch_joint: axis="0 1 0" (around y-axis, up-down rotation)
    """
    # Calculate direction vector from head to target
    direction = np.array(target_pos) - np.array(head_pos)

    # Calculate distance
    distance = np.linalg.norm(direction)
    if distance < 1e-6:
        return 0.0, 0.0

    # Normalize direction vector
    direction = direction / distance

    # Calculate yaw angle (left-right rotation, around z-axis)
    # In robot coordinate system: X forward, Y left, Z up
    # yaw = atan2(y, x) represents left-right rotation
    yaw_angle = math.atan2(direction[1], direction[0])

    # Calculate pitch angle (up-down rotation, around y-axis)
    # pitch = -atan2(z, sqrt(x^2 + y^2)) represents up-down rotation
    # Negative sign because pitch positive direction is usually looking down (z decreases)
    xy_distance = math.sqrt(direction[0] ** 2 + direction[1] ** 2)
    if xy_distance < 1e-6:
        # If target is directly above or below
        pitch_angle = -math.copysign(math.pi / 2, direction[2])
    else:
        pitch_angle = -math.atan2(direction[2], xy_distance)

    return yaw_angle, pitch_angle


def main():
    parser = argparse.ArgumentParser(description="Unitree R1 Unisis example")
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
        help="Disable Unity sync",
    )
    parser.add_argument(
        "--no-ik",
        dest="ik",
        action="store_false",
        default=True,
        help="Do not show red IK cube and do not perform right arm inverse kinematics",
    )
    args = parser.parse_args()

    backend = {"g": "genesis", "n": "newton", "m": "mujoco"}[args.backend]
    cfg = load_default()
    sim = Unisis(
        backend=backend,
        service=cfg["service"] if args.client else None,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    entity = sim.add_entity(
        {
            "type": "urdf",
            "file": resolve_asset_path_preset("r1", project_root=_root),
            "position": [0.0, 0.0, R1_BASE_HEIGHT],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "prioritize_urdf_material": True,
            "fixed": True,  # Base fixed; whether "stationary" determined by ROBOT_STATIC (no joint control sent when static)
            "scale": R1_SCALE,
        }
    )

    target_entity = None
    if ENABLE_IK and args.ik:
        target_entity = sim.add_entity(
            {
                "type": "box",
                "size": [0.05 * R1_SCALE, 0.05 * R1_SCALE, 0.05 * R1_SCALE],
                "position": [
                    TARGET_DISTANCE_X,
                    TARGET_AMP_Y_OFFSET + 0.5 * TARGET_AMP_Y_RANGE,
                    (TARGET_Z_LOW + TARGET_Z_HIGH) * 0.5,
                ],
                "gravity_compensation": 1.0,
                "surface_color": [0.9, 0.2, 0.2],
                "collision": False,
                "tags": ["hidden"],
            }
        )

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.5 * R1_SCALE, -2.5 * R1_SCALE, 1.5 * R1_SCALE),
            camera_lookat=(0.0, 0.0, 0.5 * R1_SCALE),
            camera_fov=50,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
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

    # Set link colors before mesh export.
    BLACK = [0.1, 0.1, 0.1, 1.0]
    for link_name in R1_HEAD_LINKS + R1_WAIST_LINKS + R1_HAND_LINKS + R1_FOOT_LINKS:
        try:
            sim.set_link_color(entity, link_name, BLACK)
        except Exception:
            pass

    n_joints = entity.get_joint_count()
    if n_joints == 0:
        print("[ERROR] R1 has no joints")
        return

    arm_dof_idx = entity.get_joint_indices(R1_RIGHT_ARM_JOINT_NAMES)
    n_arm = len(arm_dof_idx) if arm_dof_idx else 0
    arm_set = set(arm_dof_idx) if arm_dof_idx else set()

    # Get head joint indices
    head_yaw_dof_idx = entity.get_joint_indices([HEAD_YAW_JOINT_NAME])
    head_yaw_idx = (
        head_yaw_dof_idx[0] if head_yaw_dof_idx and len(head_yaw_dof_idx) > 0 else None
    )

    head_pitch_dof_idx = entity.get_joint_indices([HEAD_PITCH_JOINT_NAME])
    head_pitch_idx = (
        head_pitch_dof_idx[0]
        if head_pitch_dof_idx and len(head_pitch_dof_idx) > 0
        else None
    )

    if head_yaw_idx is not None:
        try:
            entity.set_joint_gains([800.0], [80.0], [head_yaw_idx])
        except Exception:
            pass

    if head_pitch_idx is not None:
        try:
            entity.set_joint_gains([800.0], [80.0], [head_pitch_idx])
        except Exception:
            pass

    # Static mode: pin joints to be locked at initial pose every frame. If IK enabled, only pin "non-right-hand" joints, leave right hand to IK.
    static_pose: list = []
    static_dof_idx: list = []
    if ROBOT_STATIC:
        raw = entity.get_dof_positions(None)
        full_pose = (
            np.asarray(raw).flatten().tolist() if raw is not None else [0.0] * n_joints
        )
        if len(full_pose) != n_joints:
            full_pose = [0.0] * n_joints
        # Excluded joints: right hand (if IK enabled) and head joints (yaw and pitch)
        excluded_set = set()
        if ENABLE_IK and args.ik and target_entity is not None and n_arm >= 5:
            excluded_set.update(arm_set)
        if head_yaw_idx is not None:
            excluded_set.add(head_yaw_idx)
        if head_pitch_idx is not None:
            excluded_set.add(head_pitch_idx)

        if excluded_set:
            # Only pin joints outside the exclusion set
            static_dof_idx = [i for i in range(n_joints) if i not in excluded_set]
            static_pose = [full_pose[i] for i in static_dof_idx]
        else:
            static_dof_idx = list(range(n_joints))
            static_pose = full_pose
        if static_dof_idx:
            try:
                entity.set_joint_gains(
                    [1000.0] * len(static_dof_idx),
                    [100.0] * len(static_dof_idx),
                    static_dof_idx,
                )
            except Exception:
                pass

    use_ik = ENABLE_IK and args.ik and target_entity is not None
    if use_ik and (not arm_dof_idx or len(arm_dof_idx) < 5):
        use_ik = False
        print(
            "[WARNING] Right arm joints not fully found, IK disabled, only show red cube."
        )
    try:
        if entity.get_link(R1_RIGHT_ARM_EE_LINK) is None:
            raise LookupError("missing")
    except Exception:
        if use_ik:
            use_ik = False
            print("[WARNING] right_wrist_roll_link not found, IK disabled.")

    if use_ik and n_arm >= 5:
        try:
            entity.set_joint_gains([800.0] * n_arm, [80.0] * n_arm, arm_dof_idx)
        except Exception:
            pass
        entity.set_dofs_position(R1_RIGHT_ARM_POSE_FALLBACK, arm_dof_idx)

    if ROBOT_STATIC and use_ik:
        print(
            "[INFO] R1 loaded (static + IK: pin all except right hand, right hand follows red cube). Ctrl+C to exit."
        )
    elif ROBOT_STATIC:
        print(
            "[INFO] R1 loaded (static mode: pin all joints every frame). Ctrl+C to exit."
        )
    elif use_ik:
        print(
            "[INFO] R1 red IK cube + right arm inverse kinematics tracking. Ctrl+C to exit."
        )
    else:
        print("[INFO] R1 loaded. Ctrl+C to exit.")

    step_count = 0
    # Variables for smooth head rotation
    current_head_yaw = 0.0
    current_head_pitch = 0.0
    HEAD_SMOOTH_FACTOR = (
        0.1  # Smooth factor, smaller value = smoother but slower response
    )

    try:
        while True:
            if target_entity is not None:
                t = step_count * SIM_DT
                z_frac = 0.5 + 0.5 * math.sin(TARGET_OMEGA * t - math.pi / 2)
                target_z = TARGET_Z_LOW + (TARGET_Z_HIGH - TARGET_Z_LOW) * z_frac
                # Y uses 0.5+0.5*sin to keep entire trajectory on right side [OFFSET, OFFSET+RANGE]
                y_frac = 0.5 + 0.5 * math.sin(TARGET_OMEGA * t)
                target_y = TARGET_AMP_Y_OFFSET + TARGET_AMP_Y_RANGE * y_frac
                target_pos = [TARGET_DISTANCE_X, target_y, target_z]
                target_entity.set_position(target_pos)
                target_entity.set_velocity([0.0, 0.0, 0.0])
                target_entity.sync_to_backend()

            if use_ik and target_entity is not None and n_arm >= 5:
                try:
                    current_full = entity.get_dof_positions(None)
                    current_full = (
                        np.asarray(current_full).flatten()
                        if current_full is not None
                        else np.zeros(entity.get_joint_count())
                    )
                    n_total = len(current_full)
                    init_q = current_full.reshape(1, n_total).astype(np.float64)
                    result = entity.inverse_kinematics(
                        target_pos,
                        R1_RIGHT_ARM_EE_LINK,
                        dofs_idx_local=list(arm_dof_idx),
                        init_qpos=init_q,
                    )
                    q_full = np.asarray(result[0], dtype=np.float64).flatten()
                    if len(q_full) >= n_total:
                        q_arm = [float(q_full[i]) for i in arm_dof_idx]
                    elif len(q_full) >= n_arm:
                        q_arm = q_full[:n_arm].tolist()
                    else:
                        q_arm = R1_RIGHT_ARM_POSE_FALLBACK
                    entity.control_joint_positions(q_arm[:n_arm], arm_dof_idx)
                except Exception as e:
                    if step_count % 500 == 0:
                        print(f"[WARNING] IK failed: {e}")
                    entity.control_joint_positions(
                        R1_RIGHT_ARM_POSE_FALLBACK, arm_dof_idx
                    )

            # Control head to face the cube (if cube exists)
            if target_entity is not None and head_yaw_idx is not None:
                try:
                    # Get head link position
                    head_pos = None
                    try:
                        # Try to get link position from backend
                        if hasattr(entity, "_backend") and hasattr(
                            entity._backend, "get_link"
                        ):
                            backend_link = entity._backend.get_link(HEAD_LINK_NAME)
                            if backend_link is not None and hasattr(
                                backend_link, "get_pos"
                            ):
                                pos = backend_link.get_pos()
                                # Handle tensor format
                                if hasattr(pos, "cpu"):
                                    pos = pos.cpu()
                                if hasattr(pos, "numpy"):
                                    pos = pos.numpy()
                                if hasattr(pos, "flatten"):
                                    pos = pos.flatten()
                                if len(pos.shape) > 1:
                                    pos = pos[0]
                                if len(pos) >= 3:
                                    head_pos = pos[:3].tolist()
                    except Exception:
                        pass

                    # If backend get fails, try to get from link info dict
                    if head_pos is None:
                        head_link_info = entity.get_link(HEAD_LINK_NAME)
                        if head_link_info is not None:
                            # Check if it's dict type
                            if (
                                isinstance(head_link_info, dict)
                                and "position" in head_link_info
                            ):
                                head_pos = head_link_info["position"]
                            # If RigidLink object, try direct get_pos call
                            elif hasattr(head_link_info, "get_pos"):
                                try:
                                    pos = head_link_info.get_pos()
                                    if hasattr(pos, "cpu"):
                                        pos = pos.cpu()
                                    if hasattr(pos, "numpy"):
                                        pos = pos.numpy()
                                    if hasattr(pos, "flatten"):
                                        pos = pos.flatten()
                                    if len(pos.shape) > 1:
                                        pos = pos[0]
                                    if len(pos) >= 3:
                                        head_pos = pos[:3].tolist()
                                except Exception:
                                    pass

                    # If cannot get head position, use robot base position (approximation)
                    if head_pos is None:
                        # Use robot base position + head height estimate (from pelvis to head about 0.4m)
                        head_pos = [0.0, 0.0, R1_BASE_HEIGHT + 0.4]

                    # Calculate target angle for head rotation
                    target_yaw, target_pitch = compute_head_angles_to_target(
                        head_pos, target_pos
                    )

                    # Smooth interpolation to target angle
                    current_head_yaw = current_head_yaw + HEAD_SMOOTH_FACTOR * (
                        target_yaw - current_head_yaw
                    )
                    current_head_pitch = current_head_pitch + HEAD_SMOOTH_FACTOR * (
                        target_pitch - current_head_pitch
                    )

                    # Control head yaw joint
                    entity.control_joint_positions([current_head_yaw], [head_yaw_idx])

                    # Control head pitch joint (if exists)
                    if head_pitch_idx is not None:
                        entity.control_joint_positions(
                            [current_head_pitch], [head_pitch_idx]
                        )
                except Exception as e:
                    if step_count % 500 == 0:
                        print(f"[WARNING] Head tracking failed: {e}")

            if (
                ROBOT_STATIC
                and static_dof_idx
                and len(static_pose) == len(static_dof_idx)
            ):
                entity.control_joint_positions(static_pose, static_dof_idx)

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
