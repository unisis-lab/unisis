"""
iCub humanoid robot demo: load robotology iCub model, moving cube + right arm end-effector IK tracking.

Humanoid is non-Unitree, high-end research humanoid (iCub); no ready-made RL policy integration yet, only IK example.
Gait/strategy can refer to assets/icub_description/README.md.

Usage: uv run python -m examples.robot.ik.icub_ik -v --cpu [--no-ik disable IK tracking]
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
SIM_DT = 0.002
TARGET_DISTANCE_X = 0.35
TARGET_AMP_Y = 0.12
TARGET_OMEGA = 2.0 * math.pi * 0.2
TARGET_Z_LOW = 0.25
TARGET_Z_HIGH = 0.55

# Right arm end-effector link candidates (for IK)
ICUB_EE_LINK_CANDIDATES = ("r_hand", "r_wrist_1")
# Right arm 7 degrees of freedom joints (isomorphic with ur5_demo: only control arm for inverse kinematics)
ICUB_RIGHT_ARM_JOINT_NAMES = (
    "r_shoulder_pitch",
    "r_shoulder_roll",
    "r_shoulder_yaw",
    "r_elbow",
    "r_wrist_prosup",
    "r_wrist_pitch",
    "r_wrist_yaw",
)
POSE_FALLBACK = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _resolve_ee_link(entity):
    for name in ICUB_EE_LINK_CANDIDATES:
        try:
            if entity.get_link(name) is not None:
                return name
        except Exception:
            continue
    return None


def main():
    parser = argparse.ArgumentParser(description="iCub humanoid Unisis example")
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
        help="Disable IK tracking",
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
            "file": resolve_asset_path_preset("icub", project_root=_root),
            "position": [0.0, 0.0, 0.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "prioritize_urdf_material": True,
            "fixed": True,
        }
    )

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
                "collision": False,
            }
        )

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(1.8, -1.2, 1.0),
            camera_lookat=(0.2, 0.0, 0.4),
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

    if entity.get_joint_count() == 0:
        print("[ERROR] iCub has no joints")
        return

    motors_dof_idx = entity.get_joint_indices(ICUB_RIGHT_ARM_JOINT_NAMES)
    if not motors_dof_idx or len(motors_dof_idx) < 6:
        print("[ERROR] iCub right arm joints not found (need at least 6 for IK)")
        return

    n = len(motors_dof_idx)
    pose = (POSE_FALLBACK + [0.0] * 7)[:n]

    try:
        entity.set_joint_gains([2000.0] * n, [200.0] * n, motors_dof_idx)
    except Exception:
        pass
    entity.set_dofs_position(pose, motors_dof_idx)

    use_ik = args.ik and target_entity is not None and n >= 6
    icub_ee_link = _resolve_ee_link(entity) if use_ik else None
    if use_ik and icub_ee_link is None:
        use_ik = False
        print("[WARNING] No EE link found, IK disabled.")

    if use_ik:
        print(f"[INFO] iCub right-arm IK on (EE={icub_ee_link}). Ctrl+C to exit.")
    else:
        print("[INFO] iCub loaded (IK off). Ctrl+C to exit.")

    step_count = 0
    try:
        while True:
            if use_ik and target_entity is not None:
                t = step_count * SIM_DT
                z_frac = 0.5 + 0.5 * math.sin(TARGET_OMEGA * t - math.pi / 2)
                target_z = TARGET_Z_LOW + (TARGET_Z_HIGH - TARGET_Z_LOW) * z_frac
                target_pos = [
                    TARGET_DISTANCE_X,
                    TARGET_AMP_Y * math.sin(TARGET_OMEGA * t),
                    target_z,
                ]
                target_entity.set_position(target_pos)
                target_entity.set_velocity([0.0, 0.0, 0.0])
                target_entity.sync_to_backend()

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
                        icub_ee_link,
                        dofs_idx_local=list(motors_dof_idx),
                        init_qpos=init_q,
                    )
                    q_full = np.asarray(result[0], dtype=np.float64).flatten()

                    if len(q_full) >= n_total:
                        q_arm = [q_full[i] for i in motors_dof_idx]
                    elif len(q_full) >= n:
                        q_arm = q_full[:n].tolist()
                    else:
                        q_arm = pose
                    if len(q_arm) >= n:
                        entity.control_joint_positions(q_arm[:n], motors_dof_idx)
                    else:
                        entity.control_joint_positions(pose, motors_dof_idx)
                except Exception as e:
                    if step_count % 500 == 0:
                        print(f"[WARNING] IK failed: {e}")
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
