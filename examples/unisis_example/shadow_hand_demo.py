"""
Shadow Dexterous Hand demo: load dex-urdf Shadow Hand model, fixed base, five-finger periodic opening/closing to demonstrate dexterous hand.
Optional: red IK guide cube + wrist (ee_link) inverse kinematics tracking.

Usage: python -m examples.unisis_example.shadow_hand_demo -v --cpu [--no-ik disable red cube and IK]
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

_root = get_example_root(__file__)

SIM_DT = 0.002
# All five finger joints: FF=index MF=middle RF=ring LF=pinky TH=thumb; each finger has multiple joints (flexion+abduction etc.) moving
FINGER_JOINT_NAMES = (
    "FFJ4",
    "FFJ3",
    "FFJ2",
    "FFJ1",  # Index 4
    "MFJ4",
    "MFJ3",
    "MFJ2",
    "MFJ1",  # Middle 4
    "RFJ4",
    "RFJ3",
    "RFJ2",
    "RFJ1",  # Ring 4
    "LFJ5",
    "LFJ4",
    "LFJ3",
    "LFJ2",
    "LFJ1",  # Pinky 5
    "THJ5",
    "THJ4",
    "THJ3",
    "THJ2",
    "THJ1",  # Thumb 5
)
# Flexion joints [0, ~1.57]: neutral 0.75 rad, amplitude 0.6 → obvious fist/open
FINGER_FLEX_NEUTRAL = 0.75
FINGER_FLEX_AMPLITUDE = 0.6
# Abduction etc. small range joints [±0.35]: neutral 0, amplitude 0.28
FINGER_ABDUCT_NEUTRAL = 0.0
FINGER_ABDUCT_AMPLITUDE = 0.28
# Thumb some joints have different ranges, use separate amplitude
FINGER_THUMB_AMPLITUDE = 0.5
FINGER_OMEGA = 2.0 * math.pi * 1.8  # About 1.8 Hz, obvious open/close

# Abduction/small range joints (URDF about ±0.35 rad), others are flexion
FINGER_ABDUCT_NAMES = frozenset(("FFJ4", "MFJ4", "RFJ4", "LFJ4", "LFJ5", "THJ5"))


def _finger_neutral_amplitude(joint_name: str) -> tuple:
    if joint_name in FINGER_ABDUCT_NAMES:
        return (FINGER_ABDUCT_NEUTRAL, FINGER_ABDUCT_AMPLITUDE)
    if joint_name.startswith("TH"):
        return (FINGER_FLEX_NEUTRAL * 0.6, FINGER_THUMB_AMPLITUDE)
    return (FINGER_FLEX_NEUTRAL, FINGER_FLEX_AMPLITUDE)


# Shadow hand model scale factor (relative to URDF default size), change this number to adjust whole hand size
HAND_SCALE = 5.0

# IK red cube trajectory (speed and amplitude increased); distance scales with HAND_SCALE
TARGET_DISTANCE_X = 0.08
TARGET_AMP_Y = 0.06
TARGET_OMEGA = 2.0 * math.pi * 2.5  # About 2.5 Hz, significantly accelerated
TARGET_Z_OFFSET_LOW = 0.0
TARGET_Z_OFFSET_HIGH = 0.05
SHADOW_HAND_EE_LINK = "ee_link"
WRIST_JOINT_NAMES = ("WRJ1", "WRJ2")


def main():
    parser = argparse.ArgumentParser(description="Shadow Dexterous Hand Unisis example")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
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
        help="Do not show red IK cube and do not perform wrist inverse kinematics",
    )
    args = parser.parse_args()

    cfg = load_default()
    sim = Unisis(
        backend="genesis",
        service=cfg["service"] if args.client else None,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    HAND_BASE_HEIGHT = 0.0
    entity = sim.add_entity(
        {
            "type": "urdf",
            "file": resolve_asset_path_preset("shadow_hand", project_root=_root),
            "position": [0.0, 0.0, HAND_BASE_HEIGHT],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "prioritize_urdf_material": True,
            "fixed": True,
            "merge_fixed_links": False,
            "scale": HAND_SCALE,
        }
    )

    target_entity = None
    if args.ik:
        target_entity = sim.add_entity(
            {
                "type": "box",
                "size": [0.015 * HAND_SCALE, 0.015 * HAND_SCALE, 0.015 * HAND_SCALE],
                "position": [
                    TARGET_DISTANCE_X * HAND_SCALE,
                    0.0,
                    HAND_BASE_HEIGHT
                    + (TARGET_Z_OFFSET_LOW + TARGET_Z_OFFSET_HIGH) * 0.5 * HAND_SCALE,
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
            camera_pos=(0.9 * HAND_SCALE, -0.9 * HAND_SCALE, 0.5 * HAND_SCALE),
            camera_lookat=(0.0, 0.0, 0.03 * HAND_SCALE),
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

    # Set shadow hand silver tag for Unity material mapping
    sim.register_entity_tags(entity, ["silver"])

    if entity.get_joint_count() == 0:
        print("[ERROR] Shadow Hand has no joints")
        return

    dof_idx = entity.get_joint_indices(FINGER_JOINT_NAMES)
    if not dof_idx or len(dof_idx) < 5:
        print("[WARNING] Some finger joints not found, using all revolute joints")
        all_names = []
        for i in range(entity.get_joint_count()):
            try:
                name = entity.get_joint_name(i)
                if name:
                    all_names.append(name)
            except Exception:
                pass
        dof_idx = entity.get_joint_indices(all_names) if all_names else []
        n_control = len(dof_idx)
    else:
        n_control = len(dof_idx)

    if not dof_idx:
        print("[ERROR] No joints to control")
        return

    try:
        entity.set_joint_gains([800.0] * n_control, [80.0] * n_control, dof_idx)
    except Exception:
        pass

    # Each finger joint has its own neutral position and amplitude by type, retrieved by name in loop
    q0 = [0.0] * n_control
    for i in range(min(n_control, len(FINGER_JOINT_NAMES))):
        n, _ = _finger_neutral_amplitude(FINGER_JOINT_NAMES[i])
        q0[i] = n

    use_ik = args.ik and target_entity is not None
    wrist_dof_idx = []
    try:
        entity.get_link(SHADOW_HAND_EE_LINK)
        wrist_dof_idx = entity.get_joint_indices(WRIST_JOINT_NAMES)
    except Exception:
        pass
    if use_ik and (not wrist_dof_idx or len(wrist_dof_idx) < 2):
        use_ik = False
        print(
            "[WARNING] Wrist joints or ee_link not found, IK disabled, only show red cube."
        )
    n_wrist = len(wrist_dof_idx) if wrist_dof_idx else 0
    wrist_pose_fallback = [0.0, 0.0]
    if use_ik and n_wrist >= 2:
        try:
            entity.set_joint_gains([800.0] * n_wrist, [80.0] * n_wrist, wrist_dof_idx)
        except Exception:
            pass

    if use_ik:
        print(
            "[INFO] Shadow Hand demo: red IK cube + wrist inverse kinematics + five-finger wave. Ctrl+C to exit."
        )
    else:
        print("[INFO] Shadow Hand demo: five-finger wave. Ctrl+C to exit.")

    step_count = 0
    try:
        while True:
            t = step_count * SIM_DT
            q = list(q0)
            for i in range(min(n_control, len(FINGER_JOINT_NAMES))):
                name = FINGER_JOINT_NAMES[i]
                neutral, amp = _finger_neutral_amplitude(name)
                phase = i * 0.4
                q[i] = neutral + amp * math.sin(FINGER_OMEGA * t + phase)

            # As long as there's a red cube, update its position and sync every step to ensure cube moves (doesn't depend on IK availability)
            if target_entity is not None:
                z_frac = 0.5 + 0.5 * math.sin(TARGET_OMEGA * t - math.pi / 2)
                target_z = (
                    HAND_BASE_HEIGHT
                    + (
                        TARGET_Z_OFFSET_LOW
                        + (TARGET_Z_OFFSET_HIGH - TARGET_Z_OFFSET_LOW) * z_frac
                    )
                    * HAND_SCALE
                )
                target_pos = [
                    TARGET_DISTANCE_X * HAND_SCALE,
                    TARGET_AMP_Y * HAND_SCALE * math.sin(TARGET_OMEGA * t),
                    target_z,
                ]
                target_entity.set_position(target_pos)
                target_entity.set_velocity([0.0, 0.0, 0.0])
                target_entity.sync_to_backend()

            if use_ik and target_entity is not None and n_wrist >= 2:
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
                        SHADOW_HAND_EE_LINK,
                        dofs_idx_local=list(wrist_dof_idx),
                        init_qpos=init_q,
                    )
                    q_full = np.asarray(
                        result[0]
                        if isinstance(result, (tuple, list)) and len(result) >= 1
                        else result
                    ).flatten()
                    if len(q_full) >= n_total:
                        q_wrist = [float(q_full[i]) for i in wrist_dof_idx]
                    elif len(q_full) >= n_wrist:
                        q_wrist = q_full[:n_wrist].tolist()
                    else:
                        q_wrist = wrist_pose_fallback
                    entity.control_joint_positions(q_wrist, wrist_dof_idx)
                except Exception as e:
                    if step_count % 500 == 0:
                        print(f"[WARNING] IK failed: {e}")
                    entity.control_joint_positions(wrist_pose_fallback, wrist_dof_idx)

            entity.control_joint_positions(q, dof_idx)
            sim.step()
            step_count += 1
            time.sleep(SIM_DT)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
