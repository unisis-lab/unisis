"""
Franka: entry-level Unisis example. Syncs with Unity by default; mesh/EE handled by engine.
Fixed IK mode: chest-front moving target + inverse kinematics tracking, direct entry, no reset pose sequence.
Usage: uv run python examples/unisis_example/franka_demo.py -v --cpu
"""

import argparse
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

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
# Franka URDF (panda.urdf) joint names; same for Genesis and PyBullet
JOINTS_NAME = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "panda_finger_joint1",
    "panda_finger_joint2",
)

# Fallback pose when IK fails (7 arm + 2 finger joints only)
POSE_FALLBACK = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.04]

# ---------- IK: Moving Target ----------
SIM_DT = 0.002
TARGET_DISTANCE_X = 0.5
TARGET_AMP_Y = 0.2
TARGET_OMEGA = 2.0 * math.pi * 0.6  # 0.6 Hz, red cube moves about 2x faster
TARGET_Z_LOW = 0.15
TARGET_Z_HIGH = 0.45
# EE link: Franka URDF last arm link (Genesis/PyBullet both expose panda_link7)
FRANKA_EE_LINK_CANDIDATES = ("panda_link7", "panda_hand")
FRANKA_ARM_DOF = 7
FRANKA_FINGER_OPEN = [0.04, 0.04]


def _link_names_from_urdf(urdf_path: str) -> list:
    """Parse URDF and return list of link names (order preserved)."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    return [el.get("name") for el in root.findall(".//link") if el.get("name")]


def main():
    parser = argparse.ArgumentParser(description="Franka Unisis example")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "p"),
        default="p",
        metavar="g|p",
        help="Backend: g=Genesis, p=PyBullet (default: p)",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (enabled by default)",
    )
    args = parser.parse_args()

    backend = "genesis" if args.backend == "g" else "pybullet"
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

    franka_urdf = resolve_asset_path_preset("franka_urdf", project_root=_root)
    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    franka_entity = sim.add_entity(
        {
            "type": "urdf",
            "file": franka_urdf,
            "position": [0, 0, 0],
            "rotation": [1, 0, 0, 0],
            "use_fixed_base": True,
        }
    )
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
    # Resolve EE link from URDF so we have the name before create_scene/build_scene
    try:
        urdf_link_names = _link_names_from_urdf(franka_urdf)
    except Exception:
        urdf_link_names = []
    ee_link = next((n for n in FRANKA_EE_LINK_CANDIDATES if n in urdf_link_names), None)
    if ee_link is None and urdf_link_names:
        ee_link = urdf_link_names[-1]
    if ee_link is None:
        ee_link = "panda_link7"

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
    sim.set_ee_tracking(franka_entity, target_entity, ee_link_name=ee_link)
    sensor_handle = sim.add_entity_sensor(
        franka_entity,
        {
            "type": "camera",
            "link": ee_link,
            "pos": (0.1, 0.0, 0.1),
            "lookat": (0.2, 1.0, 0.0),
            "res": (320, 240),
            "fov": 60,
            "output": ("rgb", "depth"),
        },
    )
    sim.build_scene(sync_entity_pose=True)

    if franka_entity.get_joint_count() == 0:
        raise RuntimeError("Franka entity has no joints after build (check model)")
    if franka_entity.get_link(ee_link) is None:
        link_names = [
            ln.get("name") for ln in franka_entity.get_links() if ln.get("name")
        ]
        raise RuntimeError(
            f"Franka EE link '{ee_link}' not found after build (available: {link_names[:15]}...)"
        )

    motors_dof_idx = franka_entity.get_joint_indices(JOINTS_NAME)
    if not motors_dof_idx or len(motors_dof_idx) < 9:
        raise RuntimeError("Franka arm/finger joints not found (check URDF)")

    # -------------------------------------------------------------------------
    # PD gains explanation in simulation engines (Genesis/MuJoCo etc.):
    # - Definition: control_joint_positions(q) only sends target joint angles q; engine uses PD control law
    #   to calculate joint torques: τ = kp·(q_target - q) - kv·q̇. kp = proportional gain (stiffness),
    #   kv = derivative/damping gain (damping).
    # - Effect: higher kp = tighter/harder tracking; higher kv = more damping/less oscillation. When not set,
    #   uses default gains from model (MJCF/URDF) actuators. Franka models usually come with
    #   reasonable defaults, so this demo can track normally without explicit set_joint_gains; for harder/softer
    #   tracking or stability tuning, uncomment below and adjust kp/kv manually.
    # -------------------------------------------------------------------------
    # franka_entity.set_joint_gains(
    #     np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
    #     np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
    #     motors_dof_idx,
    # )

    step_count = 0
    print(
        f"[Main] IK tracking: target X={TARGET_DISTANCE_X}, Y=±{TARGET_AMP_Y}, Z={TARGET_Z_LOW}~{TARGET_Z_HIGH}m (Ctrl+C to exit)"
    )
    try:
        while True:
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
                current_qpos = franka_entity.get_dof_positions(motors_dof_idx)
                if current_qpos is not None:
                    current_qpos = np.asarray(current_qpos).flatten()
                else:
                    current_qpos = np.array(POSE_FALLBACK)
                result = franka_entity.inverse_kinematics(
                    target_pos,
                    ee_link,
                    init_qpos=current_qpos if len(current_qpos) >= 9 else None,
                )
                q = (
                    result[0]
                    if isinstance(result, (tuple, list)) and len(result) >= 1
                    else result
                )
                q = np.asarray(q).flatten()
                # IK may return full qpos (Genesis: root + arm + hand + fingers); take values at motors_dof_idx
                n_motors = len(motors_dof_idx)
                if len(q) > max(motors_dof_idx):
                    q_controlled = [float(q[i]) for i in motors_dof_idx]
                elif len(q) >= n_motors:
                    q_controlled = q[:n_motors].tolist()
                else:
                    q_controlled = None
                if q_controlled and len(q_controlled) >= 9:
                    franka_entity.control_joint_positions(
                        q_controlled, joint_indices=motors_dof_idx
                    )
                else:
                    franka_entity.control_joint_positions(
                        POSE_FALLBACK, joint_indices=motors_dof_idx
                    )
            except Exception as e:
                if step_count % 500 == 0:
                    print(f"[WARNING] IK step failed: {e}")
                franka_entity.control_joint_positions(
                    POSE_FALLBACK, joint_indices=motors_dof_idx
                )
            step_count += 1
            sim.step()
            # Get attached camera frame (for VLA/verification)
            try:
                frame = sim.get_sensor_output(sensor_handle)
                if step_count == 1:
                    # Save first frame for verification
                    try:
                        import os

                        rgb = frame.get("rgb")
                        if rgb is not None:
                            out_dir = os.path.join(_root, "..", "..", "outputs")
                            os.makedirs(out_dir, exist_ok=True)
                            out_path = os.path.join(
                                out_dir, "franka_entity_camera_rgb.png"
                            )
                            try:
                                import cv2

                                cv2.imwrite(out_path, rgb[..., ::-1])
                            except ImportError:
                                np.save(
                                    os.path.join(
                                        out_dir, "franka_entity_camera_rgb.npy"
                                    ),
                                    rgb,
                                )
                                out_path = out_path.replace(".png", ".npy")
                            print(
                                f"[Sensor] Saved first RGB frame to {out_path} (link={ee_link})"
                            )
                        depth = frame.get("depth")
                        if depth is not None:
                            np.save(
                                os.path.join(out_dir, "franka_entity_camera_depth.npy"),
                                depth,
                            )
                            print(
                                f"[Sensor] Saved first depth to outputs/franka_entity_camera_depth.npy"
                            )
                    except Exception as e:
                        print(f"[Sensor] Save frame for verification failed: {e}")
            except Exception as e:
                if step_count % 500 == 0:
                    print(f"[WARNING] get_sensor_output failed: {e}")
            time.sleep(SIM_DT)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
