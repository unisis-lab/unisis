"""
Franka PyBullet demo: same IK tracking as franka_demo.py but using PyBullet backend.
- CPU mode, PyBullet built-in viewer (show_viewer=True by default).
- Uses PyBullet's built-in Franka Panda URDF (pybullet_data/franka_panda/panda.urdf).
Usage: python examples/unisis_example/franka_demo_pybullet.py
       python examples/unisis_example/franka_demo_pybullet.py --no-viewer  # headless
"""

import argparse
import math
import os
import sys
import time

import numpy as np

# Ensure project root on path
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, SimOptionsConfig, load_default


def get_franka_urdf_path() -> str:
    """Resolve Franka Panda URDF for PyBullet (built-in data or local)."""
    try:
        import pybullet_data

        path = os.path.join(pybullet_data.getDataPath(), "franka_panda", "panda.urdf")
        if os.path.isfile(path):
            return path
    except Exception:
        pass
    # Fallback: project / common paths
    for base in (_root, os.getcwd()):
        for rel in (
            "assets/franka_panda/panda.urdf",
            "franka_panda/panda.urdf",
            "pybullet_data/franka_panda/panda.urdf",
        ):
            p = os.path.join(base, rel)
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(
        "Franka Panda URDF not found in current environment. Install pybullet in this env: python -m uv pip install --python .venv/bin/python pybullet"
    )


# ---------- Config (aligned with franka_demo.py) ----------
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
# Fallback if joint names differ (e.g. without panda_ prefix)
JOINTS_NAME_ALT = (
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
FRANKA_HOME = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]
POSE_FALLBACK = FRANKA_HOME
SIM_DT = 0.002
TARGET_DISTANCE_X = 0.5
TARGET_AMP_Y = 0.2
TARGET_OMEGA = 2.0 * math.pi * 0.6
TARGET_Z_LOW = 0.15
TARGET_Z_HIGH = 0.45
FRANKA_EE_LINK = "panda_hand"  # PyBullet Panda URDF often uses panda_hand
FRANKA_EE_LINK_ALT = "hand"
FRANKA_ARM_DOF = 7
FRANKA_FINGER_OPEN = [0.04, 0.04]


def main():
    parser = argparse.ArgumentParser(description="Franka PyBullet Unisis example")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument(
        "-c", "--cpu", action="store_true", default=True, help="Use CPU"
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (enabled by default)",
    )
    args = parser.parse_args()

    franka_urdf = get_franka_urdf_path()
    print(f"[PyBullet] Franka URDF: {franka_urdf}")
    cfg = load_default()
    service = cfg["service"] if args.client else None
    if not args.client:
        print(
            "[Unity] Sync disabled with --no-client; remove it and start this demo first, then run Unity."
        )

    sim = Unisis(
        backend="pybullet",
        service=service,
        device=Device.CPU,
    )
    sim.initialize()
    sim.start_sync()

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
            "surface_color": [0.9, 0.2, 0.2],
        }
    )

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(0, -3.5, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )
    # Keep the same call order as the original demo: add sensors/cameras before build_scene.
    ee_link = FRANKA_EE_LINK
    print(f"[PyBullet] EE link: {ee_link}")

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
    scene_cam_handle = sim.add_scene_camera(
        {
            "pos": (1.0, -2.5, 0.8),
            "lookat": (0.0, 0.0, 0.5),
            "res": (320, 240),
            "fov": 30,
            "output": ("rgb",),
        }
    )
    sim.build_scene(sync_entity_pose=True)

    if franka_entity.get_joint_count() == 0:
        raise RuntimeError("Franka entity has no joints after build (check URDF)")
    if franka_entity.get_link(ee_link) is None:
        raise RuntimeError(f"Franka EE link '{ee_link}' not found")

    # Joint indices by name (PyBullet URDF may use panda_joint1 etc.)
    joint_names = franka_entity.get_joint_names()
    motors_dof_idx = None
    for names in (JOINTS_NAME, JOINTS_NAME_ALT):
        try:
            motors_dof_idx = franka_entity.get_joint_indices(list(names))
            if len(motors_dof_idx) >= FRANKA_ARM_DOF:
                break
        except Exception:
            pass
    if motors_dof_idx is None or len(motors_dof_idx) < FRANKA_ARM_DOF:
        motors_dof_idx = list(
            range(min(FRANKA_ARM_DOF, franka_entity.get_joint_count()))
        )

    # Set a stable home pose before starting IK, avoiding singular or mirrored branches.
    franka_entity.set_dofs_position(FRANKA_HOME, motors_dof_idx)
    franka_entity.zero_all_dofs_velocity()
    for _ in range(20):
        sim.step()

    ee_target_quat = franka_entity.get_link_orientation_quat(ee_link).tolist()

    # Use moderate gains; PyBulletEntity maps them to POSITION_CONTROL gains internally.
    franka_entity.set_joint_gains(
        np.array([800.0, 800.0, 700.0, 700.0, 500.0, 500.0, 400.0, 100.0, 100.0]),
        np.array([80.0, 80.0, 70.0, 70.0, 45.0, 45.0, 40.0, 15.0, 15.0]),
        motors_dof_idx if len(motors_dof_idx) <= 9 else None,
    )

    step_count = 0
    print(
        f"[PyBullet] IK tracking: target X={TARGET_DISTANCE_X}, Z={TARGET_Z_LOW}~{TARGET_Z_HIGH}m "
        f"(unity={'on' if args.client else 'off'}, viewer={'on' if args.vis else 'off'}, Ctrl+C to exit)"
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
                    target_quat=ee_target_quat,
                    init_qpos=current_qpos
                    if len(current_qpos) >= len(motors_dof_idx)
                    else None,
                    maxIterations=200,
                    residualThreshold=1e-4,
                )
                q = (
                    result[0]
                    if isinstance(result, (tuple, list)) and len(result) >= 1
                    else result
                )
                q = np.asarray(q).flatten()
                if len(q) >= FRANKA_ARM_DOF:
                    arm = q[:FRANKA_ARM_DOF].tolist()
                    fingers = FRANKA_FINGER_OPEN
                    franka_entity.control_joint_positions(
                        arm + fingers, joint_indices=motors_dof_idx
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
            try:
                _ = sim.get_sensor_output(sensor_handle)
                _ = sim.get_scene_camera_output(scene_cam_handle)
            except Exception:
                pass
            time.sleep(SIM_DT)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
