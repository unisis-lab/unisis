"""
Franka IK tracking demo.

Usage:
  Same Franka trajectory across backends: physics and IK can differ a lot; that is expected because solvers differ—tune per engine if you need a closer match.
  uv run python examples/ik/ik_franka_gnp.py -b g --cpu -v   # Genesis
  uv run python examples/ik/ik_franka_gnp.py -b n --cpu -v   # Newton
  uv run python examples/ik/ik_franka_gnp.py -b p --cpu -v   # PyBullet
"""

import argparse
import math
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from unisis import Unisis, simulation_substep
from unisis.engine.config import (
    CameraConfig,
    Device,
    FrameSource,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root

_root = get_example_root(__file__)
# Single URDF path for this demo (same layout as g1_29dof: one bundle, no env overrides).
FRANKA_URDF = os.path.abspath(
    os.path.join(_root, "assets", "franka_emika_panda", "urdf", "fr3_franka_hand.urdf")
)

# ---------- Config (edit here; sync host/port in unisis/config.yaml) ----------
JOINTS_FR3 = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
    "fr3_finger_joint1",
    "fr3_finger_joint2",
)
EE_CANDIDATES_FR3 = (
    "fr3_link7",
    "fr3_leftfinger",
    "fr3_rightfinger",
    "fr3_hand_tcp",
    "fr3_hand",
)

# Fallback pose when IK fails (7 arm + 2 finger joints only)
POSE_FALLBACK = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.04]

# ---------- Shared Unisis scene (Genesis / Newton / PyBullet dt contract) ----------
PHYS_STEP_DT = 0.002
PHYS_SUBSTEPS = 1
GRAVITY = (0.0, 0.0, -9.81)

SCENE_CAMERA = CameraConfig(
    camera_pos=(0, -3.5, 2.5),
    camera_lookat=(0.0, 0.0, 0.5),
    camera_fov=40,
    max_FPS=60,
)


def make_sim_options() -> SimOptionsConfig:
    return SimOptionsConfig(
        dt=PHYS_STEP_DT,
        substeps=PHYS_SUBSTEPS,
        gravity=GRAVITY,
    )


def make_rigid_options() -> RigidOptionsConfig:
    """
    Single RigidOptionsConfig for create_scene. Genesis uses the full set;
    NewtonEngine maps only ``iterations``; PyBullet maps as supported by its engine.
    """
    return RigidOptionsConfig(
        iterations=100,
        ls_iterations=100,
        noslip_iterations=5,
        constraint_timeconst=0.01,
        tolerance=1e-6,
        dt=PHYS_STEP_DT,
        enable_collision=True,
        enable_joint_limit=True,
        max_collision_pairs=1024,
    )


# ---------- IK: Moving Target ----------
SIM_DT = PHYS_STEP_DT
TARGET_DISTANCE_X = 0.5
TARGET_AMP_Y = 0.2
TARGET_OMEGA = 2.0 * math.pi * 0.6  # 0.6 Hz
TARGET_Z_LOW = 0.15
TARGET_Z_HIGH = 0.45


def main():
    parser = argparse.ArgumentParser(
        description="Franka Unisis example (Genesis / Newton / PyBullet)"
    )
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "p", "n"),
        default="p",
        metavar="g|p|n",
        help="g=Genesis, n=Newton, p=PyBullet (default: p)",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (enabled by default)",
    )
    args = parser.parse_args()

    if args.backend == "g":
        backend = "genesis"
    elif args.backend == "n":
        backend = "newton"
    else:
        backend = "pybullet"
    cfg = load_default()
    service = cfg["service"] if args.client else None

    sim = Unisis(
        backend=backend,
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    franka_entity = sim.add_entity(
        {
            "type": "urdf",
            "file": FRANKA_URDF,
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
    sim_options = make_sim_options()
    rigid_options = make_rigid_options()
    sim.create_scene(
        auto_build=False,
        camera=SCENE_CAMERA,
        sim_options=sim_options,
        rigid_options=rigid_options,
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )
    ee_link = franka_entity.resolve_preferred_link_name(EE_CANDIDATES_FR3, "fr3_link7")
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
        link_names_dbg = [
            ln.get("name") for ln in franka_entity.get_links() if ln.get("name")
        ]
        raise RuntimeError(
            f"Franka EE link '{ee_link}' not found after build (available: {link_names_dbg[:15]}...)"
        )

    motors_dof_idx = franka_entity.get_joint_indices(list(JOINTS_FR3))
    if not motors_dof_idx or len(motors_dof_idx) < 9:
        raise RuntimeError(
            "Franka arm/finger joints not found (expected FR3 FRANKA_URDF)"
        )

    # Optional: franka_entity.set_joint_gains(kp, kv, motors_dof_idx)

    step_count = 0
    unity_first_frame_captured = False
    unity_last_frame_attempt_time = 0.0
    unity_last_frame_error_print_time = 0.0
    unity_capture_future = None

    out_dir = os.path.join(_PROJECT_ROOT, "output", "images")
    os.makedirs(out_dir, exist_ok=True)
    print(
        f"[Franka] {backend} | {os.path.basename(FRANKA_URDF)} | EE={ee_link} | "
        f"target X={TARGET_DISTANCE_X} Y=±{TARGET_AMP_Y} Z={TARGET_Z_LOW}~{TARGET_Z_HIGH} | Ctrl+C to exit"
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
                # Genesis IK expects full-qpos init in some models; passing motor-only (9) can break.
                ik_kwargs = {}
                if backend != "genesis":
                    ik_kwargs["init_qpos"] = (
                        current_qpos if len(current_qpos) >= 9 else None
                    )
                result = franka_entity.inverse_kinematics(
                    target_pos, ee_link, **ik_kwargs
                )
                q = np.asarray(result[0], dtype=np.float64).flatten()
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
            simulation_substep(
                sim,
                backend=backend,
                substep_index=0,
                substeps_per_policy_frame=1,
            )
            if args.client and (not unity_first_frame_captured):
                try:
                    connected = (
                        sim._unity_plugin is not None
                        and sim._unity_plugin.server.transport.is_connected()
                    )
                except Exception:
                    connected = False
                if connected:
                    now = time.time()
                    # Submit Unity frame fetch on a background thread (does not block sim step).
                    if (
                        unity_capture_future is None
                        and now - unity_last_frame_attempt_time >= 0.5
                    ):
                        unity_last_frame_attempt_time = now
                        unity_capture_future = sim.get_sensor_output_async(
                            sensor_handle,
                            source=FrameSource.UNITY,
                            timeout_s=1.0,
                        )
                    if unity_capture_future is not None and unity_capture_future.done():
                        try:
                            unity_frame = unity_capture_future.result()
                            unity_rgb = unity_frame.get("rgb")
                            if unity_rgb is not None:
                                unity_path = os.path.join(
                                    out_dir, "franka_entity_camera_rgb_unity.png"
                                )
                                import cv2

                                cv2.imwrite(unity_path, unity_rgb[..., ::-1])
                                print(f"[Sensor] Unity RGB -> {unity_path}")
                                unity_first_frame_captured = True
                        except Exception as e:
                            if now - unity_last_frame_error_print_time >= 1.0:
                                unity_last_frame_error_print_time = now
                                print(f"[Sensor] Unity capture failed: {e}")
                        unity_capture_future = None
            # One sensor read on first step only: per-frame get_sensor_output is very slow on some
            # backends (e.g. Newton) and can freeze the UI.
            if step_count == 1:
                try:
                    frame = sim.get_sensor_output(sensor_handle)
                    rgb = frame.get("rgb")
                    if rgb is not None:
                        out_path = os.path.join(out_dir, "franka_entity_camera_rgb.png")
                        try:
                            import cv2

                            cv2.imwrite(out_path, rgb[..., ::-1])
                        except ImportError:
                            raise RuntimeError(
                                "Saving PNG requires opencv-python (cv2), but it is not installed."
                            )
                        print(f"[Sensor] RGB -> {out_path}")
                    depth = frame.get("depth")
                    if depth is not None:
                        np.save(
                            os.path.join(out_dir, "franka_entity_camera_depth.npy"),
                            depth,
                        )
                        print(
                            "[Sensor] depth -> outputs/franka_entity_camera_depth.npy"
                        )
                except Exception as e:
                    print(f"[Sensor] capture failed: {e}")
            time.sleep(SIM_DT)
            if not sim.is_interactive_viewer_running():
                print("[Franka] Viewer closed; exiting.")
                break
    except KeyboardInterrupt:
        pass
    finally:
        sim.stop_sync()
        sim.close_scene()


if __name__ == "__main__":
    main()
