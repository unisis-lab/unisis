"""
Franka: entry-level Unisis demo.

Unisis works with the client (e.g. Unity) by default; mesh and EE tracking are handled by the engine.
- No direct genesis import; no register_* in app code.
- Device, service, camera, sim options via Unisis config.

Usage:
  1. Run the client scene (connects automatically).
  2. From repo root: python -m examples.unisis_example.franka_demo -v --cpu
     Or: uv run python examples/unisis_example/franka_demo.py -v --cpu
"""

import argparse
import os
import sys

import numpy as np

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    ServiceConfig,
    SimOptionsConfig,
)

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


def resolve_franka_xml():
    """Resolve Franka panda.xml path: env FRANKA_XML_PATH then project/sibling dirs."""
    candidates = []
    if os.environ.get("FRANKA_XML_PATH"):
        candidates.append(os.environ["FRANKA_XML_PATH"])
    candidates.extend(
        [
            "xml/franka_emika_panda/panda.xml",
            os.path.join(_root, "xml", "franka_emika_panda", "panda.xml"),
            os.path.join(os.getcwd(), "xml", "franka_emika_panda", "panda.xml"),
        ]
    )
    parent = os.path.dirname(_root)
    candidates.extend(
        [
            os.path.join(
                parent,
                "Genesis",
                "genesis",
                "assets",
                "xml",
                "franka_emika_panda",
                "panda.xml",
            ),
            os.path.join(
                parent, "genesis", "assets", "xml", "franka_emika_panda", "panda.xml"
            ),
            os.path.join(
                parent, "Genesis", "assets", "xml", "franka_emika_panda", "panda.xml"
            ),
        ]
    )
    for path in candidates:
        path = os.path.normpath(os.path.abspath(path))
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Franka model panda.xml not found. Set FRANKA_XML_PATH or place panda.xml under "
        "project_root/xml/franka_emika_panda/. Tried: " + ", ".join(candidates[:6])
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "--port", type=int, default=8888, help="Port for client connection"
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Do not start Unity sync; omit this to listen and let Unity connect",
    )
    args = parser.parse_args()

    service = ServiceConfig(host="127.0.0.1", port=args.port) if args.client else None
    if not args.client:
        print(
            "[Unity] With --no-client, sync is disabled. Remove --no-client and start this demo first, then run Unity."
        )

    sim = Unisis(
        backend="genesis",
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()

    if service is not None:
        try:
            sim.start_unity_sync()
        except Exception as e:
            print(f"[WARNING] Client connection failed: {e}")
            sim._service = None
            sim._unity_plugin = None
            sim._unity_started = False

    franka_file = resolve_franka_xml()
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

    sim.open_scene(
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
        if service is not None:
            sim.stop_unity_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
