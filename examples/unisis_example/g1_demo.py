"""
G1 standing/walking demo: using GR00T WholeBodyControl ONNX to control under Unisis.
Usage: python -m examples.unisis_example.g1_demo -v --cpu
"""

import argparse
import os
import time

import os
import sys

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
from examples.unisis_example.g1_policy_runner import G1PolicyRunner

# ---------- Config (consistent with go2_demo: 50Hz step frequency, adjustable visualization/CPU) ----------
SIM_DT = 0.02
G1_INITIAL_Z = 0.8
# Change ONNX_NAME when switching Balance/Walk; velocity commands see LeRobot gr00t_locomotion.py
ONNX_NAME = "GR00T-WholeBodyControl-Walk.onnx"
POLICY_CMD_VX = 0.5  # Balance 用 0；Walk 用 0.5 等效中等前进


def _onnx_path():
    return os.path.abspath(
        os.path.join(
            _root,
            "assets",
            "g1_lerobot_policies",
            "GR00T-WholeBodyControl_g1",
            ONNX_NAME,
        )
    )


def main():
    parser = argparse.ArgumentParser(description="G1 Unisis example (GR00T ONNX)")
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

    onnx_path = _onnx_path()
    if not os.path.isfile(onnx_path):
        print(f"[WARNING] ONNX not found: {onnx_path}")
        return

    runner = G1PolicyRunner(onnx_path, default_height=G1_INITIAL_Z)
    env_cfg = runner.get_env_cfg()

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

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    g1_urdf = resolve_asset_path_preset("g1", project_root=_root)
    base_init_pos = list(env_cfg.get("base_init_pos", [0.0, 0.0, G1_INITIAL_Z]))
    base_init_quat = list(env_cfg.get("base_init_quat", [1.0, 0.0, 0.0, 0.0]))
    g1_entity = sim.add_entity(
        {
            "type": "urdf",
            "file": g1_urdf,
            "position": base_init_pos,
            "rotation": base_init_quat,
            "prioritize_urdf_material": True,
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
            camera_pos=(3.0, -3.0, 2.2),
            camera_lookat=(0.0, 0.0, 0.8),
            camera_fov=50,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=rigid,
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )
    # Attach camera sensor to a link; print links so you can choose where to place camera
    links = g1_entity.get_links()
    print("[G1] links:", links)
    link_name = "head"
    if links:
        # names = [ln.get("name") for ln in links if ln.get("name")]
        # if "head" in names:
        #     link_name = "head"
        # elif "pelvis" in names:
        #     link_name = "pelvis"
        # else:
        #     link_name = names[0] if names else "pelvis"
        link_name = "torso_link"
    # Entity camera: attached to a link (e.g. torso); pos/lookat are in link-local frame (Genesis x,y,z).
    # When Unity sync is enabled, this camera is shown as a sub-view on the left.
    sensor_handle = sim.add_entity_sensor(
        g1_entity,
        {
            "type": "camera",
            "link": link_name,
            "pos": (0.05, 0.3, 0.4),
            "lookat": (0.2, 0.3, 0.4),
            "res": (320, 240),
            "fov": 60,
            "output": ("rgb", "depth"),
        },
    )
    print(f"[G1] Entity camera attached to link: {link_name}")

    # Scene-level camera: fixed in world frame (Genesis x,y,z). Must be added before build_scene. Also shown as sub-view in Unity.
    scene_cam_handle = sim.add_scene_camera(
        {
            "pos": (1.0, -2.5, 0.8),
            "lookat": (0.0, 0.0, 0.8),
            "res": (320, 240),
            "fov": 30,
        }
    )
    print(
        "[G1] Scene camera added (third-person view); also shown as sub-view in Unity"
    )

    sim.build_scene(sync_entity_pose=True)

    if g1_entity.get_joint_count() == 0:
        print("[ERROR] G1 has no joints (backend not ready?)")
        return

    motors_dof_idx, joint_names, n_motors = runner.setup_entity(g1_entity)
    if n_motors == 0:
        print("[ERROR] No actuator joints found")
        return

    missing = runner.get_missing_policy_joint_names()
    if missing:
        names_preview = missing[:5]
        if len(missing) > 5:
            names_preview = names_preview + ["..."]
        print(
            f"[WARNING] joint mapping incomplete, missing policy joints: {names_preview}"
        )
        return

    if g1_entity.get_link("pelvis") is None:
        print("[WARNING] pelvis link not found")
        return

    print(f"[INFO] Policy loaded: {onnx_path}")
    print("[G1] Policy control started (Ctrl+C to exit)")

    step_count = 0
    try:
        while True:
            try:
                runner.run_step(
                    sim,
                    g1_entity,
                    height_cmd=G1_INITIAL_Z,
                    cmd_vx=POLICY_CMD_VX,
                )
            except Exception as e:
                print(f"[WARNING] step failed: {e}")
            sim.step()
            # Get attached camera frame (optional: save first frame for verification)
            try:
                frame = sim.get_sensor_output(sensor_handle)
                if step_count == 1:
                    rgb = frame.get("rgb")
                    if rgb is not None:
                        out_dir = os.path.join(_root, "..", "..", "outputs")
                        os.makedirs(out_dir, exist_ok=True)
                        out_path = os.path.join(out_dir, "g1_entity_camera_rgb.png")
                        try:
                            import cv2

                            cv2.imwrite(out_path, rgb[..., ::-1])
                        except ImportError:
                            import numpy as np

                            np.save(
                                os.path.join(out_dir, "g1_entity_camera_rgb.npy"), rgb
                            )
                            out_path = out_path.replace(".png", ".npy")
                        print(
                            f"[G1] Saved first RGB frame to {out_path} (link={link_name})"
                        )
            except Exception as e:
                if step_count % 100 == 0:
                    print(f"[WARNING] get_sensor_output failed: {e}")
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
