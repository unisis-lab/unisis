"""
G1 standing/walking demo: using GR00T WholeBodyControl ONNX to control under Unisis.
Usage: uv run python -m examples.robot.locomotion.g1_gr00t_walk -v --cpu

Backend: -b g (Genesis, default), -b m (MuJoCo), -b n (Newton).
"""

import argparse
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from unisis import Unisis, simulation_substep
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root, resolve_asset_path_preset

_root = get_example_root(__file__, path_depth=3)

# ---------- Config (consistent with go2_demo: 50Hz step frequency, adjustable visualization/CPU) ----------
SIM_DT = 0.02
G1_INITIAL_Z = 0.8
# Newton: lighter XPBD and slightly lower ground plane for URDF contacts on CPU.
G1_NEWTON_PLANE_Z = -0.02
G1_NEWTON_XPBD_ITERATIONS = 8
# Change ONNX_NAME when switching Balance/Walk; velocity commands see LeRobot gr00t_locomotion.py
ONNX_NAME = "GR00T-WholeBodyControl-Walk.onnx"
POLICY_CMD_VX = 0.5  # Use 0 for Balance; 0.5 for Walk gives moderate forward motion.
G1_POLICY_JOINT_ORDER = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
]
DEFAULT_ANGLES_29 = [
    -0.1,
    0.0,
    0.0,
    0.3,
    -0.2,
    0.0,
    -0.1,
    0.0,
    0.0,
    0.3,
    -0.2,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
]
LEG_KP_STAND = 3000
LEG_KV_STAND = 300


def get_policy_joint_order(joint_names):
    """Map backend joint names to the 29-dim G1 policy order."""
    out = [-1] * len(joint_names)
    policy_lower = [s.lower() for s in G1_POLICY_JOINT_ORDER]
    for g, name in enumerate(joint_names):
        n = (name or "").replace("_joint", "").replace("-", "_").strip().lower()
        for p, pl in enumerate(policy_lower):
            if n == pl or pl in n:
                out[g] = p
                break
    return out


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
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "n", "m"),
        default="g",
        metavar="g|n|m",
        help="Physics: g=Genesis (default), n=Newton, m=MuJoCo",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Max simulation steps (0 = run until Ctrl+C)",
    )
    parser.add_argument(
        "--no-policy",
        dest="policy",
        action="store_false",
        default=True,
        help="Run without policy and hold a default standing pose.",
    )
    args = parser.parse_args()

    backend = {"g": "genesis", "n": "newton", "m": "mujoco"}[args.backend]

    runner = None
    onnx_path = _onnx_path()
    if args.policy:
        if not os.path.isfile(onnx_path):
            print(f"[WARNING] ONNX not found: {onnx_path}")
            return
        from examples.robot.runners.g1_gr00t_policy_runner import G1PolicyRunner

        runner = G1PolicyRunner(onnx_path, default_height=G1_INITIAL_Z)
        env_cfg = runner.get_env_cfg()
    else:
        env_cfg = {
            "base_init_pos": [0.0, 0.0, G1_INITIAL_Z],
            "base_init_quat": [1.0, 0.0, 0.0, 0.0],
            "joint_names": list(G1_POLICY_JOINT_ORDER),
        }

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

    if backend == "newton" and args.cpu and args.vis:
        print(
            "[Newton] CPU: viewer redraw is throttled by default; disable with "
            "UNISIS_NEWTON_VIEWER_THROTTLE=0 if you accept UI stalls."
        )

    plane_z = 0.0
    sim.add_entity({"type": "plane", "position": [0, 0, plane_z]})
    g1_urdf = resolve_asset_path_preset("g1", project_root=_root)
    base_init_pos = list(env_cfg.get("base_init_pos", [0.0, 0.0, G1_INITIAL_Z]))
    base_init_quat = list(env_cfg.get("base_init_quat", [1.0, 0.0, 0.0, 0.0]))
    g1_cfg = {
        "type": "urdf",
        "file": g1_urdf,
        "position": base_init_pos,
        "rotation": base_init_quat,
    }
    if backend == "genesis":
        g1_cfg["prioritize_urdf_material"] = True
    if backend == "newton":
        g1_cfg["enable_self_collisions"] = False
        g1_cfg["approximate_meshes"] = "convex_hull"
    g1_entity = sim.add_entity(g1_cfg)

    scene_kwargs = {}
    if backend == "newton":
        phys_dt = 0.002
        substeps_per_policy = 10
        rigid = RigidOptionsConfig()
        sim_options = SimOptionsConfig(dt=phys_dt, substeps=1, gravity=(0.0, 0.0, -9.81))
        scene_kwargs = {
            "newton_solver": "steel",
            "steel_options": {"drive_mode": "rows"},
        }
        cam_max_fps = 50
    elif backend == "genesis":
        phys_dt = SIM_DT
        substeps_per_policy = 1
        rigid = RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        )
        sim_options = SimOptionsConfig(dt=phys_dt, gravity=(0.0, 0.0, -9.81))
        cam_max_fps = 60
    else:
        phys_dt = 0.001
        substeps_per_policy = 20
        rigid = RigidOptionsConfig()
        sim_options = SimOptionsConfig(dt=phys_dt, substeps=1, gravity=(0.0, 0.0, -9.81))
        cam_max_fps = 60
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(3.0, -3.0, 2.2),
            camera_lookat=(0.0, 0.0, 0.8),
            camera_fov=50,
            max_FPS=cam_max_fps,
        ),
        sim_options=sim_options,
        rigid_options=rigid,
        show_viewer=args.vis,
        enable_unity_sync=args.client,
        **scene_kwargs,
    )
    sensor_handle = None
    if backend != "newton":
        # Attach camera sensor to a link; Newton cameras are not implemented.
        links = g1_entity.get_links()
        print("[G1] links:", links)
        link_name = "head"
        if links:
            link_name = "torso_link"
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

        sim.add_scene_camera(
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
    else:
        print(
            "[G1] Newton backend: scene/entity cameras are skipped (not implemented)."
        )

    sim.build_scene(sync_entity_pose=True)

    if g1_entity.get_joint_count() == 0:
        print("[ERROR] G1 has no joints (backend not ready?)")
        return

    if runner is not None:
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
    else:
        names_all = g1_entity.get_joint_names()
        policy_order = get_policy_joint_order(names_all)
        joint_names = [
            names_all[g] for g in range(len(names_all)) if policy_order[g] >= 0
        ]
        motors_dof_idx = g1_entity.get_joint_indices(joint_names)
        n_motors = len(motors_dof_idx)
        if n_motors == 0:
            print("[ERROR] No standing-pose joints found")
            return
        kp = [LEG_KP_STAND] * min(12, n_motors) + [1000.0] * max(0, n_motors - 12)
        kv = [LEG_KV_STAND] * min(12, n_motors) + [100.0] * max(0, n_motors - 12)
        g1_entity.set_joint_gains(kp[:n_motors], kv[:n_motors], motors_dof_idx)
        stand_pose = DEFAULT_ANGLES_29[:n_motors]
        g1_entity.set_dofs_position(stand_pose, motors_dof_idx)
        print("[INFO] G1 no-policy mode: holding default standing pose.")

    if g1_entity.get_link("pelvis") is None:
        print("[WARNING] pelvis link not found")
        return

    if runner is not None:
        print(f"[INFO] Policy loaded: {onnx_path}")
        print("[G1] Policy control started (Ctrl+C to exit)")
    else:
        print("[G1] No-policy standing mode started (Ctrl+C to exit)")

    step_count = 0
    try:
        while True:
            if runner is not None:
                runner.run_step(
                    sim,
                    g1_entity,
                    height_cmd=G1_INITIAL_Z,
                    cmd_vx=POLICY_CMD_VX,
                )
            else:
                g1_entity.control_joint_positions(
                    DEFAULT_ANGLES_29[:n_motors], motors_dof_idx
                )
            for sub_i in range(substeps_per_policy):
                simulation_substep(
                    sim,
                    backend=backend,
                    substep_index=sub_i,
                    substeps_per_policy_frame=substeps_per_policy,
                )
            pelvis_pos = np.asarray(
                g1_entity.get_link_pose("pelvis")[0], dtype=float
            ).reshape(3)
            if not np.isfinite(pelvis_pos).all():
                raise RuntimeError(
                    f"Non-finite pelvis position at step {step_count}: {pelvis_pos}"
                )
            # Get attached camera frame (optional: save first frame for verification)
            if sensor_handle is not None:
                try:
                    frame = sim.get_sensor_output(sensor_handle)
                    if step_count == 1:
                        rgb = frame.get("rgb")
                        if rgb is not None:
                            out_dir = os.path.join(_root, "outputs")
                            os.makedirs(out_dir, exist_ok=True)
                            out_path = os.path.join(out_dir, "g1_entity_camera_rgb.png")
                            try:
                                import cv2

                                cv2.imwrite(out_path, rgb[..., ::-1])
                            except ImportError:
                                np.save(
                                    os.path.join(out_dir, "g1_entity_camera_rgb.npy"),
                                    rgb,
                                )
                                out_path = out_path.replace(".png", ".npy")
                            print(
                                f"[G1] Saved first RGB frame to {out_path} (link={link_name})"
                            )
                except Exception as e:
                    if step_count % 100 == 0:
                        print(f"[WARNING] get_sensor_output failed: {e}")
            step_count += 1
            if args.steps > 0 and step_count >= args.steps:
                break
            if args.vis or args.client:
                time.sleep(SIM_DT)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
