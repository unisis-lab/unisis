"""
Go2 quadruped: Unisis API example with policy-controlled walking.
Usage: python -m examples.unisis_example.go2_demo -v --cpu
"""

import argparse
import time

import numpy as np
import torch

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import (
    get_example_root,
    resolve_asset_path_preset,
    resolve_policy_log_dir,
)

_root = get_example_root(__file__)
from examples.unisis_example.go2_policy_runner import Go2PolicyRunner

# ---------- Config (edit here; sync host/port in unisis/config.yaml) ----------
MODEL_DIR = None
EXP_NAME = "go2-walking"
CKPT = 400
COMMAND_VX, COMMAND_VY, COMMAND_OMEGA = 0.5, -0.17, 0.0
SETTLE_STEPS = 10


def main():
    parser = argparse.ArgumentParser(description="Go2 Unisis example")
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

    log_dir = resolve_policy_log_dir(_root, model_dir=MODEL_DIR, exp_name=EXP_NAME)

    device = torch.device("cpu" if args.cpu else "cuda")
    runner = Go2PolicyRunner(log_dir, CKPT, device)
    env_cfg = runner.get_env_cfg()
    joint_names = runner.get_joint_names()
    commands = torch.tensor(
        [[COMMAND_VX, COMMAND_VY, COMMAND_OMEGA]], dtype=torch.float32, device=device
    )

    cfg = load_default()
    service = cfg["service"] if args.client else None
    if not args.client:
        print(
            "[Unity] Sync disabled with --no-client; remove it and start this demo first, then run Unity."
        )

    sim = Unisis(
        backend="pybullet",
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    sim_dt = 0.02
    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    go2_urdf = resolve_asset_path_preset("go2", project_root=_root)
    base_init_pos = list(env_cfg.get("base_init_pos", [0, 0, 0.34]))
    base_init_quat = list(env_cfg.get("base_init_quat", [1.0, 0.0, 0.0, 0.0]))
    go2_entity = sim.add_entity(
        {
            "type": "urdf",
            "file": go2_urdf,
            "position": base_init_pos,
            "rotation": base_init_quat,
        }
    )

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.0, 0.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
            max_FPS=int(0.5 / sim_dt),
        ),
        sim_options=SimOptionsConfig(dt=sim_dt, substeps=2, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            dt=sim_dt,
            constraint_solver="Newton",
            enable_collision=True,
            enable_joint_limit=True,
            max_collision_pairs=30,
        ),
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )
    sim.build_scene(sync_entity_pose=True)

    motors_dof_idx = go2_entity.get_joint_indices(joint_names)

    default_dof_pos = runner.get_default_dof_pos()
    go2_entity.set_dofs_position(default_dof_pos.cpu().numpy().tolist(), motors_dof_idx)

    print("[Go2] Policy walking started (Ctrl+C to exit)")
    try:
        with torch.no_grad():
            while True:
                runner.run_step(sim, go2_entity, joint_names, commands)
                time.sleep(
                    sim_dt
                )  # fixed sleep so step rate = 1/sim_dt, same motion speed on any machine
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
