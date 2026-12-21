"""
Go2 quadruped: Unisis API example with policy-controlled walking.
Requires: uv sync --extra go2 [--extra newton if -b n]
Usage: uv run python -m examples.robot.locomotion.go2_walk -v --cpu
        Backend: g=Genesis, n=Newton; scene is plane + URDF (floating base).
"""

import argparse
import os
import time

import torch

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    ServiceConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import (
    get_example_root,
    resolve_asset_path_preset,
    resolve_policy_log_dir,
)

_root = get_example_root(__file__, path_depth=3)

# ---------- Config (edit here; sync host/port in unisis/config.yaml) ----------
MODEL_DIR = None
EXP_NAME = "go2-walking"
CKPT = 400
COMMAND_VX, COMMAND_VY, COMMAND_OMEGA = 0.5, -0.17, 0.0
SETTLE_STEPS = 10
# Extra upward shift for spawn height in this demo (meters); helps initial clearance vs. ground plane.
GO2_SPAWN_Z_LIFT = 0.04
# Newton: URDF foot collision spheres vs. visual soles + XPBD contact — a bit more lift and lower plane.
GO2_NEWTON_SPAWN_Z_EXTRA = 0.035
GO2_NEWTON_PLANE_Z = -0.02
# Newton XPBD: keep low for quadruped + feet contacts on CPU; raise slightly if physics looks too soft.
GO2_NEWTON_XPBD_ITERATIONS = 8

# Episode length: run this many seconds then reset_scene and loop.
EPISODE_SEC = 5.0

DEFAULT_GO2_JOINT_NAMES = [
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
]
DEFAULT_GO2_DOF_POS = [
    0.0,
    0.8,
    -1.5,
    0.0,
    0.8,
    -1.5,
    0.0,
    1.0,
    -1.5,
    0.0,
    1.0,
    -1.5,
]


def main():
    parser = argparse.ArgumentParser(description="Go2 Unisis example")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "n", "m"),
        default="g",
        metavar="g|n|m",
        help="Physics backend: g=Genesis (default), n=Newton, m=MuJoCo",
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
        help="Disable Unity sync (enabled by default)",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=9888,
        help="Unity sync TCP port to listen on (overrides config.yaml service.port).",
    )
    parser.add_argument(
        "--mesh-port",
        type=int,
        default=8889,
        help="Mesh HTTP port to serve outputs/render_mesh_data (overrides config.yaml service.mesh_http_port).",
    )
    parser.add_argument(
        "--episode-sec",
        type=float,
        default=EPISODE_SEC,
        help="Episode length before auto reset; <=0 disables auto reset (continuous run).",
    )
    parser.add_argument(
        "--log-dir",
        default=MODEL_DIR,
        help="Directory containing cfgs.pkl and model_<checkpoint>.pt",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=CKPT,
        help="Policy checkpoint number (default: 400)",
    )
    parser.add_argument(
        "--no-policy",
        dest="policy",
        action="store_false",
        default=True,
        help="Run without policy (stand only)",
    )
    args = parser.parse_args()

    log_dir = resolve_policy_log_dir(_root, model_dir=args.log_dir, exp_name=EXP_NAME)
    cfgs_path = os.path.join(log_dir, "cfgs.pkl")
    use_policy = args.policy and os.path.isfile(cfgs_path)
    if args.policy and not os.path.isfile(cfgs_path):
        print(
            f"[WARNING] Go2 policy config not found: {cfgs_path}; running in standing-pose mode "
            "(pass --log-dir to use an RSL-RL checkpoint)."
        )

    device = torch.device("cpu" if args.cpu else "cuda")
    if use_policy:
        from examples.robot.runners.go2_policy_runner import Go2PolicyRunner

        runner = Go2PolicyRunner(log_dir, args.checkpoint, device)
        env_cfg = runner.get_env_cfg()
        joint_names = runner.get_joint_names()
        default_dof_pos_list = runner.get_default_dof_pos().cpu().numpy().tolist()
    else:
        runner = None
        env_cfg = {
            "base_init_pos": [0.0, 0.0, 0.34],
            "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        }
        joint_names = list(DEFAULT_GO2_JOINT_NAMES)
        default_dof_pos_list = list(DEFAULT_GO2_DOF_POS)
    commands = torch.tensor(
        [[COMMAND_VX, COMMAND_VY, COMMAND_OMEGA]], dtype=torch.float32, device=device
    )

    cfg = load_default()
    if args.client:
        base = cfg["service"]
        service = ServiceConfig(
            host=base.host,
            port=int(args.unity_port),
            mesh_http_port=int(args.mesh_port),
            mesh_url_host=base.mesh_url_host,
        )
    else:
        service = None
    if not args.client:
        print(
            "[Unity] Sync disabled with --no-client; remove it and start this demo first, then run Unity."
        )

    backend = {"g": "genesis", "n": "newton", "m": "mujoco"}[args.backend]
    sim = Unisis(
        backend=backend,
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()
    if backend == "newton" and args.vis:
        print(
            "[Newton] RL policy targets other simulators (e.g. Isaac Gym); XPBD may diverge. "
            "If the dog vanishes and a pink/magenta sphere shoots upward, that is usually a **foot "
            "collision sphere** from the URDF, colored by the viewer—not a separate object bug."
        )
        if args.cpu:
            print(
                "[Newton] CPU: viewer redraw is throttled by default so the window stays responsive; "
                "set UNISIS_NEWTON_VIEWER_THROTTLE=0 to force full-rate redraw (may beach-ball). "
                "Use GPU (omit --cpu) when available."
            )

    sim_dt = 0.02
    plane_z = GO2_NEWTON_PLANE_Z if backend == "newton" else 0.0
    sim.add_entity({"type": "plane", "position": [0, 0, plane_z]})
    go2_urdf = resolve_asset_path_preset("go2", project_root=_root)
    base_init_pos = list(env_cfg.get("base_init_pos", [0, 0, 0.34]))
    if len(base_init_pos) >= 3:
        base_init_pos[2] = float(base_init_pos[2]) + GO2_SPAWN_Z_LIFT
        if backend == "newton":
            base_init_pos[2] += GO2_NEWTON_SPAWN_Z_EXTRA
    base_init_quat = list(env_cfg.get("base_init_quat", [1.0, 0.0, 0.0, 0.0]))
    go2_cfg = {
        "type": "urdf",
        "file": go2_urdf,
        "position": base_init_pos,
        "rotation": base_init_quat,
    }
    # Self-collision explodes XPBD contact work for legged URDFs; policy was trained without needing it here.
    if backend == "newton":
        go2_cfg["enable_self_collisions"] = False
    go2_entity = sim.add_entity(go2_cfg)

    # Genesis: 2 substeps. Newton: 1 substep + modest XPBD iterations so ViewerGL stays responsive on CPU.
    sim_substeps = 1 if backend == "newton" else 2
    rigid_kw = dict(
        constraint_solver="Newton",
        enable_collision=True,
        enable_joint_limit=True,
        max_collision_pairs=30,
    )
    if backend == "newton":
        rigid_kw["iterations"] = GO2_NEWTON_XPBD_ITERATIONS
    rigid_options = RigidOptionsConfig(**rigid_kw)

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.0, 0.0, 2.5),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
            max_FPS=max(30, min(90, int(1.0 / sim_dt))),
        ),
        sim_options=SimOptionsConfig(
            dt=sim_dt, substeps=sim_substeps, gravity=(0.0, 0.0, -9.81)
        ),
        rigid_options=rigid_options,
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )
    sim.build_scene(sync_entity_pose=True)

    motors_dof_idx = go2_entity.get_joint_indices(joint_names)
    go2_entity.set_joint_gains(
        [20.0] * len(motors_dof_idx),
        [0.5] * len(motors_dof_idx),
        motors_dof_idx,
    )

    go2_entity.set_dofs_position(default_dof_pos_list, motors_dof_idx)
    # Snapshot initial state after we set the desired start pose so reset_scene restores it.
    go2_entity.update_from_backend()
    go2_entity.save_initial_state()

    if runner is not None:
        sim.register_reset_callback(runner.reset)

    episode_steps = int(args.episode_sec / sim_dt) if args.episode_sec > 0 else 0
    if episode_steps > 0:
        print(
            f"[Go2] Auto reset every {args.episode_sec:.2f}s ({episode_steps} steps)."
        )
    else:
        print("[Go2] Auto reset disabled; running continuously.")

    def _step_once():
        if runner is not None:
            runner.run_step(sim, go2_entity, joint_names, commands)
        else:
            go2_entity.control_joint_positions(default_dof_pos_list, motors_dof_idx)
            sim.step()

    print("[Go2] Walking/standing loop started (Ctrl+C to exit)")
    total_steps = 0
    try:
        with torch.no_grad():
            while True:
                if episode_steps <= 0:
                    _step_once()
                    total_steps += 1
                    if args.steps > 0 and total_steps >= args.steps:
                        break
                    time.sleep(sim_dt)
                else:
                    for _ in range(episode_steps):
                        _step_once()
                        total_steps += 1
                        if args.steps > 0 and total_steps >= args.steps:
                            break
                        time.sleep(sim_dt)
                    if args.steps > 0 and total_steps >= args.steps:
                        break
                    sim.reset_scene()
                    print("[Go2] Scene reset, restarting episode.")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
