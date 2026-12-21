"""
G1 29DOF policy demo (Newton/Genesis).

Usage:
  uv run python -m examples.robot.locomotion.g1_29dof_walk -b n --cpu -v   # Newton
"""

from __future__ import annotations

import argparse
import os
import sys

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Allow importing the vendored `newton` package without requiring a separate install.
_NEWTON_REPO_ROOT = os.path.join(_PROJECT_ROOT, "newton")
if _NEWTON_REPO_ROOT not in sys.path:
    sys.path.insert(0, _NEWTON_REPO_ROOT)

from unisis import PolicyStepSchedule, Unisis, simulation_substep
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    ServiceConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root

_root = get_example_root(__file__, path_depth=3)

from examples.robot.runners.g1_29dof_policy_runner import G1_29DOF_ROOT_Z

# Pre-build spawn slightly above settled root to avoid initial interpenetration (see g1_demo G1_INITIAL_Z pattern).
G1_29DOF_SPAWN_Z = G1_29DOF_ROOT_Z + 0.08

# Match example_robot_policy.Example: fps=200, decimation=4 -> policy every 0.02 s.
NATIVE_FPS = 200
NATIVE_FRAME_DT = 1.0 / NATIVE_FPS
NATIVE_DECIMATION = 4
NATIVE_POLICY_PERIOD_S = NATIVE_FRAME_DT * NATIVE_DECIMATION

# Shared Unisis sim step: one Unisis.step() advances PHYS_STEP_DT of simulation time (substeps=1).
# Genesis: scene.step() total time = dt; Newton: inner substeps use dt/substeps then sim_time += dt.
PHYS_STEP_DT = NATIVE_FRAME_DT
PHYS_SUBSTEPS = 1

# After build_scene: set True for infinite physics-only stepping (no policy); Ctrl+C exits to policy loop.
PRE_POLICY_IDLE_SPIN = False

# Episode length: run this many seconds then reset_scene and loop (H1 demo behavior).
EPISODE_SEC = 5.0

GRAVITY = (0.0, 0.0, -9.81)

# Policy body-frame velocity command (edit these module-level constants as needed).
VEL_FWD = 0.05
VEL_LAT = 0.0
VEL_YAW = 0.0

G1_USD_REL = ("usd", "g1_minimal.usd")
G1_YAML_REL = "rl_policies/g1_23dof.yaml"
G1_POLICY_REL = "rl_policies/mjw_g1_23DOF.pt"

SCENE_CAMERA = CameraConfig(
    camera_pos=(3.0, -3.0, 2.2),
    camera_lookat=(0.0, 0.0, 0.8),
    camera_fov=50,
    max_FPS=60,
)


def make_sim_options() -> SimOptionsConfig:
    """Shared simulation settings for Genesis and Newton."""
    return SimOptionsConfig(
        dt=PHYS_STEP_DT,
        substeps=PHYS_SUBSTEPS,
        gravity=GRAVITY,
    )


def make_rigid_options() -> RigidOptionsConfig:
    """
    Single RigidOptionsConfig for create_scene on both backends.
    Genesis uses the full set; NewtonEngine.to_scene_kwargs maps only ``iterations`` (others ignored).
    """
    return RigidOptionsConfig(
        iterations=100,
        ls_iterations=100,
        noslip_iterations=5,
        constraint_timeconst=0.02,
        tolerance=1e-6,
        dt=PHYS_STEP_DT,
        enable_collision=True,
        enable_joint_limit=True,
        max_collision_pairs=1024,
    )


def _ensure_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "PyTorch is required. Install with: uv pip install torch"
        ) from e


def main() -> None:
    parser = argparse.ArgumentParser(
        description="G1 g1_23dof policy: Unisis + Genesis USD or Unisis + Newton (MuJoCo)."
    )
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument(
        "-c", "--cpu", action="store_true", help="Use CPU (Warp device)"
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "n", "m"),
        default="g",
        metavar="g|n|m",
        help="g=Genesis, n=Newton, m=MuJoCo (all via Unisis)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Max policy steps (0 = run until Ctrl+C)",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync",
    )
    parser.add_argument(
        "--no-wire-compare",
        action="store_true",
        help="Do not dump TCP mesh + state wire capture to unisis_wire_compare/<backend>/",
    )
    parser.add_argument(
        "--no-convexify",
        action="store_true",
        help="Use USD collision geometry directly; skip expensive Genesis CoACD decomposition.",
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
    args = parser.parse_args()

    _ensure_torch()
    import time

    import newton.utils as newton_utils

    backend_name = {"g": "genesis", "n": "newton", "m": "mujoco"}[args.backend]
    if args.client and not args.no_wire_compare:
        os.environ["UNISIS_WIRE_COMPARE"] = "1"
        os.environ["UNISIS_WIRE_COMPARE_BACKEND"] = backend_name

    # Resolves cache under ~/Library/Caches/newton/...; may call git ls-remote / clone (no log until done).
    print(
        "[g1_29dof] Resolving unitree_g1 assets (git/network can take 30s+ on first run or slow links)..."
    )
    asset_dir = str(newton_utils.download_asset("unitree_g1"))
    usd_path = os.path.join(asset_dir, *G1_USD_REL)
    if args.backend == "m":
        yaml_path = os.path.join(asset_dir, "rl_policies/g1_29dof.yaml")
        policy_path = os.path.join(asset_dir, "rl_policies/mjw_g1_29DOF.pt")
    else:
        yaml_path = os.path.join(asset_dir, G1_YAML_REL)
        policy_path = os.path.join(asset_dir, G1_POLICY_REL)
    if args.backend != "m" and not os.path.isfile(usd_path):
        raise FileNotFoundError(f"USD not found: {usd_path}")
    if not os.path.isfile(policy_path):
        raise FileNotFoundError(f"Policy not found: {policy_path}")

    from examples.robot.runners.g1_29dof_policy_runner import G1IsaacPolicyRunner

    device_str = "cpu" if args.cpu else None
    runner = G1IsaacPolicyRunner(
        asset_dir,
        policy_path,
        yaml_path,
        device=device_str,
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

    if backend_name == "mujoco":
        urdf_29 = os.path.join(asset_dir, "urdf", "g1_29dof_with_hand.urdf")
        if not os.path.isfile(urdf_29):
            from unisis.utils import resolve_asset_path_preset

            urdf_29 = resolve_asset_path_preset("g1", project_root=_root)
        g1_cfg = {
            "type": "urdf",
            "file": urdf_29,
            "position": [0.0, 0.0, G1_29DOF_SPAWN_Z],
            "rotation": [1.0, 0.0, 0.0, 0.0],
        }
    else:
        g1_cfg = {
            "type": "usd",
            "file": usd_path,
            "position": [0.0, 0.0, G1_29DOF_SPAWN_Z],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "convexify": not args.no_convexify,
            "decimate": False,
        }
        if not args.no_convexify:
            g1_cfg["decompose_robot_error_threshold"] = 0.0

    schedule = PolicyStepSchedule(
        policy_period_s=NATIVE_POLICY_PERIOD_S,
        sim_dt_genesis=PHYS_STEP_DT,
        sim_dt_newton_physics=PHYS_STEP_DT,
    )
    n_sub = schedule.newton_physics_steps_per_policy()
    if n_sub != NATIVE_DECIMATION:
        print(
            f"[g1_29dof] WARNING: physics steps per policy ({n_sub}) != NATIVE_DECIMATION "
            f"({NATIVE_DECIMATION}); check PHYS_STEP_DT / NATIVE_POLICY_PERIOD_S."
        )

    episode_policy_steps = (
        int(args.episode_sec / max(1e-9, schedule.policy_period_s))
        if args.episode_sec > 0
        else 0
    )

    sim = Unisis(
        backend=backend_name,
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()
    g1_entity = sim.add_entity(g1_cfg)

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
    sim.build_scene(sync_entity_pose=True)

    if PRE_POLICY_IDLE_SPIN:
        print("[g1_29dof] Idle physics (no policy); Ctrl+C to continue to policy.")
        try:
            while True:
                simulation_substep(
                    sim,
                    backend=backend_name,
                    substep_index=0,
                    substeps_per_policy_frame=1,
                )
                time.sleep(PHYS_STEP_DT)
        except KeyboardInterrupt:
            print("[g1_29dof] Idle loop stopped; starting policy.")

    if backend_name == "newton":
        scene = sim.get_scene()
        if scene is None:
            raise RuntimeError("Newton scene not built")
        runner.setup_newton_initial(scene)
        runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
        # Re-snapshot initial state so reset_scene restores the standing pose (not build-time USD defaults).
        g1_entity.update_from_backend()
        g1_entity.save_initial_state()
        runner.reset_action_state()

        def _on_reset_newton():
            runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
            runner.reset_action_state()

        sim.register_reset_callback(_on_reset_newton)

        print(
            f"[g1_29dof] backend=newton usd={os.path.basename(usd_path)} "
            f"policy={os.path.basename(policy_path)} | policy every {n_sub} physics step(s) "
            f"(~{schedule.policy_period_s:.4f}s)"
        )

        total_policy_steps = 0
        try:
            print(
                f"[g1_29dof] Auto reset: {'OFF' if episode_policy_steps <= 0 else f'every {args.episode_sec:.2f}s'}"
            )
            while True:
                if episode_policy_steps <= 0:
                    runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
                    runner.step_newton(scene)
                    for k in range(n_sub):
                        simulation_substep(
                            sim,
                            backend="newton",
                            substep_index=k,
                            substeps_per_policy_frame=n_sub,
                        )
                    total_policy_steps += 1
                    if args.steps > 0 and total_policy_steps >= args.steps:
                        break
                    time.sleep(schedule.policy_period_s)
                else:
                    for _ in range(episode_policy_steps):
                        runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
                        runner.step_newton(scene)
                        for k in range(n_sub):
                            simulation_substep(
                                sim,
                                backend="newton",
                                substep_index=k,
                                substeps_per_policy_frame=n_sub,
                            )
                        total_policy_steps += 1
                        if args.steps > 0 and total_policy_steps >= args.steps:
                            break
                        time.sleep(schedule.policy_period_s)
                    if args.steps > 0 and total_policy_steps >= args.steps:
                        break
                    sim.reset_scene()
                    print("[g1_29dof] Scene reset, restarting episode.")
        except KeyboardInterrupt:
            print("Interrupted")
        finally:
            sim.stop_sync()
            sim.close_scene()
            print("Done.")
        return

    runner.build_genesis_dof_indices(g1_entity)
    runner.apply_genesis_initial_pose(g1_entity)
    runner.apply_genesis_actuator_gains(g1_entity)
    runner.capture_genesis_joint_pos_initial(g1_entity)
    # Re-snapshot initial state so reset_scene restores the standing pose (not build-time USD defaults).
    g1_entity.update_from_backend()
    g1_entity.save_initial_state()
    runner.reset_action_state()

    def _on_reset_genesis():
        runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
        runner.reset_action_state()

    sim.register_reset_callback(_on_reset_genesis)

    runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
    print(
        f"[g1_29dof] backend={backend_name} asset={os.path.basename(g1_cfg['file'])} "
        f"policy={os.path.basename(policy_path)} | PHYS_STEP_DT={PHYS_STEP_DT}, "
        f"policy every {n_sub} physics step(s) (~{schedule.policy_period_s:.4f}s), same loop as Newton"
    )
    print(
        f"[g1_29dof] Base height: ROOT_Z={G1_29DOF_ROOT_Z}m (after apply_pose), "
        f"SPAWN_Z={G1_29DOF_SPAWN_Z}m (pre-build entity)."
    )

    total_policy_steps = 0
    try:
        print(
            f"[g1_29dof] Auto reset: {'OFF' if episode_policy_steps <= 0 else f'every {args.episode_sec:.2f}s'}"
        )
        while True:
            if episode_policy_steps <= 0:
                runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
                runner.step_genesis(g1_entity)
                for k in range(n_sub):
                    simulation_substep(
                        sim,
                        backend=backend_name,
                        substep_index=k,
                        substeps_per_policy_frame=n_sub,
                    )
                total_policy_steps += 1
                if args.steps > 0 and total_policy_steps >= args.steps:
                    break
                time.sleep(schedule.policy_period_s)
            else:
                for _ in range(episode_policy_steps):
                    runner.set_command(VEL_FWD, VEL_LAT, VEL_YAW)
                    runner.step_genesis(g1_entity)
                    for k in range(n_sub):
                        simulation_substep(
                            sim,
                            backend=backend_name,
                            substep_index=k,
                            substeps_per_policy_frame=n_sub,
                        )
                    total_policy_steps += 1
                    if args.steps > 0 and total_policy_steps >= args.steps:
                        break
                    time.sleep(schedule.policy_period_s)
                if args.steps > 0 and total_policy_steps >= args.steps:
                    break
                sim.reset_scene()
                print("[g1_29dof] Scene reset, restarting episode.")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
