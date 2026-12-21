"""
Unitree H1 walk demo (policy tuned for Genesis; ``_walk_g`` = Genesis-primary, same naming idea as ``g1_29dof_walk_gn``).

Load H1 URDF + unitree_rl_gym ``motion.pt``, stand/walk under Unisis.
Requires the ``assets/`` submodule initialized (``assets/h1_description`` and ``assets/h1_policies``).

Backends: ``-b g`` Genesis (default, recommended), ``-b n`` Newton (experimental; policy may not track training).

Run (from repo root, Genesis + viewer + CPU):
  uv run python -m examples.robot.locomotion.h1_walk -b g -c -v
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

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    ServiceConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root, resolve_asset_path_preset

# H1 default leg joint positions (10D, consistent with policy)
DEFAULT_H1_LEG_10 = np.array(
    [
        0.0,
        0.0,
        -0.1,
        0.3,
        -0.2,
        0.0,
        0.0,
        -0.1,
        0.3,
        -0.2,
    ],
    dtype=np.float32,
)

_root = get_example_root(__file__, path_depth=3)

# Consistent with G1 demo: 50Hz step frequency (SIM_DT=0.02), matches unitree_rl_gym control period
SIM_DT = 0.02
# Episode length: run this many seconds then reset_scene and loop
EPISODE_SEC = 5.0
STEPS_PER_EPISODE = int(EPISODE_SEC / SIM_DT)
# unitree_rl_gym h1_config init_state.pos z=1.0
H1_INITIAL_Z = 1.0
# Newton: lighter XPBD + spawn/plane tweaks (URDF feet vs plane)
H1_NEWTON_PLANE_Z = -0.02
H1_NEWTON_SPAWN_Z_EXTRA = 0.02
H1_NEWTON_XPBD_ITERATIONS = 8
# unitree_rl_gym h1_config control.stiffness/damping leg joint order: hip_yaw, hip_roll, hip_pitch, knee, ankle ×2
H1_LEG_KP = [150, 150, 150, 200, 40, 150, 150, 150, 200, 40]
H1_LEG_KV = [2, 2, 2, 4, 2, 2, 2, 2, 4, 2]
# Velocity commands: 0=stand, 0.2~0.5=walk (too high may be unstable)
POLICY_CMD_VX = 0.35  # 0.35  # Default slow forward movement
POLICY_CMD_VY = 0.0
POLICY_CMD_YAW = 0.0
# Before reset_scene(): run this many steps with policy OFF and pose forced to initial,
# so residual forces/control settle. At SIM_DT=0.02, 300 steps ≈ 6 s.
RAMP_DOWN_STEPS = 300


def _h1_urdf(project_root):
    return resolve_asset_path_preset("h1", project_root=project_root)


def _policy_path():
    return os.path.abspath(os.path.join(_root, "assets", "h1_policies", "motion.pt"))


def main():
    parser = argparse.ArgumentParser(
        description="H1 Unisis example (unitree_rl_gym .pt)"
    )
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
        "--no-policy",
        dest="policy",
        action="store_false",
        default=True,
        help="Run without policy (stand only)",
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
        "--episode-sec",
        type=float,
        default=EPISODE_SEC,
        help="Episode length before auto reset; <=0 disables auto reset (recommended for Newton).",
    )
    parser.add_argument(
        "--with-cargo",
        dest="with_cargo",
        action="store_true",
        default=False,
        help="Create the hand cargo box (disabled by default for cleaner Newton testing).",
    )
    parser.add_argument(
        "--debug-policy-frames",
        type=int,
        default=0,
        help="Print policy observation/action details for the first N policy steps.",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=8890,
        help="Unity sync TCP port to listen on (overrides config.yaml service.port).",
    )
    parser.add_argument(
        "--mesh-port",
        type=int,
        default=8891,
        help="Mesh HTTP port to serve outputs/render_mesh_data (overrides config.yaml service.mesh_http_port).",
    )
    args = parser.parse_args()

    backend = {"g": "genesis", "n": "newton", "m": "mujoco"}[args.backend]

    h1_urdf = _h1_urdf(_root)
    if not os.path.isfile(h1_urdf):
        print(f"[ERROR] H1 URDF not found: {h1_urdf}")
        print("Run first: python scripts/download_h1_assets.py")
        return

    policy_path = _policy_path()
    use_policy = args.policy and os.path.isfile(policy_path)
    if args.policy and not os.path.isfile(policy_path):
        print(f"[WARNING] Policy not found: {policy_path}")
        print("Run: python scripts/download_h1_assets.py")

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
        print("[Unity] Sync disabled; start Unity after this demo if needed.")

    sim = Unisis(
        backend=backend,
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    if backend == "newton" and args.vis:
        print(
            "[Newton] H1 on XPBD is experimental; prefer -b g for training-faithful physics. "
            "Use lower command speed and avoid extra helper bodies for more stable visualization."
        )
        if args.cpu:
            print(
                "[Newton] CPU: OpenGL redraw is throttled by default (events still pumped during solve). "
                "UNISIS_NEWTON_VIEWER_THROTTLE=0 forces every-frame draw if you accept UI stalls."
            )

    # Newton default: no periodic reset so policy walking can be observed continuously.
    episode_steps = int(args.episode_sec / SIM_DT) if args.episode_sec > 0 else 0
    if backend == "newton" and args.episode_sec > 0:
        print(
            f"[Newton] Auto reset every {args.episode_sec:.2f}s is enabled; pass --episode-sec 0 for continuous walking."
        )
    elif backend == "newton" and args.episode_sec <= 0:
        print("[Newton] Auto reset disabled; running continuously.")

    plane_z = H1_NEWTON_PLANE_Z if backend == "newton" else 0.0
    sim.add_entity({"type": "plane", "position": [0, 0, plane_z]})

    h1_spawn_z = float(H1_INITIAL_Z)
    if backend == "newton":
        h1_spawn_z += H1_NEWTON_SPAWN_Z_EXTRA

    h1_cfg: dict = {
        "type": "urdf",
        "file": h1_urdf,
        "position": [0.0, 0.0, h1_spawn_z],
        "rotation": [1.0, 0.0, 0.0, 0.0],
    }
    if backend == "genesis":
        h1_cfg["prioritize_urdf_material"] = True
    if backend == "newton":
        h1_cfg["enable_self_collisions"] = False

    h1_entity = sim.add_entity(h1_cfg)

    # Optional cargo box: disabled by default to keep Newton test scene minimal/stable.
    box_entity = None
    box_size = [0.2, 0.8, 0.1]
    estimated_box_pos = [0.25, 0.0, h1_spawn_z + 0.15]
    if args.with_cargo:
        box_cfg: dict = {
            "type": "box",
            "size": box_size,
            "position": estimated_box_pos,
            "density": 100,
            "surface_color": [0.8, 0.8, 0.9],
            "collision": True,
        }
        # Newton: dynamic free bodies ignore set_position after build; use kinematic CR so hand placement applies.
        if backend == "newton":
            box_cfg["gravity_compensation"] = True
        box_entity = sim.add_entity(box_cfg)
        print(
            f"[INFO] Created lightweight box (size: {box_size}, initial position: {estimated_box_pos})"
        )
    elif backend == "newton":
        print("[Newton] Cargo box disabled (use --with-cargo to enable).")

    if backend == "newton":
        rigid = RigidOptionsConfig(
            dt=SIM_DT,
            iterations=H1_NEWTON_XPBD_ITERATIONS,
            constraint_solver="Newton",
            enable_collision=True,
            enable_joint_limit=True,
            max_collision_pairs=50,
        )
        sim_options = SimOptionsConfig(dt=SIM_DT, substeps=1, gravity=(0.0, 0.0, -9.81))
        cam_max_fps = max(30, min(90, int(1.0 / SIM_DT)))
    elif backend == "genesis":
        rigid = RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        )
        sim_options = SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81))
        cam_max_fps = 60
    else:
        rigid = RigidOptionsConfig()
        sim_options = SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81))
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
    )
    sim.build_scene(sync_entity_pose=True)

    # After build_scene, update box position to hand position
    try:
        if box_entity is None:
            raise RuntimeError("box disabled")
        # Get right hand position (R_hand_base_link)
        hand_link_name = "R_hand_base_link"
        hand_link = h1_entity.get_link(hand_link_name)
        hand_pos = None

        if hand_link is not None:
            # Try to get position from link information
            if isinstance(hand_link, dict) and "position" in hand_link:
                hand_pos = hand_link["position"]
            elif hasattr(hand_link, "get_pos"):
                try:
                    pos = hand_link.get_pos()
                    # Handle tensor format
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu()
                    if hasattr(pos, "numpy"):
                        pos = pos.numpy()
                    if hasattr(pos, "flatten"):
                        pos = pos.flatten()
                    if len(pos.shape) > 1:
                        pos = pos[0]
                    if len(pos) >= 3:
                        hand_pos = pos[:3].tolist()
                except Exception:
                    pass

        # If hand position is successfully obtained, update box position
        if hand_pos is not None:
            box_pos = [hand_pos[0], hand_pos[1], hand_pos[2] + 0.1]
            box_entity.set_position(box_pos)
            box_entity.sync_to_backend()
            print(
                f"[INFO] Updated box position to hand position: {box_pos} (hand position: {hand_pos})"
            )
        else:
            print(
                f"[INFO] Unable to get hand position, box remains at estimated position: {estimated_box_pos}"
            )
    except Exception as e:
        if box_entity is not None:
            print(f"[WARNING] Failed to update box position: {e}")

    # Set material tags for the box, used for Unity-side material mapping
    if box_entity is not None:
        sim.register_entity_tags(box_entity, ["h1_cargo"])

    if h1_entity.get_joint_count() == 0:
        print("[ERROR] H1 has no joints")
        return

    runner = None
    motors_dof_idx = []
    if use_policy:
        try:
            from examples.robot.runners.h1_policy_runner import H1PolicyRunner

            runner = H1PolicyRunner(policy_path, default_height=H1_INITIAL_Z)
            if args.debug_policy_frames > 0:
                runner.set_debug(args.debug_policy_frames, label=backend)
            motors_dof_idx = runner.setup_entity(h1_entity)[0]
            if len(motors_dof_idx) < 10:
                print(
                    "[WARNING] Fewer than 10 policy joints mapped; policy may not work."
                )
            mode = "standing" if POLICY_CMD_VX == 0 else "walking"
            print(
                f"[INFO] H1 policy loaded; {mode} (cmd_vx={POLICY_CMD_VX}). "
                "Set POLICY_CMD_VX in script to adjust."
            )
        except Exception as e:
            print(f"[WARNING] Policy load failed: {e}; running without policy.")
            runner = None
    if not motors_dof_idx:
        # No policy or load failed: still parse DOF in policy 10 leg joint order for standing pose and PD
        from examples.robot.runners.h1_policy_runner import get_policy_joint_order

        names = h1_entity.get_joint_names()
        po = get_policy_joint_order(names)
        policy_ordered_names = []
        for p in range(10):
            for g, name in enumerate(names):
                if int(po[g]) == p:
                    policy_ordered_names.append(name)
                    break
        motors_dof_idx = (
            h1_entity.get_joint_indices(policy_ordered_names)
            if policy_ordered_names
            else []
        )

    # Initial standing pose + PD gains (consistent with unitree_rl_gym h1_config)
    if motors_dof_idx:
        h1_entity.set_dofs_position(DEFAULT_H1_LEG_10.tolist(), motors_dof_idx)
        kp = (
            H1_LEG_KP
            if isinstance(H1_LEG_KP, list)
            else [H1_LEG_KP] * len(motors_dof_idx)
        )
        kv = (
            H1_LEG_KV
            if isinstance(H1_LEG_KV, list)
            else [H1_LEG_KV] * len(motors_dof_idx)
        )
        h1_entity.set_joint_gains(
            kp[: len(motors_dof_idx)], kv[: len(motors_dof_idx)], motors_dof_idx
        )
        print(
            f"[INFO] Set standing pose and PD (kp/kv from h1_config) for {len(motors_dof_idx)} leg DOFs."
        )

    # Re-snapshot initial state so reset_scene restores standing pose + box at hand (not build-time state)
    for entity in sim.get_entity_manager().get_all_entities():
        entity.update_from_backend()
        entity.save_initial_state()

    # Modes: normal / ramp_down. Ramp-down stops the policy without resetting pose.
    phase = ["normal"]

    def _apply_policy_before_step(sim, step_index):
        if phase[0] == "ramp_down":
            # Policy off only. No pose restore — sim runs freely for RAMP_DOWN_STEPS, then one-shot reset.
            return
        if runner is None:
            return
        try:
            runner.run_step(
                sim,
                h1_entity,
                cmd_vx=POLICY_CMD_VX,
                cmd_vy=POLICY_CMD_VY,
                cmd_yaw=POLICY_CMD_YAW,
            )
            if step_index == 0 and motors_dof_idx:
                print(
                    f"[H1] Step 0: motors_dof_idx={motors_dof_idx[:10]}, policy active."
                )
        except Exception as e:
            print(f"[WARNING] policy step: {e}")

    sim.register_step_callback("before", _apply_policy_before_step)

    def _on_reset():
        if runner is not None:
            runner.reset()

    sim.register_reset_callback(_on_reset)
    if episode_steps > 0:
        print(
            f"[H1] Demo started: {args.episode_sec:.2f}s per episode, then reset (Ctrl+C to exit)"
        )
    else:
        print("[H1] Demo started: continuous run without auto reset (Ctrl+C to exit)")

    total_steps = 0
    try:
        while True:
            if episode_steps <= 0:
                sim.step()
                total_steps += 1
                if args.steps > 0 and total_steps >= args.steps:
                    break
                time.sleep(SIM_DT)
                continue
            for _ in range(episode_steps):
                sim.step()
                total_steps += 1
                if args.steps > 0 and total_steps >= args.steps:
                    break
                time.sleep(SIM_DT)
            if args.steps > 0 and total_steps >= args.steps:
                break
            sim.reset_scene()
            print("[H1] Scene reset, restarting episode.")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
