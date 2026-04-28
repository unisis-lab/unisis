"""
Unitree H1 humanoid demo (PyBullet): same stand/walk as h1_demo.py, using PyBullet backend.
- CPU mode, PyBullet built-in viewer on by default.
- Run first: python scripts/download_h1_assets.py
Usage: python examples/unisis_example/h1_demo_pybullet.py
       python examples/unisis_example/h1_demo_pybullet.py --no-viewer
"""

import argparse
import os
import sys
import time

import numpy as np

# Ensure project root on path
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

from unisis import Unisis
from unisis.engine.config import Device, SimOptionsConfig
from unisis.utils import get_example_root, resolve_asset_path_preset

_root = get_example_root(__file__)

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

# 50Hz step (SIM_DT=0.02), matches unitree_rl_gym control period
SIM_DT = 0.02
EPISODE_SEC = 10.0
STEPS_PER_EPISODE = int(EPISODE_SEC / SIM_DT)
H1_INITIAL_Z = 1.0
H1_LEG_KP = [150, 150, 150, 200, 40, 150, 150, 150, 200, 40]
H1_LEG_KV = [2, 2, 2, 4, 2, 2, 2, 2, 4, 2]
POLICY_CMD_VX = 0.35
POLICY_CMD_VY = 0.0
POLICY_CMD_YAW = 0.0


def _h1_urdf(project_root):
    return resolve_asset_path_preset("h1", project_root=project_root)


def _policy_path():
    return os.path.abspath(os.path.join(_root, "assets", "h1_policies", "motion.pt"))


def main():
    parser = argparse.ArgumentParser(
        description="H1 PyBullet Unisis example (unitree_rl_gym .pt)"
    )
    parser.add_argument(
        "--no-viewer",
        dest="show_viewer",
        action="store_false",
        default=True,
        help="Disable PyBullet GUI (default: viewer on)",
    )
    parser.add_argument(
        "-c", "--cpu", action="store_true", default=True, help="Use CPU"
    )
    parser.add_argument(
        "--no-policy",
        dest="policy",
        action="store_false",
        default=True,
        help="Run without policy (stand only)",
    )
    args = parser.parse_args()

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

    sim = Unisis(
        backend="pybullet",
        service=None,
        device=Device.CPU,
    )
    sim.initialize()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    h1_entity = sim.add_entity(
        {
            "type": "urdf",
            "file": h1_urdf,
            "position": [0.0, 0.0, H1_INITIAL_Z],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "use_fixed_base": False,
        }
    )

    box_size = [0.2, 0.8, 0.1]
    estimated_box_pos = [0.25, 0.0, H1_INITIAL_Z + 0.15]
    box_entity = sim.add_entity(
        {
            "type": "box",
            "size": box_size,
            "position": estimated_box_pos,
            "mass": 1.0,
            "surface_color": [0.8, 0.8, 0.9],
        }
    )
    print(
        f"[PyBullet] Created box (size: {box_size}, initial position: {estimated_box_pos})"
    )

    sim.create_scene(
        auto_build=False,
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        show_viewer=args.show_viewer,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)

    # Update box position to hand position if available
    try:
        hand_link_name = "R_hand_base_link"
        hand_link = h1_entity.get_link(hand_link_name)
        hand_pos = None
        if (
            hand_link is not None
            and isinstance(hand_link, dict)
            and "position" in hand_link
        ):
            hand_pos = hand_link["position"]
        if hand_pos is not None:
            box_pos = [hand_pos[0], hand_pos[1], hand_pos[2] + 0.1]
            box_entity.set_position(box_pos)
            box_entity.sync_to_backend()
            print(f"[PyBullet] Updated box position to hand: {box_pos}")
        else:
            print(f"[PyBullet] Box at estimated position: {estimated_box_pos}")
    except Exception as e:
        print(f"[WARNING] Failed to update box position: {e}")

    sim.register_entity_tags(box_entity, ["h1_cargo"])

    if h1_entity.get_joint_count() == 0:
        print("[ERROR] H1 has no joints")
        return

    runner = None
    motors_dof_idx = []
    if use_policy:
        try:
            from examples.unisis_example.h1_policy_runner import H1PolicyRunner

            runner = H1PolicyRunner(policy_path, default_height=H1_INITIAL_Z)
            motors_dof_idx = runner.setup_entity(h1_entity)[0]
            if len(motors_dof_idx) < 10:
                print(
                    "[WARNING] Fewer than 10 policy joints mapped; policy may not work."
                )
            print(
                "[PyBullet] H1 policy loaded; standing (cmd=0). Set POLICY_CMD_VX to walk."
            )
        except Exception as e:
            print(f"[WARNING] Policy load failed: {e}; running without policy.")
            runner = None
    if not motors_dof_idx:
        from examples.unisis_example.h1_policy_runner import get_policy_joint_order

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
            f"[PyBullet] Set standing pose and PD for {len(motors_dof_idx)} leg DOFs."
        )

    for entity in sim.get_entity_manager().get_all_entities():
        entity.update_from_backend()
        entity.save_initial_state()

    def _apply_policy_before_step(sim, step_index):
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
    print(
        f"[PyBullet] H1 demo: {EPISODE_SEC}s per episode, then reset (Ctrl+C to exit)"
    )

    try:
        while True:
            for _ in range(STEPS_PER_EPISODE):
                sim.step()
                time.sleep(SIM_DT)
            sim.reset_scene()
            print("[H1] Scene reset, restarting episode.")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        sim.close_scene()
        print("Done.")


if __name__ == "__main__":
    main()
