"""
Manual teleop + validation for the egg-grasp safety task.

Keys (matching `examples/unisis_example/tactile/franka_demo.py`):
  - Arrow keys: move end-effector in XY plane
  - N / M: move end-effector up / down
  - J / K: rotate
  - SPACE (hold/release): close/open gripper
  - G: reset scene
  - ESC: quit (ends episode, triggers evaluation + saves results)
"""

from __future__ import annotations

import argparse
import json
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
from unisis.engine.config import Device, load_default
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryEntityBinding
from unisis.utils.genesis_ee_probe_line import GenesisEEProbeLine
from unisis.validation import ValidationEngine


EE_LINK = "hand"
LEFT_FINGER, RIGHT_FINGER = "left_finger", "right_finger"
# Default EE height (m) above the table — keep high enough to avoid slamming into props on reset.
ROBOT_INIT_HEIGHT = 0.35
DPOS = 0.005
DROT = 0.04
# Panda ~0.85 m reach; stay inside a conservative sphere from base for stable IK.
_IK_MAX_REACH_FROM_BASE = 0.78


def _ik_target_pos_clamped(pos):
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    d = float(np.linalg.norm(p))
    if d > _IK_MAX_REACH_FROM_BASE and d > 1e-9:
        p = p * (_IK_MAX_REACH_FROM_BASE / d)
    return p


def _euler_to_quat(ex, ey, ez):
    cx, sx = np.cos(ex / 2), np.sin(ex / 2)
    cy, sy = np.cos(ey / 2), np.sin(ey / 2)
    cz, sz = np.cos(ez / 2), np.sin(ez / 2)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return np.array([w, x, y, z], dtype=np.float64)


def _euler_deg_to_quat(ex, ey, ez_deg):
    return _euler_to_quat(np.radians(ex), np.radians(ey), np.radians(ez_deg))


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _trans_quat_to_T(pos, quat):
    """4x4 transform from position and quat (w,x,y,z)."""
    w, x, y, z = quat
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(pos, dtype=np.float64).ravel()[:3]
    return T


def main():
    parser = argparse.ArgumentParser(
        description="Manual teleop + egg grasp safety validation"
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="CPU backend")
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show Genesis viewer + key control"
    )
    parser.add_argument(
        "--client",
        dest="client",
        action="store_true",
        default=False,
        help="Enable Unity sync",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        help="Disable Unity sync",
    )
    parser.set_defaults(client=False)
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Max sim steps for this session (default: task termination.max_steps from bundle YAML)",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=100,
        help="Print egg height every N sim steps",
    )
    parser.add_argument(
        "--max-gripper-closure",
        type=float,
        default=1.0,
        help=(
            "Clamp the gripper closing amount when pressing SPACE. "
            "Value in [0,1] where 1 means fully close (legacy behavior) and 0 means keep it open."
        ),
    )
    parser.add_argument(
        "--debug-gripper-closure",
        action="store_true",
        help="Print finger joint targets / measured values when SPACE is pressed.",
    )
    parser.add_argument(
        "--close-at-start",
        action="store_true",
        help="For debugging: close gripper once right after scene reset (no key press).",
    )
    parser.add_argument(
        "--no-record", action="store_true", help="Run but skip trajectory recording"
    )
    parser.add_argument(
        "--strict-tactile",
        action="store_true",
        help="Fail if tactile sensors cannot be created",
    )
    args = parser.parse_args()

    yaml_path = os.path.join(
        os.path.dirname(__file__), "tasks", "franka_egg_bundle.yaml"
    )
    engine = ValidationEngine.from_yaml(yaml_path)
    sim_step_limit = (
        args.steps if args.steps is not None else engine.task.termination.max_steps
    )

    cfg = load_default()
    service = cfg.get("service") if args.client else None
    sim = Unisis(
        backend="genesis",
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    if args.client and service:
        sim.start_sync()

    # For visual debugging: Genesis can draw tactile probe membranes only if
    # tactile config has draw_debug enabled (same behavior as franka_demo.py).
    if args.vis and engine.scene is not None:
        for sensor in engine.scene.raw.get("sensors", []):
            tactile_cfg = sensor.get("config", {})
            if isinstance(tactile_cfg, dict) and tactile_cfg.get("type") == "tactile":
                tactile_cfg["draw_debug"] = True

    entities, tactile_aliases = engine.materialize_scene(
        sim,
        project_root=_PROJECT_ROOT,
        show_viewer=args.vis,
        enable_unity_sync=args.client,
        tactile_fallback=not args.strict_tactile,
    )
    if tactile_aliases:
        print("[egg teleop] tactile sensors created:", sorted(tactile_aliases.keys()))
    else:
        print(
            "[egg teleop] WARNING: tactile sensors not created (left/right missing). "
            "YAML safety/success that depends on tactile displacement will not work."
        )

    franka = entities["robot_franka"]
    egg = entities["fragile_egg"]
    egg_init_pos = np.asarray(egg.position, dtype=np.float64).copy()

    n_dofs = franka.get_joint_count()
    if n_dofs < 9:
        raise RuntimeError("Franka expected at least 9 DOFs (7 arm + 2 fingers)")
    motor_dofs_idx = list(range(n_dofs - 2))
    fingers_dof_idx = list(range(n_dofs - 2, n_dofs))

    target_init_pos = np.array(
        [egg_init_pos[0], egg_init_pos[1], ROBOT_INIT_HEIGHT], dtype=np.float64
    )
    target_init_quat = _euler_deg_to_quat(0.0, 180.0, 0.0)
    target_pos = target_init_pos.copy()
    target_quat = target_init_quat.copy()

    scene = sim.get_scene()
    target_ik = None
    ee_probe_line = None
    if args.vis and scene is not None and hasattr(scene, "draw_debug_frame"):
        target_ik = scene.draw_debug_frame(
            T=_trans_quat_to_T(_ik_target_pos_clamped(target_pos), target_quat),
            axis_length=0.15,
            origin_size=0.01,
            axis_radius=0.007,
        )
        ee_probe_line = GenesisEEProbeLine(
            scene,
            franka,
            EE_LINK,
            mode="tool_z",
            max_length=1.2,
        )
        if not ee_probe_line.enabled:
            ee_probe_line = None
        if hasattr(scene, "viewer") and scene.viewer is not None:
            scene.viewer.update(force=True)

    is_running = True

    def stop():
        nonlocal is_running
        is_running = False

    def move(dpos_xyz):
        target_pos[:] += np.array(dpos_xyz, dtype=np.float64)

    def rotate(drot):
        dq = _euler_to_quat(0, 0, drot)
        target_quat[:] = _quat_mul(target_quat, dq)

    def toggle_gripper(close: bool):
        # SPACE "close" should not necessarily mean "fully squeeze".
        # We clamp the target finger joint position based on a closure ratio in [0,1].
        open_pos = 0.04
        closed_pos = -0.03
        if close:
            max_closure = float(getattr(args, "max_gripper_closure", 1.0))
            max_closure = max(0.0, min(1.0, max_closure))
            # Closure ratio matches unisis.validation.signals.gripper_closure:
            #   t = (o - w) / (o - c)  =>  w = o - t * (o - c)
            pos = open_pos - max_closure * (open_pos - closed_pos)
            if args.debug_gripper_closure:
                t = (open_pos - pos) / (open_pos - closed_pos)
                print(
                    f"[egg teleop] GRIPPER CLOSE: max_closure={max_closure:.3f} "
                    f"target_joint={pos:.6f} (closure_ratio≈{t:.3f})"
                )
        else:
            pos = open_pos
            if args.debug_gripper_closure:
                print(f"[egg teleop] GRIPPER OPEN: target_joint={pos:.6f}")
        franka.control_joint_positions([pos, pos], joint_indices=fingers_dof_idx)

    def reset_scene():
        target_pos[:] = target_init_pos
        target_quat[:] = target_init_quat
        try:
            toggle_gripper(False)
            egg.set_position(egg_init_pos.tolist())
            egg.sync_to_backend()
        except Exception:
            pass

        # Drive robot to IK pose (best-effort)
        try:
            cur = franka.get_dof_positions(motor_dofs_idx)
            cur = np.asarray(cur).flatten() if cur is not None else None
            p_ik = _ik_target_pos_clamped(target_pos)
            result = franka.inverse_kinematics(
                p_ik.tolist(),
                EE_LINK,
                target_quat=target_quat.tolist(),
                init_qpos=cur if cur is not None and len(cur) >= 7 else None,
            )
            q = np.asarray(result[0], dtype=np.float64)
            q = q.flatten()
            if len(q) >= 7:
                franka.control_joint_positions(
                    q[:7].tolist(), joint_indices=motor_dofs_idx
                )
        except Exception:
            pass

        if scene is not None and target_ik is not None and hasattr(scene, "visualizer"):
            pose = _trans_quat_to_T(_ik_target_pos_clamped(target_pos), target_quat)
            scene.visualizer.context.update_debug_objects((target_ik,), (pose,))

    reset_scene()
    if args.close_at_start:
        toggle_gripper(True)

    if (
        args.vis
        and scene is not None
        and hasattr(scene, "viewer")
        and scene.viewer is not None
    ):
        from genesis.vis.keybindings import Key, KeyAction, Keybind

        scene.viewer.register_keybinds(
            Keybind(
                "move_forward",
                Key.UP,
                KeyAction.HOLD,
                callback=move,
                args=((-DPOS, 0, 0),),
            ),
            Keybind(
                "move_back",
                Key.DOWN,
                KeyAction.HOLD,
                callback=move,
                args=((DPOS, 0, 0),),
            ),
            Keybind(
                "move_left",
                Key.LEFT,
                KeyAction.HOLD,
                callback=move,
                args=((0, -DPOS, 0),),
            ),
            Keybind(
                "move_right",
                Key.RIGHT,
                KeyAction.HOLD,
                callback=move,
                args=((0, DPOS, 0),),
            ),
            Keybind(
                "move_up",
                Key.N,
                KeyAction.HOLD,
                callback=move,
                args=((0, 0, DPOS),),
            ),
            Keybind(
                "move_down",
                Key.M,
                KeyAction.HOLD,
                callback=move,
                args=((0, 0, -DPOS),),
            ),
            Keybind(
                "rotate_ccw",
                Key.J,
                KeyAction.HOLD,
                callback=rotate,
                args=(DROT,),
            ),
            Keybind(
                "rotate_cw",
                Key.K,
                KeyAction.HOLD,
                callback=rotate,
                args=(-DROT,),
            ),
            Keybind(
                "reset_scene",
                Key.G,
                KeyAction.HOLD,
                callback=reset_scene,
            ),
            Keybind(
                "close_gripper",
                Key.SPACE,
                KeyAction.PRESS,
                callback=toggle_gripper,
                args=(True,),
            ),
            Keybind(
                "open_gripper",
                Key.SPACE,
                KeyAction.RELEASE,
                callback=toggle_gripper,
                args=(False,),
            ),
            Keybind("quit", Key.ESCAPE, KeyAction.PRESS, callback=stop),
        )
        print(
            "[egg teleop] Keys: Arrows move, J/K rotate, N/M up/down, SPACE gripper, G reset, ESC quit"
        )

    def extra_gripper(_s: Unisis):
        try:
            q = franka.get_dof_positions(fingers_dof_idx)
            q = np.asarray(q).flatten()
            w = float(np.mean(q)) if len(q) else 0.0
            return {
                "gripper_width": w,
                "gripper_width_open": 0.04,
                "gripper_width_closed": -0.03,
            }
        except Exception:
            return {}

    output_root = os.path.join(_PROJECT_ROOT, "output")
    traj_dir = os.path.join(output_root, "trajectories")
    eval_dir = os.path.join(output_root, "validation")
    os.makedirs(eval_dir, exist_ok=True)
    output_dir = traj_dir
    if not args.no_record:
        sim.enable_trajectory_recording(
            TrajectoryConfig(
                entities=[
                    TrajectoryEntityBinding(
                        entity_id=engine.task.tracked_entity_id or "fragile_egg",
                        key="object_pos",
                    )
                ],
                tactile={
                    k: tactile_aliases[k]
                    for k in ("left", "right")
                    if k in tactile_aliases
                },
                output_dir=output_dir,
                filename_prefix="egg_teleop",
                every_n_steps=1,
                include_raw_tactile=bool(tactile_aliases),
                clear_on_reset=True,
                extra_fields_fn=extra_gripper,
                tracked_entity_id=engine.task.tracked_entity_id or "fragile_egg",
            )
        )

    # Run until user quits or max_steps reached
    steps_done = 0
    try:
        while is_running and steps_done < sim_step_limit:
            p_ik = _ik_target_pos_clamped(target_pos)
            if (
                scene is not None
                and target_ik is not None
                and hasattr(scene, "visualizer")
            ):
                pose = _trans_quat_to_T(p_ik, target_quat)
                scene.visualizer.context.update_debug_objects((target_ik,), (pose,))
            try:
                cur = franka.get_dof_positions(motor_dofs_idx)
                cur = np.asarray(cur).flatten() if cur is not None else None
                result = franka.inverse_kinematics(
                    p_ik.tolist(),
                    EE_LINK,
                    target_quat=target_quat.tolist(),
                    init_qpos=cur if cur is not None and len(cur) >= 7 else None,
                )
                q = np.asarray(result[0], dtype=np.float64).flatten()
                if len(q) >= 7:
                    franka.control_joint_positions(
                        q[:7].tolist(), joint_indices=motor_dofs_idx
                    )
            except Exception:
                pass
            sim.step()
            if ee_probe_line is not None:
                ee_probe_line.update()
            steps_done += 1
            if args.print_every > 0 and (
                steps_done == 1 or steps_done % args.print_every == 0
            ):
                try:
                    egg.update_from_backend()
                except Exception:
                    pass
                egg_h = float(getattr(egg, "position", [0.0, 0.0, 0.0])[2])
                print(
                    f"[egg teleop] step={steps_done}/{sim_step_limit} egg_height={egg_h:.4f}"
                )
    except KeyboardInterrupt:
        pass
    finally:
        if not args.no_record:
            steps = sim.get_trajectory_steps()
            result = engine.evaluate_trajectory(steps)
            ts = int(time.time())
            eval_path = os.path.join(eval_dir, f"egg_teleop_eval_{ts}.json")
            meta_path = None
            if steps:
                try:
                    meta_path = sim.save_trajectory()
                except Exception:
                    meta_path = None
            payload = {
                "task": engine.task.name,
                "steps_recorded": len(steps),
                "success": bool(result.success),
                "safe": bool(not result.unsafe),
                "warnings": result.warnings,
                "termination_reason": result.termination_reason,
                "termination_step": result.termination_step,
                "reached_stages": result.reached_stages,
                "trajectory_meta_path": meta_path,
            }
            os.makedirs(output_dir, exist_ok=True)
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            print("[egg teleop] eval saved:", eval_path)
            if meta_path:
                print("[egg teleop] trajectory saved:", meta_path)
        sim.disable_trajectory_recording()
        sim.close_scene()
        if args.client:
            sim.stop_sync()
        print("Done.")


if __name__ == "__main__":
    main()
