"""Ablate why Franka-style grasp lifts but kinematic dual pads do not.

Same light box + same pad size for A/B/C. Headless Genesis CPU.

Modes
-----
A ``pad_teleport`` — fixed pads ``set_position`` pinch then lift (teleop model).
B ``pad_pose_latch`` — after pinch, warp box to mid-pad **after** each ``step`` (software latch).
C ``pad_weld`` — Genesis ``add_weld_constraint`` after pinch, then lift pads.
D ``franka_force`` — Panda PD fingers + ``apply_grasp_force`` + raise arm.

Usage::

    uv run python examples/teleop/realsense/auto_grasp_ablation.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)
from unisis.synthesis.utils.adapter.franka_adapter import GenesisFrankaAdapter

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from realsense_franka_genesis import READY_ARM, franka_joint_indices  # noqa: E402
from realsense_shadow_hand_pcb_cylinder import (  # noqa: E402
    BOX_COLOR,
    BOX_RHO,
    BOX_SIZE_M,
    CONTACT_TIMECONST,
    GRASP_FRICTION,
    GRIPPER_PAD_SIZE,
    TELEOP_DT,
    _harden_entity_contacts,
    _set_entity_friction,
)

LIFT_M = 0.12
SUCCESS_DZ = 0.06
# Shared tabletop scene for pad ablations (not the PCB spawn height).
TABLE_TOP_Z = 0.20
TABLE_THICK = 0.04
BOX_CENTER = np.array(
    [0.35, 0.0, TABLE_TOP_Z + 0.5 * TABLE_THICK + 0.5 * BOX_SIZE_M + 0.002],
    dtype=float,
)
PAD_SPAWN_L = BOX_CENTER + np.array([-0.20, 0.0, 0.05], dtype=float)
PAD_SPAWN_R = BOX_CENTER + np.array([0.20, 0.0, 0.05], dtype=float)


def _cam(lookat=(0.35, 0.0, 0.25)) -> CameraConfig:
    return CameraConfig(
        camera_pos=(1.1, 0.9, 0.8),
        camera_lookat=lookat,
        camera_fov=45,
        max_FPS=30,
    )


def _rigid() -> RigidOptionsConfig:
    return RigidOptionsConfig(
        iterations=100,
        ls_iterations=100,
        noslip_iterations=5,
        constraint_timeconst=CONTACT_TIMECONST,
        enable_collision=True,
        enable_joint_limit=True,
    )


def _entity_z(entity: Any) -> float:
    entity.update_from_backend()
    return float(np.asarray(entity.get_pos(), dtype=float).reshape(-1)[2])


def _add_pad(sim: Unisis, side: str, spawn: np.ndarray) -> Any:
    return sim.add_entity(
        {
            "id": f"AblationPad_{side}",
            "type": "box",
            "size": list(GRIPPER_PAD_SIZE),
            "position": spawn.tolist(),
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "fixed": True,
            "batch_fixed_verts": True,
            "collision": True,
            "visualization": True,
            "friction": GRASP_FRICTION,
            "coup_friction": GRASP_FRICTION,
            "rho": 2000.0,
            "surface_color": [0.15, 0.55, 0.85],
        }
    )


def _build_pad_scene() -> tuple[Unisis, Any, Any, Any]:
    sim = Unisis(backend="genesis", service=None, device=Device.CPU)
    sim.initialize()
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    sim.add_entity(
        {
            "type": "box",
            "size": [0.8, 0.8, TABLE_THICK],
            "position": [0.35, 0.0, TABLE_TOP_Z],
            "rotation": [1, 0, 0, 0],
            "fixed": True,
            "friction": 0.9,
            "surface_color": [0.35, 0.35, 0.38],
        }
    )
    box = sim.add_entity(
        {
            "id": "AblationBox",
            "type": "box",
            "size": [BOX_SIZE_M, BOX_SIZE_M, BOX_SIZE_M],
            "position": BOX_CENTER.tolist(),
            "rotation": [1, 0, 0, 0],
            "surface_color": BOX_COLOR,
            "rho": BOX_RHO,
            "friction": GRASP_FRICTION,
            "coup_friction": GRASP_FRICTION,
            "collision": True,
        }
    )
    left = _add_pad(sim, "left", PAD_SPAWN_L)
    right = _add_pad(sim, "right", PAD_SPAWN_R)
    sim.create_scene(
        auto_build=False,
        camera=_cam(),
        sim_options=SimOptionsConfig(dt=TELEOP_DT, gravity=(0, 0, -9.81)),
        rigid_options=_rigid(),
        show_viewer=False,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)
    for e in (box, left, right):
        _set_entity_friction(e, GRASP_FRICTION)
        _harden_entity_contacts(e)
    return sim, box, left, right


def _pad_targets(box_z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cx, cy = float(BOX_CENTER[0]), float(BOX_CENTER[1])
    half = 0.5 * float(BOX_SIZE_M)
    pad_hx = 0.5 * float(GRIPPER_PAD_SIZE[0])
    squeeze = 0.012
    open_gap = 0.05
    open_l = np.array([cx - half - pad_hx - open_gap, cy, box_z], dtype=float)
    open_r = np.array([cx + half + pad_hx + open_gap, cy, box_z], dtype=float)
    pinch_l = np.array([cx - half - pad_hx + squeeze, cy, box_z], dtype=float)
    pinch_r = np.array([cx + half + pad_hx - squeeze, cy, box_z], dtype=float)
    return open_l, open_r, pinch_l, pinch_r


def _drive(left: Any, right: Any, pl: np.ndarray, pr: np.ndarray) -> None:
    q = [1.0, 0.0, 0.0, 0.0]
    left.set_position(pl.tolist())
    left.set_rotation(q)
    right.set_position(pr.tolist())
    right.set_rotation(q)


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (1.0 - t) * a + t * b


def _approach_and_pinch(
    sim: Unisis, left: Any, right: Any, box: Any
) -> tuple[float, np.ndarray, np.ndarray]:
    for _ in range(60):
        sim.step()
    z0 = _entity_z(box)
    open_l, open_r, pinch_l, pinch_r = _pad_targets(z0)
    for i in range(1, 50):
        t = i / 50.0
        _drive(left, right, _lerp(PAD_SPAWN_L, open_l, t), _lerp(PAD_SPAWN_R, open_r, t))
        sim.step()
    for i in range(1, 40):
        t = i / 40.0
        _drive(left, right, _lerp(open_l, pinch_l, t), _lerp(open_r, pinch_r, t))
        sim.step()
    for _ in range(30):
        _drive(left, right, pinch_l, pinch_r)
        sim.step()
    return _entity_z(box), pinch_l, pinch_r


def experiment_pad_teleport() -> dict[str, Any]:
    sim, box, left, right = _build_pad_scene()
    z0, pinch_l, pinch_r = _approach_and_pinch(sim, left, right, box)
    lift_l = pinch_l + np.array([0.0, 0.0, LIFT_M])
    lift_r = pinch_r + np.array([0.0, 0.0, LIFT_M])
    for i in range(1, 80):
        t = i / 80.0
        _drive(left, right, _lerp(pinch_l, lift_l, t), _lerp(pinch_r, lift_r, t))
        sim.step()
    for _ in range(60):
        _drive(left, right, lift_l, lift_r)
        sim.step()
    z1 = _entity_z(box)
    sim.close_scene()
    return {"mode": "A_pad_teleport", "z0": z0, "z1": z1, "dz": z1 - z0, "ok": (z1 - z0) >= SUCCESS_DZ}


def experiment_pad_pose_latch() -> dict[str, Any]:
    sim, box, left, right = _build_pad_scene()
    z0, pinch_l, pinch_r = _approach_and_pinch(sim, left, right, box)
    mid0 = 0.5 * (pinch_l + pinch_r)
    box.update_from_backend()
    offset = np.asarray(box.get_pos(), dtype=float).reshape(3) - mid0
    lift_l = pinch_l + np.array([0.0, 0.0, LIFT_M])
    lift_r = pinch_r + np.array([0.0, 0.0, LIFT_M])
    for i in range(1, 80):
        t = i / 80.0
        pl, pr = _lerp(pinch_l, lift_l, t), _lerp(pinch_r, lift_r, t)
        _drive(left, right, pl, pr)
        sim.step()
        # Latch AFTER physics so the next frame starts welded in pose-space.
        mid = 0.5 * (pl + pr)
        box.set_position((mid + offset).tolist())
        box.set_rotation([1.0, 0.0, 0.0, 0.0])
    for _ in range(60):
        _drive(left, right, lift_l, lift_r)
        sim.step()
        mid = 0.5 * (lift_l + lift_r)
        box.set_position((mid + offset).tolist())
        box.set_rotation([1.0, 0.0, 0.0, 0.0])
    z1 = _entity_z(box)
    sim.close_scene()
    return {"mode": "B_pad_pose_latch", "z0": z0, "z1": z1, "dz": z1 - z0, "ok": (z1 - z0) >= SUCCESS_DZ}


def experiment_pad_weld() -> dict[str, Any]:
    sim, box, left, right = _build_pad_scene()
    z0, pinch_l, pinch_r = _approach_and_pinch(sim, left, right, box)
    welded = False
    weld_err = ""
    try:
        be_box = box._backend_entity
        be_left = left._backend_entity
        be_left._solver.add_weld_constraint(
            int(be_box.base_link_idx), int(be_left.base_link_idx)
        )
        welded = True
    except Exception as exc:
        weld_err = f"{type(exc).__name__}: {exc}"
    lift_l = pinch_l + np.array([0.0, 0.0, LIFT_M])
    lift_r = pinch_r + np.array([0.0, 0.0, LIFT_M])
    for i in range(1, 80):
        t = i / 80.0
        _drive(left, right, _lerp(pinch_l, lift_l, t), _lerp(pinch_r, lift_r, t))
        sim.step()
    for _ in range(60):
        _drive(left, right, lift_l, lift_r)
        sim.step()
    z1 = _entity_z(box)
    sim.close_scene()
    return {
        "mode": "C_pad_weld",
        "z0": z0,
        "z1": z1,
        "dz": z1 - z0,
        "ok": (z1 - z0) >= SUCCESS_DZ,
        "welded": welded,
        "weld_err": weld_err,
    }


def experiment_franka_force() -> dict[str, Any]:
    """Panda: PD close + sustained finger force + raise shoulder (same box mass/size)."""
    sim = Unisis(backend="genesis", service=None, device=Device.CPU)
    sim.initialize()
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    sim.add_entity(
        {
            "type": "box",
            "size": [0.6, 0.6, 0.05],
            "position": [0.5, 0.0, 0.15],
            "rotation": [1, 0, 0, 0],
            "fixed": True,
            "friction": 1.0,
        }
    )
    box_z = 0.15 + 0.025 + 0.5 * BOX_SIZE_M + 0.002
    box = sim.add_entity(
        {
            "id": "AblationBox",
            "type": "box",
            "size": [BOX_SIZE_M, BOX_SIZE_M, BOX_SIZE_M],
            "position": [0.55, 0.0, box_z],
            "rotation": [1, 0, 0, 0],
            "rho": BOX_RHO,
            "friction": GRASP_FRICTION,
            "coup_friction": GRASP_FRICTION,
            "surface_color": BOX_COLOR,
            "collision": True,
        }
    )
    franka = sim.add_entity(
        {
            "type": "mjcf",
            "file": "xml/franka_emika_panda/panda.xml",
            "position": [0.0, 0.0, 0.0],
            "rotation": [1, 0, 0, 0],
        }
    )
    sim.create_scene(
        auto_build=False,
        camera=_cam(lookat=(0.5, 0.0, 0.3)),
        sim_options=SimOptionsConfig(dt=0.004, gravity=(0, 0, -9.81)),
        rigid_options=_rigid(),
        show_viewer=False,
        enable_unity_sync=False,
    )
    sim.build_scene(sync_entity_pose=True)
    _set_entity_friction(box, GRASP_FRICTION)
    _harden_entity_contacts(box)

    arm = (
        "joint1", "joint2", "joint3", "joint4",
        "joint5", "joint6", "joint7",
    )
    fingers = ("finger_joint1", "finger_joint2")
    motor = franka_joint_indices(franka, arm + fingers)
    q = READY_ARM.tolist() + [0.04, 0.04]
    franka.set_dofs_position(q, motor)
    franka.control_joint_positions(q, joint_indices=motor)

    adapter = GenesisFrankaAdapter(
        franka,
        ee_link_name="hand",
        fingers_dof=motor[-2:],
        gripper_open_width=0.04,
        joint_names=arm + fingers,
        joint_kp=(4500, 4500, 3500, 3500, 2000, 2000, 2000, 1200, 1200),
        joint_kv=(450, 450, 350, 350, 200, 200, 200, 100, 100),
        force_lower=(-87, -87, -87, -87, -12, -12, -12, -100, -100),
        force_upper=(87, 87, 87, 87, 12, 12, 12, 100, 100),
        grasp_force=(-8.0, -8.0),
        default_qpos=q,
    )
    adapter.configure_robot()

    # IK to hover / grasp using Genesis inverse_kinematics on hand link.
    ee = franka._backend_entity.get_link("hand")
    hover = np.array([0.55, 0.0, box_z + 0.12], dtype=float)
    grasp = np.array([0.55, 0.0, box_z + 0.02], dtype=float)
    # Downward-ish orientation (panda hand).
    quat = [0.0, 0.7071, 0.0, 0.7071]

    def _ik_to(pos: np.ndarray, steps: int = 100) -> None:
        be = franka._backend_entity
        qpos = be.inverse_kinematics(link=ee, pos=pos, quat=quat)
        arm7 = np.asarray(qpos, dtype=float).reshape(-1)[:7].tolist()
        for _ in range(steps):
            franka.control_joint_positions(arm7 + [0.04, 0.04], joint_indices=motor)
            sim.step()

    _ik_to(hover, 120)
    _ik_to(grasp, 120)
    # Close + force.
    be = franka._backend_entity
    qpos = be.inverse_kinematics(link=ee, pos=grasp, quat=quat)
    arm7 = np.asarray(qpos, dtype=float).reshape(-1)[:7].tolist()
    for _ in range(100):
        franka.control_joint_positions(arm7 + [0.0, 0.0], joint_indices=motor)
        adapter.apply_grasp_force()
        sim.step()
    z0 = _entity_z(box)
    lift = grasp + np.array([0.0, 0.0, LIFT_M])
    qpos = be.inverse_kinematics(link=ee, pos=lift, quat=quat)
    arm7 = np.asarray(qpos, dtype=float).reshape(-1)[:7].tolist()
    for _ in range(150):
        franka.control_joint_positions(arm7 + [0.0, 0.0], joint_indices=motor)
        adapter.apply_grasp_force()
        sim.step()
    for _ in range(80):
        franka.control_joint_positions(arm7 + [0.0, 0.0], joint_indices=motor)
        adapter.apply_grasp_force()
        sim.step()
    z1 = _entity_z(box)
    sim.close_scene()
    return {"mode": "D_franka_force", "z0": z0, "z1": z1, "dz": z1 - z0, "ok": (z1 - z0) >= SUCCESS_DZ}


def main() -> None:
    print(
        f"ABLATION box_size={BOX_SIZE_M:.3f} rho={BOX_RHO} "
        f"pad={list(GRIPPER_PAD_SIZE)} lift={LIFT_M} success_dz>={SUCCESS_DZ}",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    for fn in (
        experiment_pad_teleport,
        experiment_pad_pose_latch,
        experiment_pad_weld,
        experiment_franka_force,
    ):
        print(f"\n=== RUN {fn.__name__} ===", flush=True)
        try:
            row = fn()
        except Exception as exc:
            row = {
                "mode": fn.__name__,
                "z0": float("nan"),
                "z1": float("nan"),
                "dz": float("nan"),
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"FAIL {row['error']}", flush=True)
        results.append(row)
        extra = ""
        if "welded" in row:
            extra += f" welded={row.get('welded')} err={row.get('weld_err')!r}"
        if "error" in row:
            extra += f" error={row['error']!r}"
        print(
            f"RESULT {row.get('mode')} ok={row['ok']} "
            f"z0={row['z0']:.4f} z1={row['z1']:.4f} dz={row['dz']:.4f}{extra}",
            flush=True,
        )

    print("\n=== SUMMARY ===", flush=True)
    for row in results:
        print(
            f"{row.get('mode')}: ok={row.get('ok')} dz={row.get('dz')} "
            f"{row.get('error', '')}",
            flush=True,
        )
    a = next((r for r in results if str(r.get("mode", "")).startswith("A_")), None)
    b = next((r for r in results if str(r.get("mode", "")).startswith("B_")), None)
    c = next((r for r in results if str(r.get("mode", "")).startswith("C_")), None)
    d = next((r for r in results if str(r.get("mode", "")).startswith("D_")), None)
    print("\n=== VERDICT ===", flush=True)
    if a and b and (not a.get("ok")) and b.get("ok"):
        print(
            "NOT size: same pads/box. Teleport friction fails; pose-latch succeeds "
            "→ need sustained clamp/latch (Franka force/weld), not bigger fingers.",
            flush=True,
        )
    elif a and d and (not a.get("ok")) and d.get("ok"):
        print(
            "Franka PD+finger-force lifts the same box; kinematic pad teleport does not "
            "→ mechanism gap, not box size.",
            flush=True,
        )
    elif a and c and (not a.get("ok")) and c.get("ok"):
        print(
            "Weld latch succeeds where teleport fails → Franka-like constraint/force needed.",
            flush=True,
        )
    else:
        print(
            "Compare A(teleport) vs B(latch) vs C(weld) vs D(Franka). "
            f"A_ok={getattr(a,'get',lambda k,d=None:None)('ok') if False else (a or {}).get('ok')} "
            f"B_ok={(b or {}).get('ok')} C_ok={(c or {}).get('ok')} D_ok={(d or {}).get('ok')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
