"""RealSense hand teleop on the PCB cylinder-to-hole scene.

Reuses the UDP / IK / gripper pipeline from ``realsense_franka_genesis.py``.

- Genesis: panda MJCF (same as the PCB autonomous demo).
- Newton: FR3 URDF — Newton cannot mix MJCF with plane/mesh/cylinder in one scene.
- MuJoCo: one MJCF (posed Panda + table/board meshes + freejoint cylinders).

Flip ``SIM_BACKEND`` between ``\"genesis\"``, ``\"newton\"``, and ``\"mujoco\"``.

Usage (camera side must already be running):
    uv run python examples/teleop/realsense/realsense_franka_pcb_cylinder.py
    # Newton needs: uv sync --extra newton
    # MuJoCo on macOS auto-reexecs under mjpython for the viewer window.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from realsense_franka_genesis import (
    EE_CANDIDATES,
    FRANKA_ARM_JOINTS,
    FRANKA_FINGER_JOINTS,
    FRANKA_URDF,
    run,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Flip this: "genesis" | "newton" | "mujoco"
SIM_BACKEND = "genesis"

# Genesis resolves this keyword under its own assets.
_PANDA_MJCF_REL = "xml/franka_emika_panda/panda.xml"

PCB_ASSETS = PROJECT_ROOT / "assets" / "pcb" / "Board" / "assets"

# Panda arm/finger joint names (from panda.xml) — Genesis / MuJoCo path.
PANDA_ARM_JOINTS = (
    "joint1", "joint2", "joint3", "joint4",
    "joint5", "joint6", "joint7",
)
PANDA_FINGER_JOINTS = ("finger_joint1", "finger_joint2")
PANDA_EE_CANDIDATES = ("hand", "link7")

# Panda scene pose: arm faces +Y. Sit farther back (-Y) so the full
# horizontal reach can cover the board / far pegs.
PANDA_BASE_POS = np.array([0.0, -0.40, 0.80])
PANDA_BASE_ROT = [0.7071068, 0.0, 0.0, 0.7071068]   # wxyz quat for 90 deg yaw

# Teleop anchors: skeleton origin at shoulder height above the base, palm-lock
# origin one metre in front of the base along +Y (arm approach direction).
SKELETON_ORIGIN = PANDA_BASE_POS + np.array([0.0, 0.0, 0.40])
PALM_LOCK_ORIGIN = PANDA_BASE_POS + np.array([0.0, 0.55, 0.42])

CAMERA_POS = (0.0, -2.0, 1.8)
CAMERA_LOOKAT = (0.0, 0.25, 0.9)

# Pegs sit beside the board's +X edge (board local X max ≈ 0.28 → world x≈0.28).
# Aluminum peg (~ρ=2700 kg/m³). Volume ≈ π r² h ≈ 1.1e-4 m³ → mass ≈ 0.30 kg.
CYLINDER_RHO = 2700.0
# Dry metal-on-board contact; Genesis friction is clamped roughly to [0.01, 5].
CYLINDER_FRICTION = 0.55
CYLINDER_RADIUS = 0.0265
CYLINDER_HEIGHT = 0.05
CYLINDER_Z = 0.9
# Diameter ≈ 0.053; keep ≥ 0.065 m center spacing so they never overlap.
CYLINDER_XY = (
    (0.40, -0.04),
    (0.40, 0.04),
    (0.40, 0.12),
    (0.40, 0.20),
    (0.40, 0.28),
    (0.48, 0.04),
    (0.48, 0.12),
    (0.48, 0.20),
)


def resolve_panda_mjcf() -> str:
    """Genesis-relative panda MJCF keyword (resolved by Genesis asset loader)."""
    return _PANDA_MJCF_REL


def _robot_entity_config(backend: str) -> dict[str, Any]:
    """Newton cannot mix MJCF + props; use FR3 URDF. Genesis keeps panda MJCF."""
    pose = {
        "position": PANDA_BASE_POS.tolist(),
        "rotation": PANDA_BASE_ROT,
        "use_fixed_base": True,
        "gravity_compensation": 1.0,
    }
    if backend == "newton":
        if not FRANKA_URDF.is_file():
            raise FileNotFoundError(f"FR3 URDF missing for Newton: {FRANKA_URDF}")
        return {
            "type": "urdf",
            "file": str(FRANKA_URDF),
            # Mesh–cylinder contact is much stabler with convex hulls than raw meshes.
            "approximate_meshes": "convex_hull",
            "enable_self_collisions": False,
            # The base is bolted at z=0.8, inside the table's convex hull; leaving it
            # collidable makes MuJoCo push everything on the table down ~7 cm.
            "no_collide_links": ["fr3_link0", "fr3_link1"],
            # Soften arm/base collision; fingers need high mu for lift without slip.
            "grasp_contact_links": ("fr3_leftfinger", "fr3_rightfinger", "fr3_hand"),
            "contact_ke": 5.0e4,
            "contact_kd": 5.0e2,
            "contact_kf": 5.0e3,
            "friction": 1.5,
            # ke=100 was ik_cube_stacking "soft place" — too weak to hold ~0.3 kg on lift.
            # IsaacLab / franka_cable teleop use finger ke≈1000 for a firm pinch.
            "joint_target_ke": [4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0, 1000.0, 1000.0],
            "joint_target_kd": [450.0, 450.0, 350.0, 350.0, 200.0, 200.0, 200.0, 100.0, 100.0],
            "joint_armature": [0.3] * 4 + [0.11] * 3 + [0.15, 0.15],
            "joint_effort_limit": [87.0] * 4 + [12.0] * 3 + [100.0, 100.0],
            **pose,
        }
    return {
        "type": "mjcf",
        "file": resolve_panda_mjcf(),
        **pose,
    }


def _add_pcb_cylinder_scene_mujoco(
    sim: Unisis,
) -> tuple[Any, list[Any], list[tuple[Any, dict[str, float]]]]:
    """Load one combined MJCF (Panda + table + board + cylinders)."""
    from mujoco_pcb_cylinder_scene import CYLINDER_XY as _XY
    from mujoco_pcb_cylinder_scene import build_mujoco_pcb_cylinder_scene

    scene_xml = build_mujoco_pcb_cylinder_scene()
    franka = sim.add_entity(
        {
            "id": "panda_pcb_scene",
            "type": "mjcf",
            "file": str(scene_xml),
            "position": [0.0, 0.0, 0.0],
            "rotation": [1, 0, 0, 0],
        }
    )
    cylinders: list[Any] = []
    for index, _xy in enumerate(_XY):
        cylinders.append(
            sim.add_entity(
                {
                    "id": f"Cylinder_{index}",
                    "type": "body_ref",
                    "mujoco_body": f"Cylinder_{index}",
                    "position": [0.0, 0.0, 0.0],
                    "rotation": [1, 0, 0, 0],
                }
            )
        )
    return franka, cylinders, []


def add_pcb_cylinder_scene(sim: Unisis) -> tuple[Any, list[Any], list[tuple[Any, dict[str, float]]]]:
    """Add the PCB table, board, and edge pegs; return (franka, graspable, joint_inits)."""
    backend = str(getattr(sim, "_backend_name", SIM_BACKEND) or SIM_BACKEND).strip().lower()
    if backend == "mujoco":
        return _add_pcb_cylinder_scene_mujoco(sim)

    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    table_cfg: dict[str, Any] = {
        "type": "mesh",
        "file": str(PCB_ASSETS / "table.glb"),
        "fixed": True,
        "scale": 1.5,
        "position": [0.0, 0.0, 0.5],
        "rotation": [1, 0, 0, 0],
    }
    board_cfg: dict[str, Any] = {
        "type": "mesh",
        "file": str(PCB_ASSETS / "board.glb"),
        "fixed": True,
        "decimate": False,
        "convexify": False,
        "group_by_material": True,
        "position": [0.0, 0.05, 0.87],
        "rotation": [1, 0, 0, 0],
    }
    if backend == "newton":
        # Keep support surfaces at stock Newton contact — stiff table materials
        # eject cylinders that spawn slightly intersecting the convex hull.
        soft = {"contact_ke": 2500.0, "contact_kd": 100.0, "friction": 0.55}
        table_cfg.update(soft)
        board_cfg.update(soft)
    sim.add_entity(table_cfg)
    sim.add_entity(board_cfg)
    # Validate non-overlap once at scene build (radius*2 + margin).
    min_center_dist = 2.0 * CYLINDER_RADIUS + 0.008
    for i, (x0, y0) in enumerate(CYLINDER_XY):
        for x1, y1 in CYLINDER_XY[i + 1 :]:
            if (x0 - x1) ** 2 + (y0 - y1) ** 2 < min_center_dist ** 2:
                raise ValueError(
                    f"CYLINDER_XY overlap: ({x0}, {y0}) vs ({x1}, {y1}); "
                    f"need center distance >= {min_center_dist:.3f} m"
                )
    cylinders: list[Any] = []
    for index, (x, y) in enumerate(CYLINDER_XY):
        cyl_cfg: dict[str, Any] = {
            "id": f"Cylinder_{index}",
            "type": "cylinder",
            "height": CYLINDER_HEIGHT,
            "radius": CYLINDER_RADIUS,
            "rho": CYLINDER_RHO,
            "friction": CYLINDER_FRICTION,
            "surface_color": [0.72, 0.74, 0.76],
            "position": [float(x), float(y), CYLINDER_Z],
            "rotation": [1, 0, 0, 0],
        }
        if backend == "newton":
            # Spawn above the board and drop in; z=0.9 starts inside Newton's
            # table/board hull and gets launched. High mu + kf for a stable pinch lift.
            cyl_cfg["position"] = [float(x), float(y), 0.95]
            cyl_cfg.update(
                {
                    "friction": 1.5,
                    "contact_ke": 8000.0,
                    "contact_kd": 200.0,
                    "contact_kf": 5000.0,
                }
            )
        cylinders.append(sim.add_entity(cyl_cfg))
    franka = sim.add_entity(_robot_entity_config(backend))
    return franka, cylinders, []


# Back-compat alias for importers that still expect PANDA_MJCF.
PANDA_MJCF = _PANDA_MJCF_REL


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RealSense Franka teleop on the PCB cylinder-to-hole scene",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default="right")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--synthetic-grasp", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--debug-gesture", action="store_true")
    parser.add_argument("--gesture-grasp", action="store_true")
    args = parser.parse_args()
    backend = str(SIM_BACKEND).strip().lower() or "genesis"
    if backend == "mujoco" and "--no-viewer" not in sys.argv:
        from unisis.engine.mujoco_engine import ensure_mjpython_macos

        ensure_mjpython_macos()
    if backend == "newton":
        arm_joints = FRANKA_ARM_JOINTS
        finger_joints = FRANKA_FINGER_JOINTS
        ee_candidates = EE_CANDIDATES
        ee_fallback = "fr3_hand"
    else:
        arm_joints = PANDA_ARM_JOINTS
        finger_joints = PANDA_FINGER_JOINTS
        ee_candidates = PANDA_EE_CANDIDATES
        ee_fallback = "hand"
    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=args.synthetic or args.synthetic_grasp,
        synthetic_grasp=args.synthetic_grasp,
        max_steps=args.max_steps,
        debug_gesture=args.debug_gesture,
        gesture_grasp=args.gesture_grasp or args.synthetic_grasp,
        add_scene_fn=add_pcb_cylinder_scene,
        skeleton_origin=SKELETON_ORIGIN,
        palm_lock_origin=PALM_LOCK_ORIGIN,
        camera_pos=CAMERA_POS,
        camera_lookat=CAMERA_LOOKAT,
        franka_column_xy=PANDA_BASE_POS[:2].copy(),
        franka_base_z=float(PANDA_BASE_POS[2]),
        franka_base_yaw_rad=float(np.deg2rad(90.0)),
        arm_joints=arm_joints,
        finger_joints=finger_joints,
        ee_candidates=ee_candidates,
        ee_fallback=ee_fallback,
        backend=backend,
    )


if __name__ == "__main__":
    main()
