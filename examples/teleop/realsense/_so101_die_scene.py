"""Calibrated SO101 purple-die scene and observation cameras."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from examples.teleop.realsense.realsense_franka_pcb_cylinder import (
    PCB_ASSETS,  # noqa: E402
)
from examples.teleop.realsense.realsense_so101_pcb_cylinder import (  # noqa: E402
    SO101_BASE_POS,
    SO101_BASE_ROT,
    SO101_EE_CANDIDATES,
    SO101_EE_FALLBACK,
    so101_debug_colored_urdf,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DIE_ASSETS = PROJECT_ROOT / "assets" / "pcb" / "purple_die_30mm"
DIE_OBJ = DIE_ASSETS / "purple_die_30mm.obj"
TRAY_ASSETS = PROJECT_ROOT / "assets" / "pcb" / "rounded_tray_150mm"
TRAY_OBJ = TRAY_ASSETS / "rounded_tray_150mm.obj"
WOOD_TEXTURE = (
    PROJECT_ROOT / "assets" / "textures" / "wood" / "walnut_grain_tabletop.png"
)
WOOD_TABLETOP_OBJ = (
    PROJECT_ROOT / "assets" / "textures" / "wood" / "tabletop_slab_1200x900mm.obj"
)
# OBJ is already 30 mm (metres). Center sits half-height above the table top.
DIE_HALF_M = 0.015
DIE_SIZE_M = 0.03
# Base GLB table top ~0.87; wood slab sits on it and raises the work surface.
TABLE_BASE_Z = 0.87
TABLETOP_SIZE = (1.20, 0.90, 0.012)  # wide slab (m): X, Y, thickness
# Center wood board on table.glb XY; shift arm/tray/dice with the board.
TABLETOP_XY = (0.0, 0.0)
_WORK_CELL_SHIFT_XY = (-0.30, -0.05)  # from previous TABLETOP_XY=(0.30, 0.05)
TABLETOP_THICK_M = float(TABLETOP_SIZE[2])
DIE_TABLE_Z = TABLE_BASE_Z + TABLETOP_THICK_M
DIE_RHO = 2500.0
DIE_FRICTION = 1.6
# SPACE close target: zero jaw opening [m].
GRIP_CLOSE_WIDTH_M = 0.0
# Tray shifted left (−X); dice sit on its right (+X), not in front (+Y).
TRAY_XY = (
    0.20 + _WORK_CELL_SHIFT_XY[0],
    0.04 + _WORK_CELL_SHIFT_XY[1],
)
TRAY_Z = DIE_TABLE_Z
TRAY_HALF_M = 0.075
# Placement region follows the rounded 150 mm tray's square footprint.
TRAY_SUCCESS_HALF_M = TRAY_HALF_M + 0.01
TRAY_SUCCESS_Z_MIN_M = -0.02
TRAY_SUCCESS_Z_MAX_M = DIE_SIZE_M + 0.10
# Compat alias for older tests / logs.
TRAY_SUCCESS_RADIUS_M = TRAY_SUCCESS_HALF_M * float(np.sqrt(2.0))
# Tray jitter stays in the left-side workspace, clear of the die spawn region.
TRAY_SPAWN_RADIUS_M = 0.055
TRAY_SPAWN_X_MIN = 0.12 + _WORK_CELL_SHIFT_XY[0]
TRAY_SPAWN_X_MAX = 0.25 + _WORK_CELL_SHIFT_XY[0]
TRAY_SPAWN_Y_MIN = -0.06 + _WORK_CELL_SHIFT_XY[1]
TRAY_SPAWN_Y_MAX = 0.14 + _WORK_CELL_SHIFT_XY[1]
# Bounded spawn on tray +X / forward +Y. Grow +Y (away from base) by 1/3 of
# the previous depth; keep X width, clip only extreme reach.
_DIE_SPAWN_X0 = float(TRAY_XY[0]) + float(TRAY_HALF_M) + 0.03
_DIE_SPAWN_X_WIDTH = 0.11
DIE_SPAWN_X_MIN = _DIE_SPAWN_X0
DIE_SPAWN_X_MAX = min(
    _DIE_SPAWN_X0 + 2.0 * _DIE_SPAWN_X_WIDTH,
    0.48 + _WORK_CELL_SHIFT_XY[0],
)
_DIE_SPAWN_Y0 = float(TRAY_XY[1]) - 0.06 + 2.0 * float(DIE_SIZE_M)
_DIE_SPAWN_Y_DEPTH = 0.12  # previous y span before this +1/3 forward grow
DIE_SPAWN_Y_MIN = _DIE_SPAWN_Y0
DIE_SPAWN_Y_MAX = _DIE_SPAWN_Y0 + _DIE_SPAWN_Y_DEPTH * (1.0 + 1.0 / 3.0)
# Purple-die work cell base (shared SO101_BASE_POS stays for pcb_cylinder).
SO101_PURPLE_DIE_BASE_XY = (
    float(SO101_BASE_POS[0]) + _WORK_CELL_SHIFT_XY[0],
    float(SO101_BASE_POS[1]) + _WORK_CELL_SHIFT_XY[1],
)
_DIE_LAYOUT_SEED = 20260921
_DIE_RESPAWN_RNG = np.random.default_rng(_DIE_LAYOUT_SEED + 1)
# Viewer-only yellow outline of the die spawn AABB (no physics).
DIE_SPAWN_VIZ_RGBA = (1.0, 0.88, 0.05, 0.95)
DIE_SPAWN_VIZ_RADIUS_M = 0.0035
DIE_SPAWN_VIZ_Z_EPS_M = 0.004
DIE_SPAWN_VIZ_REFRESH_S = 1.5

# Observation cameras for Unity PiP / dataset (roles match lab camera1/2/3).
# World frame: SO101 base ~SO101_PURPLE_DIE_BASE_XY, arm faces +Y; tray ~TRAY_XY.
# Unity saves camera poses to so101_obs_cameras.yaml.
OBS_CAM_RES = (640, 480)
# Intel RealSense D435 RGB vertical FOV (~42° at 640×480 color / aligned-to-color).
OBS_CAM_FOV_DEG = 42.0
# camera1: front third-person — on the +Y side (arm faces camera), slightly high, look down.
OBS_CAMERA1_FRONT = {
    "pos": [
        0.38 + _WORK_CELL_SHIFT_XY[0],
        0.72 + _WORK_CELL_SHIFT_XY[1],
        1.20,
    ],
    "lookat": [
        0.34 + _WORK_CELL_SHIFT_XY[0],
        -0.05 + _WORK_CELL_SHIFT_XY[1],
        0.94,
    ],
    "up": [0.0, 0.0, 1.0],
    "res": list(OBS_CAM_RES),
    "fov": float(OBS_CAM_FOV_DEG),
    "near": 0.05,
    "far": 10.0,
    "output": ["rgb"],
    # Unity PiP list: only RGB rows for this demo (legacy default is rgb+depth+segment).
    "outputs": ["rgb"],
}
# camera2: USB autofocus module on gripper (lab: HBVCAM F2170HD / OV2720).
# Prefer gripper_link (has mesh in Unity). gripper_frame_link is an empty frame that USD
# mesh sync may omit / remap, which previously parked the cam on the wrong link (base/"foot").
# gripper_link +Z is flipped 180° vs jaw approach → look along -Z toward the grasp.
OBS_CAMERA2_WRIST = {
    "type": "camera",
    "link": "gripper_link",
    "pos": [0.055, 0.0, 0.02],
    "lookat": [0.0, 0.0, -0.18],
    "up": [0.0, -1.0, 0.0],
    "res": list(OBS_CAM_RES),
    # Datasheet FoV 86° (distortion-free), f=1.8 mm; Unisis ``fov`` is vertical degrees.
    "fov": 86.0,
    "near": 0.02,
    "far": 2.0,
    "output": ["rgb"],
    "outputs": ["rgb"],
}
# camera3: side third-person — from −X so arm sits on the right like the lab photo.
OBS_CAMERA3_SIDE = {
    "pos": [
        -0.35 + _WORK_CELL_SHIFT_XY[0],
        0.08 + _WORK_CELL_SHIFT_XY[1],
        1.15,
    ],
    "lookat": [
        0.32 + _WORK_CELL_SHIFT_XY[0],
        0.05 + _WORK_CELL_SHIFT_XY[1],
        0.94,
    ],
    "up": [0.0, 0.0, 1.0],
    "res": list(OBS_CAM_RES),
    "fov": float(OBS_CAM_FOV_DEG),
    "near": 0.05,
    "far": 10.0,
    "output": ["rgb"],
    "outputs": ["rgb"],
}

# Unity calib dump beside this script. If present, merges pos/lookat/fov/up/link/res.
_OBS_CAM_YAML = Path(__file__).resolve().with_name("so101_obs_cameras.yaml")


def _load_obs_camera_yaml() -> dict[str, dict[str, Any]]:
    path = _OBS_CAM_YAML
    if not path.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        print(f"[SO101 cams] PyYAML missing; ignore {path}", flush=True)
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        print(f"[SO101 cams] failed to read {path}: {exc}", flush=True)
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for role in ("camera1", "camera2", "camera3"):
        block = raw.get(role)
        if isinstance(block, dict):
            out[role] = block
    if out:
        print(f"[SO101 cams] loaded poses from {path} roles={list(out)}", flush=True)
    return out


def _merge_obs_camera_cfg(
    base: dict[str, Any], saved: dict[str, Any] | None
) -> dict[str, Any]:
    cfg = dict(base)
    if not saved:
        return cfg
    for key in (
        "pos",
        "lookat",
        "up",
        "unity_euler",
        "res",
        "fov",
        "near",
        "far",
        "link",
        "outputs",
        "output",
    ):
        if key not in saved:
            continue
        val = saved[key]
        if key in ("pos", "lookat", "up", "unity_euler") and isinstance(
            val, (list, tuple)
        ):
            cfg[key] = [float(x) for x in list(val)[:3]]
        elif key == "res" and isinstance(val, (list, tuple)) and len(val) >= 2:
            cfg[key] = [int(val[0]), int(val[1])]
        elif key == "fov":
            cfg[key] = float(val)
        elif key in ("near", "far"):
            cfg[key] = float(val)
        elif key == "link":
            cfg[key] = str(val)
        elif key in ("outputs", "output"):
            cfg[key] = val
    return cfg


def register_observation_cameras(sim: Unisis, robot: Any) -> dict[str, str]:
    """Register lab-style camera1/2/3 for Unity PiP (must run after create_scene).

    Order matches left→right in the lab Rerun layout:
      camera1 front scene, camera2 gripper-side, camera3 side scene.
    Unity panel "Save poses → YAML" writes so101_obs_cameras.yaml (does not edit this .py).
    """
    saved = _load_obs_camera_yaml()
    handles: dict[str, str] = {}
    handles["camera1"] = sim.add_scene_camera(
        _merge_obs_camera_cfg(OBS_CAMERA1_FRONT, saved.get("camera1"))
    )
    wrist_cfg = _merge_obs_camera_cfg(OBS_CAMERA2_WRIST, saved.get("camera2"))
    link_name = str(wrist_cfg.get("link") or "gripper_link")
    if robot.get_link(link_name) is None:
        link_name = str(
            robot.resolve_preferred_link_name(SO101_EE_CANDIDATES, SO101_EE_FALLBACK)
        )
        wrist_cfg["link"] = link_name
    handles["camera2"] = sim.add_entity_sensor(robot, wrist_cfg)
    handles["camera3"] = sim.add_scene_camera(
        _merge_obs_camera_cfg(OBS_CAMERA3_SIDE, saved.get("camera3"))
    )
    print(
        "SO101 observation cameras (Unity PiP): "
        f"camera1={handles['camera1']} (front scene) "
        f"camera2={handles['camera2']} (gripper-side@{link_name}) "
        f"camera3={handles['camera3']} (side scene)",
        flush=True,
    )
    return handles


# Mesh face → world +Z (up). See assets/pcb/purple_die_30mm/README.md.
_DIE_FACE_UP_QUAT_WXYZ: dict[int, tuple[float, float, float, float]] = {
    4: (1.0, 0.0, 0.0, 0.0),
    3: (0.0, 1.0, 0.0, 0.0),
    2: (0.70710678, 0.70710678, 0.0, 0.0),
    5: (0.70710678, -0.70710678, 0.0, 0.0),
    1: (0.70710678, 0.0, -0.70710678, 0.0),
    6: (0.70710678, 0.0, 0.70710678, 0.0),
}


def _quat_mul_wxyz(
    q1: tuple[float, ...] | np.ndarray, q2: tuple[float, ...] | np.ndarray
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_yaw_wxyz(yaw_rad: float) -> tuple[float, float, float, float]:
    h = 0.5 * float(yaw_rad)
    return (float(np.cos(h)), 0.0, 0.0, float(np.sin(h)))


def sample_tray_pose(
    rng: np.random.Generator | None = None,
    *,
    center_xy: tuple[float, float] = TRAY_XY,
    radius_m: float = TRAY_SPAWN_RADIUS_M,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Tray XY in a disk about ``center_xy``, clipped to the left-side box + random yaw."""
    gen = rng if rng is not None else np.random.default_rng()
    cx, cy = float(center_xy[0]), float(center_xy[1])
    x, y = cx, cy
    for _ in range(64):
        ang = float(gen.uniform(0.0, 2.0 * np.pi))
        rad = float(radius_m) * float(np.sqrt(gen.uniform(0.0, 1.0)))
        cand_x = cx + rad * float(np.cos(ang))
        cand_y = cy + rad * float(np.sin(ang))
        if float(TRAY_SPAWN_X_MIN) <= cand_x <= float(TRAY_SPAWN_X_MAX) and float(
            TRAY_SPAWN_Y_MIN
        ) <= cand_y <= float(TRAY_SPAWN_Y_MAX):
            x, y = cand_x, cand_y
            break
    else:
        x = float(np.clip(cx, TRAY_SPAWN_X_MIN, TRAY_SPAWN_X_MAX))
        y = float(np.clip(cy, TRAY_SPAWN_Y_MIN, TRAY_SPAWN_Y_MAX))
    yaw = float(gen.uniform(-np.pi, np.pi))
    return x, y, _quat_yaw_wxyz(yaw)


def teleport_tray(
    tray: Any,
    *,
    table_z: float = TRAY_Z,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Snap the tray to a fresh left-side pose (position + yaw)."""
    x, y, quat = sample_tray_pose(rng)
    tray.set_position([float(x), float(y), float(table_z)])
    tray.set_rotation([float(q) for q in quat])
    if hasattr(tray, "set_velocity"):
        tray.set_velocity([0.0, 0.0, 0.0])
    return x, y, quat


def draw_die_spawn_region(
    scene: Any,
    *,
    table_z: float = DIE_TABLE_Z,
    nodes: list[Any] | None = None,
) -> list[Any]:
    """Yellow rectangle on the table marking where dice may respawn (viewer only)."""
    from unisis.engine.debug.genesis_debug_draw import (
        genesis_clear_debug_object,
        genesis_draw_debug_line,
    )

    out: list[Any] = [] if nodes is None else nodes
    for node in list(out):
        genesis_clear_debug_object(scene, node)
    out.clear()
    if scene is None or not hasattr(scene, "draw_debug_line"):
        return out
    z = float(table_z) + float(DIE_SPAWN_VIZ_Z_EPS_M)
    x0, x1 = float(DIE_SPAWN_X_MIN), float(DIE_SPAWN_X_MAX)
    y0, y1 = float(DIE_SPAWN_Y_MIN), float(DIE_SPAWN_Y_MAX)
    corners = (
        np.array([x0, y0, z], dtype=float),
        np.array([x1, y0, z], dtype=float),
        np.array([x1, y1, z], dtype=float),
        np.array([x0, y1, z], dtype=float),
    )
    for i in range(4):
        try:
            node = genesis_draw_debug_line(
                scene,
                corners[i],
                corners[(i + 1) % 4],
                radius=float(DIE_SPAWN_VIZ_RADIUS_M),
                color=DIE_SPAWN_VIZ_RGBA,
            )
        except Exception as exc:
            print(f"[AUTO_PICK] die-spawn viz draw failed: {exc}", flush=True)
            break
        if node is not None:
            out.append(node)
    return out


def sample_die_pose(
    rng: np.random.Generator | None = None,
    *,
    tray_xy: tuple[float, float] = TRAY_XY,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """One die pose inside the right-of-tray spawn rectangle (random face + yaw)."""
    del tray_xy  # region already absolute; kept for call-site symmetry
    gen = rng if rng is not None else np.random.default_rng()
    x = float(gen.uniform(DIE_SPAWN_X_MIN, DIE_SPAWN_X_MAX))
    y = float(gen.uniform(DIE_SPAWN_Y_MIN, DIE_SPAWN_Y_MAX))
    face = int(gen.integers(1, 7))
    yaw = float(gen.uniform(-np.pi, np.pi))
    quat = _quat_mul_wxyz(_quat_yaw_wxyz(yaw), _DIE_FACE_UP_QUAT_WXYZ[face])
    return x, y, quat


def _build_die_poses(
    *,
    tray_xy: tuple[float, float] = TRAY_XY,
    seed: int = _DIE_LAYOUT_SEED,
    count: int = 1,
) -> tuple[tuple[float, float, tuple[float, float, float, float]], ...]:
    """Initial table dice (default: one) inside the right-of-tray spawn box."""
    rng = np.random.default_rng(int(seed))
    return tuple(sample_die_pose(rng, tray_xy=tray_xy) for _ in range(int(count)))


def teleport_die(
    die: Any,
    *,
    table_z: float = DIE_TABLE_Z,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Snap a die to a fresh random pose in the spawn rectangle and zero velocity."""
    x, y, quat = sample_die_pose(rng)
    z = float(table_z) + float(DIE_HALF_M)
    die.set_position([float(x), float(y), z])
    die.set_rotation([float(q) for q in quat])
    if hasattr(die, "set_velocity"):
        die.set_velocity([0.0, 0.0, 0.0])
    return x, y, quat


DIE_POSES: tuple[tuple[float, float, tuple[float, float, float, float]], ...] = (
    _build_die_poses(count=1)
)
DIE_XY: tuple[tuple[float, float], ...] = tuple((p[0], p[1]) for p in DIE_POSES)

# Genesis viewer auto pick-place (not Unity). G is free vs I/J/K/L/U/O/X/V/Z/SPACE/,/.
AUTO_PICK_KEY_NAME = "G"
# --record N LeRobot recording: one saved episode == one successful place rollout.
# Default is off (N=0); --auto alone only loops pick-place with no dataset write.
# Wall-clock slowdown for --replay (1.0 = dataset 30 Hz). Lower = slower to watch.
REPLAY_SPEED = 1.0
# Headless --infer: stop after this many applied actions (~30s @ 30Hz), then write mp4.
INFER_VIDEO_MAX_APPLIED = 900
INFER_VIDEO_DIR = PROJECT_ROOT / "outputs" / "policy_infer_videos"
# Policy observations use camera1/camera2 for the recorded front/wrist views.
INFER_CAMERA_KEYS = ("camera1", "camera2")


def add_so101_purple_die_scene(sim: Unisis) -> tuple[Any, list[Any], Any]:
    """Plane + table + wood tabletop slab + tray + free dice + SO101."""
    if not DIE_OBJ.is_file():
        raise FileNotFoundError(f"Purple die OBJ missing: {DIE_OBJ}")
    if not TRAY_OBJ.is_file():
        raise FileNotFoundError(f"Rounded tray OBJ missing: {TRAY_OBJ}")
    if not WOOD_TEXTURE.is_file():
        raise FileNotFoundError(f"Wood texture missing: {WOOD_TEXTURE}")
    if not WOOD_TABLETOP_OBJ.is_file():
        raise FileNotFoundError(f"Wood tabletop mesh missing: {WOOD_TABLETOP_OBJ}")

    sim.add_entity(
        {
            "type": "plane",
            "position": [0.0, 0.0, 0.0],
            # Collision floor only — Unity HDRP demo already has a ground; skip Genesis visual.
            "visualization": False,
        }
    )
    sim.add_entity(
        {
            "type": "mesh",
            "file": str(PCB_ASSETS / "table.glb"),
            "fixed": True,
            "scale": 1.5,
            "position": [0.0, 0.0, 0.5],
            "rotation": [1, 0, 0, 0],
        }
    )
    # Wide UV-mapped wood slab (OBJ+MTL → walnut texture). Box primitives stay solid color.
    sim.add_entity(
        {
            "id": "WoodTabletop",
            "type": "mesh",
            "file": str(WOOD_TABLETOP_OBJ),
            "fixed": True,
            "scale": 1.0,
            "friction": 0.85,
            "decimate": False,
            "convexify": True,
            "group_by_material": True,
            # Unity HDRP Sync: auto-add Planar Reflection Probe on this surface.
            "tags": ["planar_reflect"],
            "position": [
                float(TABLETOP_XY[0]),
                float(TABLETOP_XY[1]),
                float(TABLE_BASE_Z) + 0.5 * TABLETOP_THICK_M,
            ],
            "rotation": [1, 0, 0, 0],
        }
    )
    tray_x, tray_y, tray_quat = sample_tray_pose(
        np.random.default_rng(_DIE_LAYOUT_SEED + 7)
    )
    tray = sim.add_entity(
        {
            "id": "RoundedTray",
            "type": "mesh",
            "file": str(TRAY_OBJ),
            "fixed": True,
            "scale": 1.0,
            "decimate": False,
            "convexify": True,
            "group_by_material": True,
            "position": [float(tray_x), float(tray_y), float(TRAY_Z)],
            "rotation": [float(q) for q in tray_quat],
        }
    )

    dice: list[Any] = []
    for index, (x, y, quat) in enumerate(DIE_POSES):
        dice.append(
            sim.add_entity(
                {
                    "id": f"PurpleDie_{index}",
                    "type": "mesh",
                    "file": str(DIE_OBJ),
                    "fixed": False,
                    "scale": 1.0,
                    "rho": DIE_RHO,
                    "friction": DIE_FRICTION,
                    "decimate": False,
                    # Convex hull of the rounded die sits outside the visible faces
                    # ("air gap" grasp). Match visual mesh for sim2real.
                    "convexify": False,
                    "group_by_material": True,
                    "position": [
                        float(x),
                        float(y),
                        float(DIE_TABLE_Z) + float(DIE_HALF_M),
                    ],
                    "rotation": [float(q) for q in quat],
                }
            )
        )

    base_pos = SO101_BASE_POS.copy()
    base_pos[0] = float(SO101_PURPLE_DIE_BASE_XY[0])
    base_pos[1] = float(SO101_PURPLE_DIE_BASE_XY[1])
    base_pos[2] = float(DIE_TABLE_Z)
    robot = sim.add_entity(
        {
            "id": "SO101",
            "type": "urdf",
            "file": str(so101_debug_colored_urdf()),
            "position": base_pos.tolist(),
            "rotation": SO101_BASE_ROT,
            "use_fixed_base": True,
            "robot": True,
            "tags": ["robot", "so101"],
            "gravity_compensation": 1.0,
            "collision": True,
            # Use the jaw STL for collision geometry without convex-hull expansion.
            "convexify": False,
            "merge_fixed_links": False,
            "prioritize_urdf_material": True,
        }
    )
    return robot, dice, tray


