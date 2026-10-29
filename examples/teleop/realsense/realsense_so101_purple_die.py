"""RealSense UDP teleop for SO101 grasping purple 30 mm dice on the table.

Same SO101 mount / teleop stack as ``realsense_so101_pcb_cylinder.py``, but the
scene keeps only the table (no PCB board / cubes). Dice + tray meshes live under
``assets/pcb/purple_die_30mm`` and ``assets/pcb/rounded_tray_150mm``.

Also enables keyboard EE teleop (I/K/J/L/U/O + ,/.) and starts from the
official SO-101 new_calib rest pose (LeRobot / SO101-Nexus rest_qpos).

Camera side must already be running:
    bash run_native_demo.sh   # in ego-human-demonstration

Then from Unisis root (CPU):
    uv run python examples/teleop/realsense/realsense_so101_purple_die.py

Paper path (body/hand → sim IK → USB follower; no leader arm)::

    # Terminal A: RealSense tracker
    bash /Users/wt/Documents/Projects/ego-human-demonstration/run_native_demo.sh
    # Terminal B: stop lerobot-teleoperate first, then
    bash scripts/run_so101_purple_die_body_teleop.sh

Replay one exported LeRobot episode (joint actions @ 30 Hz, loops until Ctrl-C)::

    uv run python examples/teleop/realsense/realsense_so101_purple_die.py --replay
    uv run python examples/teleop/realsense/realsense_so101_purple_die.py --replay 0

Pure LeRobot async policy inference (no RealSense / keyboard EE / auto-pick)::

    uv run python examples/teleop/realsense/realsense_so101_purple_die.py \\
      --infer --server-address=172.31.0.53:8080 \\
      --pretrained-path=/home/wt/lerobot/outputs/train/smolvla_base_so101_purple_die_500/checkpoints/last/pretrained_model \\
      --synthetic

Camera keys follow the official robot_client naming (camera1/camera2), mapped from
the same front/wrist observation cameras used for recording.

After Unity calib: open a camera marker editor and click "Save poses → YAML"
(so101_obs_cameras.yaml beside this script); next start merges those poses.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from unisis import Unisis

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from realsense_franka_pcb_cylinder import PCB_ASSETS  # noqa: E402
from realsense_so101_pcb_cylinder import (  # noqa: E402
    FOLDED_ARM,
    FRANKA_OPEN_WIDTH_M,
    SIM_DT,
    SO101_BASE_POS,
    SO101_BASE_ROT,
    SO101_EE_CANDIDATES,
    SO101_EE_FALLBACK,
    SO101_URDF,
    so101_debug_colored_urdf,
)
from realsense_so101_pcb_cylinder import (
    run as run_so101_teleop,
)

from unisis.synthesis.utils.base_env import (  # noqa: E402
    pd_control_hz_to_steps,
    target_update_hz_to_steps,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Default: follow real SO101 follower on the lab LAN (override with SO101_STATE_URL).
DEFAULT_SO101_STATE_URL = "http://192.168.31.104:9870"
# Default: drive the same sim2real.py service (override with SO101_SIM2REAL_URL).
DEFAULT_SO101_SIM2REAL_URL = "http://192.168.31.104:9870"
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
# SPACE close jaw opening (m). 0 = fully shut; pinch comes from Genesis contact, not a freeze.
GRIP_CLOSE_WIDTH_M = 0.0
# Tray shifted left (−X); dice sit on its right (+X), not in front (+Y).
TRAY_XY = (
    0.20 + _WORK_CELL_SHIFT_XY[0],
    0.04 + _WORK_CELL_SHIFT_XY[1],
)
TRAY_Z = DIE_TABLE_Z
TRAY_HALF_M = 0.075
# Rounded 150 mm tray is a square footprint (not a tight inscribed circle).
# Old circle r=half−12mm rejected rim placements → PLACE FAIL then re-grab in tray.
TRAY_SUCCESS_HALF_M = TRAY_HALF_M + 0.01
TRAY_SUCCESS_Z_MIN_M = -0.02
TRAY_SUCCESS_Z_MAX_M = DIE_SIZE_M + 0.10
# Compat alias for older tests / logs.
TRAY_SUCCESS_RADIUS_M = TRAY_SUCCESS_HALF_M * float(np.sqrt(2.0))
# Tray jitter: disk about the nominal left-side center; hard-clipped so it
# never drifts into the die/right workspace (SO101 base ~x=0.10 after shift).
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
# Unity Save writes so101_obs_cameras.yaml (never edits this file).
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


# Mesh face → world +Z (up). See assets/pcb/purple_die_30mm/README_zh.md.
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
    from unisis.utils.genesis_debug_draw import (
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
RECORD_TASK = "Pick up the purple die and place it in the tray."
RECORD_REPO_ID = "local/so101_purple_die"
RECORD_OUTPUT_DIR = "datasets"
RECORD_FPS = 30
# Short keys for dataset recording: top=front scene, wrist=gripper.
RECORD_CAMERA_KEYS = ("top", "wrist")
# Local LeRobot export root (same as --record output).
DATASET_ROOT = PROJECT_ROOT / RECORD_OUTPUT_DIR / RECORD_REPO_ID
# Wall-clock slowdown for --replay (1.0 = dataset 30 Hz). Lower = slower to watch.
REPLAY_SPEED = 1.0
# Headless --infer: stop after this many applied actions (~30s @ 30Hz), then write mp4.
INFER_VIDEO_MAX_APPLIED = 900
INFER_VIDEO_DIR = PROJECT_ROOT / "outputs" / "policy_infer_videos"
# Checkpoint on 172.31.0.53 only accepts these image feature names (verified:
# top/wrist → no actions; camera1/camera2 → actions). Same physical cams as
# record top/wrist — training side likely renamed Unisis top→camera1, wrist→camera2.
INFER_CAMERA_KEYS = ("camera1", "camera2")
DEFAULT_POLICY_PRETRAINED = (
    "/home/wt/lerobot/outputs/train/smolvla_base_so101_purple_die_500/"
    "checkpoints/last/pretrained_model"
)


def load_lerobot_episode_actions(
    dataset_root: Path,
    episode_index: int = 0,
) -> np.ndarray:
    """Load ``action`` (N, 6) for one episode from a local LeRobot v3 dataset."""
    import pandas as pd

    root = Path(dataset_root)
    pars = sorted((root / "data").rglob("*.parquet"))
    if not pars:
        raise FileNotFoundError(f"No parquet under {root / 'data'}")
    df = pd.concat([pd.read_parquet(p) for p in pars], ignore_index=True)
    if "episode_index" not in df.columns or "action" not in df.columns:
        raise ValueError(
            f"Dataset missing episode_index/action columns: {list(df.columns)}"
        )
    ep = int(episode_index)
    g = df[df["episode_index"] == ep]
    if len(g) == 0:
        raise ValueError(
            f"episode_index={ep} not found (have 0..{int(df['episode_index'].max())})"
        )
    actions = np.stack(g["action"].to_numpy()).astype(np.float64)
    if actions.ndim != 2 or int(actions.shape[1]) != 6:
        raise ValueError(f"Expected action (N,6), got {actions.shape}")
    return actions


class So101LerobotDatasetReplay:
    """Play back one LeRobot episode with linear joint interpolation (loops).

    Dataset is recorded at ``RECORD_FPS`` (subsampled from physics). Replay lerps
    between those keyframes so hard ``set_dofs`` does not look like teleporting —
    especially the 1-frame open→close grip jumps that exist in the export.
    """

    help_line = (
        "REPLAY: looping exported LeRobot episode (interpolated); "
        "Z restarts episode; RealSense/keyboard EE ignored"
    )
    finished_message = "[REPLAY] stopped; exiting control loop"

    def __init__(
        self,
        *,
        actions: np.ndarray,
        episode_index: int = 0,
        action_hz: float = float(RECORD_FPS),
        dataset_root: Path | None = None,
        loop: bool = True,
        timestamps_s: np.ndarray | None = None,
    ) -> None:
        self._actions = np.asarray(actions, dtype=np.float64).reshape(-1, 6)
        self._episode_index = int(episode_index)
        self._dataset_root = (
            Path(dataset_root) if dataset_root is not None else DATASET_ROOT
        )
        self._api: dict[str, Any] = {}
        self._pass = 0
        self._done = False
        self._loop = bool(loop)
        # Nominal spacing. Real playback uses ``_times`` when the demo was slower
        # than this rate (LeRobot stamps every frame at 1/fps).
        self._frame_dt = 1.0 / max(float(action_hz), 1e-6)
        n = len(self._actions)
        if timestamps_s is not None and len(np.asarray(timestamps_s).reshape(-1)) == n:
            times = np.asarray(timestamps_s, dtype=np.float64).reshape(-1).copy()
            times -= float(times[0])
            times = np.maximum.accumulate(times)
        else:
            times = np.arange(n, dtype=np.float64) * float(self._frame_dt)
        self._times = times
        self._t0 = 0.0
        self._cursor = 0.0  # continuous frame index in [0, N)
        self._started = False
        self._last_log_i = -1

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)

    def is_active(self) -> bool:
        return not self._done

    def register_keybinds(self, **_kwargs: Any) -> list[Any]:
        return []

    def cancel(self) -> None:
        self._done = True

    def on_scene_reset(self) -> None:
        self._cursor = 0.0
        self._t0 = time.monotonic()
        self._last_log_i = -1
        print(
            f"[REPLAY] Z → restart episode={self._episode_index} (pass={self._pass})",
            flush=True,
        )

    def recording_finished(self) -> bool:
        return bool(self._done)

    def _sample_q(self, cursor: float) -> tuple[np.ndarray, float]:
        n = len(self._actions)
        if n == 1:
            row = self._actions[0]
            return row[:5].copy(), float(row[5])
        # Hold last keyframe after the final sample.
        if cursor >= float(n - 1):
            row = self._actions[-1]
            return row[:5].copy(), float(row[5])
        i0 = int(np.floor(cursor))
        i1 = min(i0 + 1, n - 1)
        alpha = float(cursor - i0)
        a0 = self._actions[i0]
        a1 = self._actions[i1]
        q = (1.0 - alpha) * a0 + alpha * a1
        return q[:5].copy(), float(q[5])

    def tick(self) -> None:
        apply_q = self._api.get("apply_joint_qpos")
        if not callable(apply_q) or self._done:
            return
        n = len(self._actions)
        if n == 0:
            self._done = True
            return
        now = time.monotonic()
        if not self._started:
            self._started = True
            self._t0 = now
            self._cursor = 0.0
            span = float(self._times[-1]) if n else 0.0
            print(
                f"[REPLAY] episode={self._episode_index} frames={n} "
                f"wall={span:.2f}s (interpolated) "
                f"loop={self._loop} root={self._dataset_root}",
                flush=True,
            )
        # Advance by the stored timeline, not by assuming every frame is 1/30 s.
        elapsed = now - float(self._t0)
        end = float(self._times[-1]) if n else 0.0
        self._cursor = float(
            np.interp(min(elapsed, end), self._times, np.arange(n, dtype=np.float64))
        )
        if elapsed >= end + max(float(self._frame_dt), 0.05):
            self._pass += 1
            print(
                f"[REPLAY] pass={self._pass} done ({n} frames) — "
                + ("looping" if self._loop else "exiting"),
                flush=True,
            )
            if self._loop:
                self._cursor = 0.0
                self._t0 = now
                self._last_log_i = -1
            else:
                self._done = True
                arm, grip = self._sample_q(float(n - 1))
                apply_q(arm, grip)
                return
        arm, grip = self._sample_q(self._cursor)
        apply_q(arm, grip)
        i_log = int(self._cursor)
        if i_log != self._last_log_i and (
            i_log == 0 or i_log % 30 == 0 or i_log >= n - 1
        ):
            self._last_log_i = i_log
            print(
                f"[REPLAY] pass={self._pass + 1} "
                f"{min(i_log + 1, n)}/{n} "
                f"lift={arm[1]:+.3f} grip={grip:+.3f}",
                flush=True,
            )


AUTO_PICK_POS_TOL_M = 0.028
AUTO_PICK_SOFT_TOL_M = 0.10
AUTO_PICK_XY_TOL_M = 0.020
# Copied from synthesis BaseEnvConfig + execute_joint_path / pose / grasp defaults.
# Colleague path timing: ~num_waypoints waypoints @ target_update_hz (NOT a fixed crawl).
AUTO_PICK_SIM_DT_S = float(SIM_DT)
AUTO_PICK_TARGET_UPDATE_HZ = 50.0
AUTO_PICK_PD_CONTROL_HZ = 250.0
AUTO_PICK_NUM_WAYPOINTS = 100
AUTO_PICK_CART_STEP_M = 0.002  # pose.cartesian_step_size floor
AUTO_PICK_DESCEND_STEP_M = 0.002
AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS = 200.0  # execute_joint_path default
AUTO_PICK_RELEASE_HOLD_MS = 200.0


def _auto_pick_ms_to_steps(ms: float) -> int:
    return max(1, int(round(float(ms) / 1000.0 / AUTO_PICK_SIM_DT_S)))


def _auto_pick_target_interval_steps() -> int:
    return target_update_hz_to_steps(AUTO_PICK_SIM_DT_S, AUTO_PICK_TARGET_UPDATE_HZ)


def _auto_pick_pd_interval_steps() -> int:
    return pd_control_hz_to_steps(AUTO_PICK_SIM_DT_S, AUTO_PICK_PD_CONTROL_HZ)


def _auto_pick_segment_step_m(distance_m: float) -> float:
    """Match synthesis plan_to_pose: span the segment in ~num_waypoints updates."""
    dist = max(float(distance_m), 0.0)
    if dist <= 1e-9:
        return float(AUTO_PICK_CART_STEP_M)
    return max(
        float(AUTO_PICK_CART_STEP_M),
        dist / float(AUTO_PICK_NUM_WAYPOINTS),
    )


def _auto_pick_wall_clock_timeouts() -> tuple[float, float]:
    # SO101 IK + slow cadence: synthesis 2s/segment is a lower bound, not enough wall clock.
    segment_s = float(AUTO_PICK_NUM_WAYPOINTS) / float(AUTO_PICK_TARGET_UPDATE_HZ)
    phase_timeout_s = max(90.0, segment_s * 8.0)
    hard_stall_s = max(180.0, segment_s * 16.0)
    return phase_timeout_s, hard_stall_s


# Seat the jaw PD, then lift (synthesis final_hold_ms).
AUTO_PICK_HOLD_CLOSE_STEPS = _auto_pick_ms_to_steps(AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS)
AUTO_PICK_HOLD_OPEN_STEPS = _auto_pick_ms_to_steps(AUTO_PICK_RELEASE_HOLD_MS)
# Tiny first lift while clamped, then full clearance.
AUTO_PICK_SOFT_LIFT_M = 0.028
AUTO_PICK_SOFT_LIFT_STEPS = max(
    _auto_pick_ms_to_steps(AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS),
    _auto_pick_target_interval_steps()
    * max(1, int(np.ceil(AUTO_PICK_SOFT_LIFT_M / AUTO_PICK_CART_STEP_M))),
)
AUTO_PICK_LIFT_CLEARANCE_M = 0.12
AUTO_PICK_TRAY_CLEARANCE_M = 0.10
# After hovering above the tray, lower EE (still closed) before opening so the
# die drops a short distance instead of bouncing from ~10 cm. Stay above the
# tray floor / die height — not a table-skimming grasp pose.
AUTO_PICK_PLACE_RELEASE_Z_M = 0.042
AUTO_PICK_PREGRASP_OFFSET_M = 0.10
# Pinch axis follows the die yaw (Franka-tested cascade): short side first,
# then other object axes, world axes only as fallback.
AUTO_PICK_CLOSING_AXES = (
    "object_short_axis",
    "object_long_axis",
    "object_x",
    "object_y",
    "world_x",
    "world_y",
)
# OS/Genesis key-repeat fires PRESS many times while G is held.
AUTO_PICK_DEBOUNCE_S = 0.45
# Soft advance / hard abort (wall-clock per phase), scaled with cart cadence.
AUTO_PICK_PHASE_TIMEOUT_S, AUTO_PICK_HARD_STALL_S = _auto_pick_wall_clock_timeouts()
# Auto-loop: brief pause after idle/reset before the next G-equivalent.
AUTO_PICK_AUTO_SETTLE_S = 0.35
AUTO_PICK_IK_FAIL_LOG_EVERY = 30
# gripper_frame +Z (approach) must align with world -Z before pinch.
AUTO_PICK_DOWN_DOT_MIN = 0.85
# Soft floor for timeout descend — below this, abort instead of digging.
AUTO_PICK_DOWN_DOT_SOFT = 0.85
# Joint assist: tip jaws down at hover (SO101 wrist_flex).
AUTO_PICK_WRIST_FLEX_DOWN = 1.55
# Only at target_update_hz (same gate as EE cmd) — not every physics tick.
AUTO_PICK_WRIST_FLEX_STEP = 0.04
# SO101 jaw geometry (measured from the STL meshes, gripper_frame_link coords):
# the fixed finger's inner face sits exactly at the EE origin and the finger body
# extends toward EE +X; the moving jaw opens toward EE −X. So a die is held with
# its rear face on the EE origin and its center at EE −X * half_width.
SO101_FIXED_FACE_GAP_M = 0.003
# EE (gripper_frame) above table at pinch. Keep low enough to bite, not so low
# the fixed pad digs into the wood.
AUTO_PICK_EE_ABOVE_TABLE_M = 0.007
# Pinch once height is close; use a slightly soft gate (exact 8 mm equality stalled).
AUTO_PICK_DESCEND_Z_TOL_M = 0.012
AUTO_PICK_DESCEND_Z_SOFT_M = 0.018
AUTO_PICK_YAW_TOL_RAD = 0.10
AUTO_PICK_ROLL_GAIN = 0.6
AUTO_PICK_ROLL_STEP_RAD = 0.06


def _to_np3(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size < 3 or not np.all(np.isfinite(arr[:3])):
        return None
    return arr[:3].copy()


def _to_np4(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
        return None
    return arr[:4].copy()


def _die_fixed_jaw_side(
    die_quat_wxyz: np.ndarray,
    die_center: np.ndarray,
    base_xy: np.ndarray,
    local_extents: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Pick the die face the fixed jaw should rest on.

    Candidates are the ±normals of the die's two most-horizontal local axes, so
    the gripper yaw follows the die's actual rotation. Among them take the one
    facing the robot base (the die's rear face). Returns (unit world XY normal
    pointing from die center toward that face, half width along it).
    """
    from unisis.synthesis.utils.engines.grasp.geometry import quat_to_rotmat_wxyz

    rot = quat_to_rotmat_wxyz(np.asarray(die_quat_wxyz, dtype=float).reshape(4))
    order = sorted(range(3), key=lambda i: abs(float(rot[2, i])))[:2]
    to_base = (
        np.asarray(base_xy, dtype=float).reshape(2)
        - np.asarray(die_center, dtype=float).reshape(3)[:2]
    )
    n = float(np.linalg.norm(to_base))
    to_base = to_base / n if n > 1e-6 else np.array([0.0, -1.0])
    best_dir = None
    best_half = 0.5 * float(DIE_SIZE_M)
    best_dot = -np.inf
    for idx in order:
        axis = np.array([rot[0, idx], rot[1, idx], 0.0], dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-6:
            continue
        axis /= norm
        half = (
            0.5 * float(local_extents[idx])
            if local_extents is not None
            else 0.5 * float(DIE_SIZE_M)
        )
        for sign in (1.0, -1.0):
            d = sign * axis
            dot = float(np.dot(d[:2], to_base))
            if dot > best_dot:
                best_dot, best_dir, best_half = dot, d, half
    if best_dir is None:
        best_dir = np.array([to_base[0], to_base[1], 0.0], dtype=float)
    return best_dir, best_half


def _yaw_error_rad(current_xy: np.ndarray, target_xy: np.ndarray) -> float:
    """Signed CCW angle (about world +Z) from current to target direction."""
    c = np.asarray(current_xy, dtype=float).reshape(-1)[:2]
    t = np.asarray(target_xy, dtype=float).reshape(-1)[:2]
    return float(np.arctan2(c[0] * t[1] - c[1] * t[0], float(np.dot(c, t))))


def die_in_tray(
    die_pos: np.ndarray,
    *,
    tray_xy: tuple[float, float] | np.ndarray = TRAY_XY,
    table_z: float = DIE_TABLE_Z,
    half_m: float = TRAY_SUCCESS_HALF_M,
    radius_m: float | None = None,
) -> bool:
    """True if the die center rests inside the tray square near table height.

    ``radius_m`` is accepted only for backward-compatible tests; the live check
    uses an axis-aligned square matching the 150 mm tray.
    """
    p = np.asarray(die_pos, dtype=float).reshape(3)
    tx, ty = float(tray_xy[0]), float(tray_xy[1])
    if radius_m is not None:
        if float((p[0] - tx) ** 2 + (p[1] - ty) ** 2) > float(radius_m) ** 2:
            return False
    else:
        if max(abs(float(p[0]) - tx), abs(float(p[1]) - ty)) > float(half_m):
            return False
    z = float(p[2]) - float(table_z)
    return float(TRAY_SUCCESS_Z_MIN_M) <= z <= float(TRAY_SUCCESS_Z_MAX_M)


def _so101_down_quat_wxyz(fixed_dir_world: np.ndarray | None = None) -> np.ndarray:
    """Top-down EE quat: EE +Z = world −Z, EE +X = die→fixed-jaw direction."""
    from unisis.synthesis.utils.engines.grasp.geometry import rotmat_to_quat_wxyz

    x = (
        np.array([0.0, -1.0, 0.0])
        if fixed_dir_world is None
        else np.asarray(fixed_dir_world, dtype=float).reshape(3).copy()
    )
    x[2] = 0.0
    n = float(np.linalg.norm(x))
    x = x / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.asarray(rotmat_to_quat_wxyz(np.column_stack([x, y, z])), dtype=float)


def _so101_ee_for_die(
    die_center: np.ndarray,
    *,
    fixed_dir_world: np.ndarray,
    half_width_m: float,
    table_z: float,
) -> np.ndarray:
    """EE target: fixed-jaw inner face (= EE origin) just outside the die's rear face."""
    d = np.asarray(fixed_dir_world, dtype=float).reshape(3).copy()
    d[2] = 0.0
    d /= max(float(np.linalg.norm(d)), 1e-9)
    ee = np.asarray(die_center, dtype=float).reshape(3) + d * (
        float(half_width_m) + float(SO101_FIXED_FACE_GAP_M)
    )
    ee[2] = float(table_z) + float(AUTO_PICK_EE_ABOVE_TABLE_M)
    return ee


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    a = np.asarray(q0, dtype=float).reshape(4)
    b = np.asarray(q1, dtype=float).reshape(4)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + float(t) * (b - a)
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta_0 = float(np.arccos(dot))
    theta = theta_0 * float(t)
    s0 = float(np.sin(theta_0 - theta) / np.sin(theta_0))
    s1 = float(np.sin(theta) / np.sin(theta_0))
    out = s0 * a + s1 * b
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _approach_axis_from_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    from unisis.teleop.retarget import franka as franka_retarget

    rot = franka_retarget._matrix_from_quat_wxyz(
        np.asarray(quat, dtype=float).reshape(4)
    )
    return np.asarray(rot[:, 2], dtype=float).reshape(3)


def _sample_world_center_up_grasp(die: Any) -> Any | None:
    """Use Unisis synthesis WorldCenterUpGraspEngine (same family as grasp_object)."""
    from unisis.synthesis.utils.engines.grasp.geometry import (
        extract_entity_trimesh,
        to_numpy,
    )
    from unisis.synthesis.utils.engines.grasp.models import GraspContext
    from unisis.synthesis.utils.engines.grasp.world_center_up_engine import (
        WorldCenterUpGraspEngine,
    )

    pos = _to_np3(die.get_pos())
    quat = _to_np4(die.get_quat())
    if pos is None or quat is None:
        return None
    try:
        mesh = extract_entity_trimesh(die, prefer_visual=True)
    except Exception as exc:
        print(f"[AUTO_PICK] mesh extract failed: {exc}", flush=True)
        return None
    context = GraspContext(
        budget=1,
        object_pos=np.asarray(to_numpy(pos), dtype=np.float64).reshape(3),
        object_quat_wxyz=np.asarray(to_numpy(quat), dtype=np.float64).reshape(4),
        pregrasp_offset=float(AUTO_PICK_PREGRASP_OFFSET_M),
        width_clearance=0.008,
        max_gripper_width=float(FRANKA_OPEN_WIDTH_M),
        min_gripper_width=0.0,
    )
    try:
        last_exc: Exception | None = None
        for axis in AUTO_PICK_CLOSING_AXES:
            try:
                candidates = WorldCenterUpGraspEngine().run(
                    mesh,
                    context,
                    {"closing_axis": axis},
                )
            except (ValueError, ModuleNotFoundError) as exc:
                last_exc = exc
                candidates = []
            if candidates:
                break
        if last_exc is not None and not candidates:
            print(f"[AUTO_PICK] grasp engine failed: {last_exc}", flush=True)
    except Exception as exc:
        print(f"[AUTO_PICK] grasp engine failed: {exc}", flush=True)
        return None
    if not candidates:
        return None
    return candidates[0]


class So101DieAutoPickPlace:
    """One-shot: closest die to EE → grasp → lift → above tray → lower → release.

    With ``auto_loop=True`` (``--auto``), each finish / Z-reset schedules the
    next pick without pressing G.
    """

    help_line = (
        f"AUTO_PICK: press {AUTO_PICK_KEY_NAME} = pick the die → tray; "
        f"on success tray+die respawn + arm→rest; Z resets both; --auto loops without G; "
        f"--record N writes N success rollouts → {RECORD_OUTPUT_DIR}/{RECORD_REPO_ID} "
        f"(omit --record = no dataset)"
    )

    def __init__(
        self,
        *,
        dice: list[Any],
        tray: Any | None = None,
        tray_xy: tuple[float, float] = TRAY_XY,
        table_z: float = DIE_TABLE_Z,
        auto_loop: bool = False,
    ) -> None:
        self._dice = list(dice)
        self._tray = tray
        self._tray_xy = (float(tray_xy[0]), float(tray_xy[1]))
        self._table_z = float(table_z)
        self._auto_loop = bool(auto_loop)
        self._auto_pending = False
        self._auto_ready_t = 0.0
        self._api: dict[str, Any] = {}
        self._phase = "idle"
        self._hold_left = 0
        self._target_pos: np.ndarray | None = None
        self._target_quat: np.ndarray | None = None
        self._die: Any | None = None
        self._grasp_pos: np.ndarray | None = None
        self._pregrasp_pos: np.ndarray | None = None
        self._last_request_t = 0.0
        self._phase_t0 = 0.0
        self._stall_logged = False
        self._ik_fail_streak = 0
        self._fixed_dir: np.ndarray | None = None
        self._roll_cmd: float | None = None
        self._scene: Any | None = None
        self._die_spawn_viz_nodes: list[Any] = []
        self._die_spawn_viz_t = 0.0
        # LeRobot rollout recording (enabled via bind record_* hooks).
        self._record_episode_idx = 0
        self._record_successes = 0
        self._recording_rollout = False
        self._record_done = False
        # execute_joint_path-style cadence (one waypoint / target_update_hz).
        self._cadence_sim_step = 0
        self._cadence_hold_left = 0
        self._cadence_active_cmd: np.ndarray | None = None
        self._phase_step_m = float(AUTO_PICK_CART_STEP_M)

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)

    def recording_finished(self) -> bool:
        return bool(self._record_done)

    def _record_start_rollout(self) -> None:
        """Begin a new LeRobot episode for this pick→place attempt."""
        start = self._api.get("record_start")
        if not callable(start):
            return
        # Drop any dangling buffer from a previous cancelled attempt.
        discard = self._api.get("record_discard")
        if callable(discard) and self._recording_rollout:
            discard()
        ep = int(self._record_episode_idx)
        start(ep)
        self._recording_rollout = True
        print(
            f"[RECORD] start rollout episode_index={ep} "
            f"(successes so far {self._record_successes}/"
            f"{self._api.get('record_max_successes', '?')})",
            flush=True,
        )

    def _record_discard_rollout(self, *, reason: str) -> None:
        if not self._recording_rollout:
            return
        discard = self._api.get("record_discard")
        if callable(discard):
            discard()
        self._recording_rollout = False
        print(f"[RECORD] discard rollout ({reason}) — not saved", flush=True)

    def _record_commit_success(self) -> None:
        """Save the current buffer as one episode only after PLACE SUCCESS."""
        if not self._recording_rollout:
            return
        stop = self._api.get("record_stop_success")
        n_frames = 0
        if callable(stop):
            n_frames = int(stop() or 0)
        self._recording_rollout = False
        self._record_successes += 1
        self._record_episode_idx += 1
        max_n = int(self._api.get("record_max_successes") or 0)
        print(
            f"[RECORD] saved rollout #{self._record_successes} "
            f"frames={n_frames} episode_index={self._record_episode_idx - 1}",
            flush=True,
        )
        if max_n > 0 and self._record_successes >= max_n:
            finalize = self._api.get("record_finalize")
            root = finalize() if callable(finalize) else None
            self._record_done = True
            self._auto_loop = False
            self._auto_pending = False
            print(
                f"[RECORD] done {self._record_successes} successful rollouts. "
                f"dataset_root={root}",
                flush=True,
            )

    def set_scene(self, scene: Any) -> None:
        self._scene = scene
        self.redraw_die_spawn_viz(force=True)

    def redraw_die_spawn_viz(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if (not force) and (now - float(self._die_spawn_viz_t)) < float(
            DIE_SPAWN_VIZ_REFRESH_S
        ):
            return
        self._die_spawn_viz_t = now
        if self._scene is None:
            return
        draw_die_spawn_region(
            self._scene,
            table_z=self._table_z,
            nodes=self._die_spawn_viz_nodes,
        )

    def is_active(self) -> bool:
        return self._phase != "idle"

    def set_tray(self, tray: Any, tray_xy: tuple[float, float] | None = None) -> None:
        self._tray = tray
        if tray_xy is not None:
            self._tray_xy = (float(tray_xy[0]), float(tray_xy[1]))
        else:
            self._sync_tray_xy()

    def _sync_tray_xy(self) -> tuple[float, float]:
        """Refresh cached tray XY from the live entity (tray may have been re-rolled)."""
        if self._tray is not None:
            pos = _to_np3(self._tray.get_pos())
            if pos is not None:
                self._tray_xy = (float(pos[0]), float(pos[1]))
        return self._tray_xy

    def _die_already_in_tray(self, die: Any) -> bool:
        pos = _to_np3(die.get_pos()) if die is not None else None
        if pos is None:
            return False
        return die_in_tray(pos, tray_xy=self._sync_tray_xy(), table_z=self._table_z)

    def enable_auto_loop(self, enabled: bool = True) -> None:
        self._auto_loop = bool(enabled)
        if self._auto_loop:
            self._schedule_auto(reason="enable")

    def _schedule_auto(self, *, reason: str = "") -> None:
        if not self._auto_loop:
            return
        self._auto_pending = True
        self._auto_ready_t = time.monotonic() + float(AUTO_PICK_AUTO_SETTLE_S)
        tag = f" ({reason})" if reason else ""
        print(
            f"[AUTO_PICK] auto: next pick in {AUTO_PICK_AUTO_SETTLE_S:.2f}s{tag}",
            flush=True,
        )

    def _reroll_tray(
        self,
    ) -> tuple[float, float, tuple[float, float, float, float]] | None:
        if self._tray is None:
            return None
        x, y, quat = teleport_tray(
            self._tray, table_z=self._table_z, rng=_DIE_RESPAWN_RNG
        )
        self._tray_xy = (float(x), float(y))
        print(
            f"[AUTO_PICK] tray xy=[{x:.3f},{y:.3f}] "
            f"yaw={np.degrees(np.arctan2(quat[3], quat[0]) * 2.0):.0f}deg",
            flush=True,
        )
        return x, y, quat

    def cancel(self) -> None:
        if self._phase == "idle":
            return
        print(f"[AUTO_PICK] cancelled (was {self._phase})", flush=True)
        open_grip = self._api.get("open_gripper")
        if callable(open_grip):
            open_grip()
        self._record_discard_rollout(reason="cancel")
        self._reset_idle()

    def on_scene_reset(self) -> None:
        """Z / scene reset: cancel auto-pick, re-roll tray then every table die."""
        self._record_discard_rollout(reason="Z reset")
        self._reset_idle()
        self._reroll_tray()
        for die in self._dice:
            if die is None:
                continue
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            die_id = getattr(die, "id", None) or getattr(die, "name", "?")
            print(
                f"[AUTO_PICK] reset respawn die={die_id} "
                f"xy=[{x:.3f},{y:.3f}] quat={np.round(quat, 3).tolist()}",
                flush=True,
            )
        if not self._record_done:
            self._schedule_auto(reason="Z reset")

    def _reset_idle(self) -> None:
        self._phase = "idle"
        self._hold_left = 0
        self._die = None
        self._grasp_pos = None
        self._pregrasp_pos = None
        self._target_pos = None
        self._fixed_dir = None
        self._roll_cmd = None
        self._stall_logged = False
        self._ik_fail_streak = 0
        self._cadence_hold_left = 0
        self._cadence_active_cmd = None
        self._phase_step_m = float(AUTO_PICK_CART_STEP_M)

    def _enter_phase(self, phase: str) -> None:
        self._phase = phase
        self._phase_t0 = time.monotonic()
        self._stall_logged = False
        self._ik_fail_streak = 0
        self._cadence_hold_left = 0
        self._cadence_active_cmd = None
        # Synthesis grasp/place: ~100 waypoints for the segment @ 50 Hz.
        if phase == "descend":
            self._phase_step_m = float(AUTO_PICK_DESCEND_STEP_M)
        else:
            target = None
            if phase in ("open", "pregrasp", "orient"):
                target = self._pregrasp_pos
            elif phase in (
                "soft_lift",
                "lift",
                "to_tray",
                "place_lower",
                "release",
                "retreat",
            ):
                target = self._target_pos
            err = self._ee_error(target) if target is not None else None
            self._phase_step_m = (
                _auto_pick_segment_step_m(err)
                if err is not None
                else float(AUTO_PICK_CART_STEP_M)
            )
        print(
            f"[AUTO_PICK] → {phase} step={self._phase_step_m * 1000:.1f}mm "
            f"@ {AUTO_PICK_TARGET_UPDATE_HZ:.0f}Hz",
            flush=True,
        )

    def register_keybinds(self, *, Key: Any, KeyAction: Any, Keybind: Any) -> list[Any]:
        key = getattr(Key, AUTO_PICK_KEY_NAME, None)
        if key is None:
            print(
                f"[AUTO_PICK] Key.{AUTO_PICK_KEY_NAME} missing; auto pick disabled",
                flush=True,
            )
            return []
        return [
            Keybind(
                "auto_pick_die_to_tray",
                key,
                KeyAction.PRESS,
                callback=self.request,
            )
        ]

    def request(self, *, from_auto: bool = False) -> None:
        now = time.monotonic()
        # Key-repeat / double-fire while G is held — silent ignore.
        # Auto-scheduled kicks bypass debounce (settle already spaced them).
        if (not from_auto) and (
            (now - float(self._last_request_t)) < float(AUTO_PICK_DEBOUNCE_S)
        ):
            return
        self._last_request_t = now
        self._auto_pending = False
        # Intentional second press: restart instead of "busy".
        if self.is_active():
            open_grip = self._api.get("open_gripper")
            if callable(open_grip):
                open_grip()
            self._record_discard_rollout(reason="restart")
            self._reset_idle()
            print("[AUTO_PICK] restart", flush=True)

        if self._record_done:
            print("[RECORD] already finished target successes; ignore pick", flush=True)
            return

        def _abort(msg: str) -> None:
            print(msg, flush=True)
            self._schedule_auto(reason="retry")

        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            _abort("[AUTO_PICK] not bound yet")
            return
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            _abort("[AUTO_PICK] EE pose unavailable")
            return

        best = None
        best_dist = float("inf")
        tray_stuck: list[Any] = []
        for die in self._dice:
            if die is None:
                continue
            pos = _to_np3(die.get_pos())
            if pos is None:
                continue
            # Skip flying dice and anything already seated in the tray.
            if float(pos[2]) > self._table_z + DIE_HALF_M + 0.06:
                continue
            if self._die_already_in_tray(die):
                tray_stuck.append(die)
                continue
            dist = float(np.linalg.norm(pos - ee_pos))
            if dist < best_dist:
                best_dist = dist
                best = die
        if best is None:
            # Die left in tray from a missed PLACE SUCCESS — force respawn, do not re-grab.
            if tray_stuck:
                print(
                    f"[AUTO_PICK] die already in tray → force respawn "
                    f"(n={len(tray_stuck)})",
                    flush=True,
                )
                self._reroll_tray()
                for die in tray_stuck:
                    teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
                self._schedule_auto(reason="cleared tray")
                return
            _abort("[AUTO_PICK] no reachable die near EE")
            return

        candidate = _sample_world_center_up_grasp(best)
        if candidate is None:
            _abort("[AUTO_PICK] synthesis grasp candidate failed")
            return

        grasp_center = _to_np3(candidate.pos)
        if grasp_center is None:
            _abort("[AUTO_PICK] invalid grasp pos")
            return
        # Pinch at ~die mid-height (not stabbing the top face).
        grasp_center = grasp_center.copy()
        grasp_center[2] = max(
            float(grasp_center[2]),
            float(self._table_z) + float(DIE_HALF_M) - 0.002,
        )

        robot = self._api.get("robot")
        base_pos = _to_np3(robot.get_pos()) if robot is not None else None
        base_xy = base_pos[:2] if base_pos is not None else np.zeros(2)
        die_quat = _to_np4(best.get_quat())
        meta = getattr(candidate, "metadata", None) or {}
        local_ext = meta.get("local_extents")
        fixed_dir, half_w = _die_fixed_jaw_side(
            die_quat if die_quat is not None else np.array([1.0, 0.0, 0.0, 0.0]),
            grasp_center,
            base_xy,
            None
            if local_ext is None
            else np.asarray(local_ext, dtype=float).reshape(3),
        )
        quat = _so101_down_quat_wxyz(fixed_dir)
        grasp_pos = _so101_ee_for_die(
            grasp_center,
            fixed_dir_world=fixed_dir,
            half_width_m=half_w,
            table_z=self._table_z,
        )
        pregrasp = grasp_pos.copy()
        pregrasp[2] = float(grasp_pos[2]) + float(AUTO_PICK_PREGRASP_OFFSET_M)
        shift = grasp_pos - grasp_center
        closing = -fixed_dir
        yaw_deg = float(
            np.degrees(np.arctan2(float(fixed_dir[1]), float(fixed_dir[0])))
        )
        strategy = (getattr(candidate, "metadata", None) or {}).get("closing_axis", "?")

        self._die = best
        self._grasp_pos = grasp_pos
        self._pregrasp_pos = pregrasp
        self._target_quat = quat
        self._fixed_dir = fixed_dir
        self._roll_cmd = None
        self._hold_left = _auto_pick_ms_to_steps(AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS)
        die_id = getattr(best, "id", None) or getattr(best, "name", "?")
        print(
            f"[AUTO_PICK] start die={die_id} dist={best_dist:.3f}m "
            f"obj={np.round(grasp_center, 3).tolist()} "
            f"ee={np.round(grasp_pos, 3).tolist()} "
            f"shift={np.round(shift, 3).tolist()} "
            f"close={np.round(closing, 2).tolist()} fixed_yaw={yaw_deg:.0f}deg "
            f"axis={strategy} half_w={half_w:.3f} "
            f"src={getattr(candidate, 'source', '?')}",
            flush=True,
        )
        open_grip = self._api.get("open_gripper")
        if callable(open_grip):
            open_grip()
        self._record_start_rollout()
        self._enter_phase("open")

    def _ee_error(self, target: np.ndarray) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            return None
        return float(np.linalg.norm(ee_pos - target))

    def _ee_xy_error(self, target: np.ndarray) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            return None
        return float(np.linalg.norm(ee_pos[:2] - np.asarray(target, dtype=float)[:2]))

    def _ee_z_error(self, target: np.ndarray) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            return None
        return float(abs(float(ee_pos[2]) - float(np.asarray(target, dtype=float)[2])))

    def _ee_down_dot(self) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        quat = _to_np4(ee_pose[1] if isinstance(ee_pose, tuple) else None)
        if quat is None:
            return None
        approach = _approach_axis_from_quat_wxyz(quat)
        return float(np.dot(approach, np.array([0.0, 0.0, -1.0], dtype=float)))

    def _measured_fixed_dir(self) -> np.ndarray | None:
        """World XY direction from the jaw gap toward the fixed finger.

        Geometry says EE +X; the sign is re-checked against the moving jaw link
        (which must sit on the opposite side).
        """
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        if not isinstance(ee_pose, tuple):
            return None
        ee_pos = _to_np3(ee_pose[0])
        quat = _to_np4(ee_pose[1])
        if ee_pos is None or quat is None:
            return None
        from unisis.teleop.retarget import franka as franka_retarget

        x_axis = franka_retarget._matrix_from_quat_wxyz(quat)[:, 0]
        get_jaw = self._api.get("get_moving_jaw_pos")
        jaw = _to_np3(get_jaw()) if callable(get_jaw) else None
        if jaw is not None and float(np.dot(jaw - ee_pos, x_axis)) > 0.0:
            x_axis = -x_axis
        d = np.array([x_axis[0], x_axis[1]], dtype=float)
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-6 else None

    def _yaw_error(self) -> float | None:
        if self._fixed_dir is None:
            return None
        cur = self._measured_fixed_dir()
        if cur is None:
            return None
        return _yaw_error_rad(cur, self._fixed_dir[:2])

    def _servo_roll(self) -> float | None:
        """Closed-loop wrist_roll so the fixed finger faces the die's rear face."""
        if self._roll_cmd is None:
            get_roll = self._api.get("get_wrist_roll")
            if not callable(get_roll):
                return None
            self._roll_cmd = float(get_roll())
        err = self._yaw_error()
        if err is not None:
            self._roll_cmd += float(
                np.clip(
                    float(AUTO_PICK_ROLL_GAIN) * err,
                    -float(AUTO_PICK_ROLL_STEP_RAD),
                    float(AUTO_PICK_ROLL_STEP_RAD),
                )
            )
        return err

    def _yaw_aligned(self) -> bool:
        err = self._yaw_error()
        return err is not None and abs(err) <= float(AUTO_PICK_YAW_TOL_RAD)

    def _jaws_vertical(self) -> bool:
        dot = self._ee_down_dot()
        return dot is not None and dot >= float(AUTO_PICK_DOWN_DOT_MIN)

    def _ee_reached(self, target: np.ndarray, *, soft: bool = False) -> bool:
        err = self._ee_error(target)
        if err is None:
            return False
        tol = float(AUTO_PICK_SOFT_TOL_M if soft else AUTO_PICK_POS_TOL_M)
        return err <= tol

    def _phase_timed_out(self) -> bool:
        return (time.monotonic() - float(self._phase_t0)) >= float(
            AUTO_PICK_PHASE_TIMEOUT_S
        )

    def _hard_stalled(self) -> bool:
        return (time.monotonic() - float(self._phase_t0)) >= float(
            AUTO_PICK_HARD_STALL_S
        )

    def _abort_episode(self, reason: str, *, respawn_die: bool = True) -> None:
        """Cancel the episode. On stall/timeout, respawn the die + arm→rest so
        --auto does not retry the same unreachable pose forever.
        """
        print(f"[AUTO_PICK] abort @ {self._phase}: {reason}", flush=True)
        open_grip = self._api.get("open_gripper")
        if callable(open_grip):
            open_grip()
        die = self._die
        self._record_discard_rollout(reason=f"abort:{reason}")
        self._reset_idle()
        if respawn_die and die is not None:
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            print(
                f"[AUTO_PICK] abort respawn die xy=[{x:.3f},{y:.3f}] "
                f"quat={np.round(quat, 3).tolist()}",
                flush=True,
            )
            reset_arm = self._api.get("reset_arm_home")
            if callable(reset_arm):
                reset_arm()
                print("[AUTO_PICK] abort → arm→rest", flush=True)
        else:
            print(
                "[AUTO_PICK] abort keeps die pose (arm/tray unchanged); "
                f"press {AUTO_PICK_KEY_NAME} / Z or wait for auto retry",
                flush=True,
            )
        self._schedule_auto(reason="stall abort")

    def _maybe_force_or_stall(
        self, target: np.ndarray, *, need_vertical: bool = False
    ) -> bool:
        """Return True if we should advance; hard-stall aborts + respawns."""
        pos_ok = self._ee_reached(target)
        vert_ok = (not need_vertical) or self._jaws_vertical()
        if pos_ok and vert_ok:
            return True
        if not self._phase_timed_out():
            return False
        err = self._ee_error(target)
        soft_pos = err is not None and err <= float(AUTO_PICK_SOFT_TOL_M)
        if soft_pos and vert_ok:
            if not self._stall_logged:
                self._stall_logged = True
                print(
                    f"[AUTO_PICK] soft-advance {self._phase} err={err:.3f}m "
                    f"down_dot={self._ee_down_dot()}",
                    flush=True,
                )
            return True
        if self._hard_stalled():
            self._abort_episode(
                f"stall @ {self._phase} "
                f"err={err if err is not None else float('nan'):.3f}m "
                f"down_dot={self._ee_down_dot()}"
            )
            return False
        if not self._stall_logged:
            self._stall_logged = True
            print(
                f"[AUTO_PICK] stall @ {self._phase} "
                f"err={err if err is not None else float('nan'):.3f}m "
                f"down_dot={self._ee_down_dot()} "
                f"need_vert={need_vertical} — waiting until "
                f"{AUTO_PICK_HARD_STALL_S:.0f}s then respawn",
                flush=True,
            )
        return False

    def _cmd_quat(self) -> np.ndarray:
        """Prefer current EE quat for transit; fall back to down quat."""
        down = self._target_quat
        assert down is not None
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return down
        ee_pose = get_ee()
        cur = _to_np4(ee_pose[1] if isinstance(ee_pose, tuple) else None)
        return cur if cur is not None else down

    def _drive_to(
        self,
        pos: np.ndarray,
        *,
        grip_open: bool,
        pos_only: bool = True,
        require_orientation: bool = False,
        step_m: float | None = None,
        assist_wrist_flex: bool = False,
    ) -> None:
        apply_ee = self._api.get("apply_ee")
        if not callable(apply_ee) or self._target_quat is None:
            return
        goal = np.asarray(pos, dtype=float).reshape(3)
        step = float(self._phase_step_m if step_m is None else step_m)
        target_iv = _auto_pick_target_interval_steps()
        pd_iv = _auto_pick_pd_interval_steps()

        if self._cadence_hold_left <= 0:
            get_ee = self._api.get("get_ee_pose")
            cmd = goal.copy()
            if callable(get_ee):
                ee_pose = get_ee()
                ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
                if ee_pos is not None:
                    delta = goal - ee_pos
                    dist = float(np.linalg.norm(delta))
                    if dist > step > 0.0:
                        cmd = ee_pos + delta * (step / dist)
            self._cadence_active_cmd = cmd
            self._cadence_hold_left = target_iv

        self._cadence_sim_step += 1
        self._cadence_hold_left -= 1

        cmd = self._cadence_active_cmd
        if cmd is None:
            return

        open_w = float(self._api.get("open_width_m", FRANKA_OPEN_WIDTH_M))
        close_w = float(self._api.get("close_width_m", 0.0))
        quat = self._target_quat if require_orientation else self._cmd_quat()

        ok: bool | None = None
        publish = self._cadence_sim_step % pd_iv == 0
        # New waypoint boundary: publish EE + optional wrist tip at command Hz only.
        new_waypoint = self._cadence_hold_left == target_iv - 1
        if publish:
            ok = apply_ee(
                cmd,
                quat,
                grip_width=open_w if grip_open else close_w,
                apply_wrist_roll=False,
                require_orientation=bool(require_orientation),
                pos_only=bool(pos_only),
                wrist_roll=self._roll_cmd,
            )
        if assist_wrist_flex and new_waypoint:
            nudge = self._api.get("nudge_wrist_flex")
            if callable(nudge):
                nudge(
                    float(AUTO_PICK_WRIST_FLEX_DOWN),
                    step=float(AUTO_PICK_WRIST_FLEX_STEP),
                )
        if ok is False:
            self._ik_fail_streak += 1
            if self._ik_fail_streak == 1 or (
                self._ik_fail_streak % int(AUTO_PICK_IK_FAIL_LOG_EVERY) == 0
            ):
                err = self._ee_error(pos)
                print(
                    f"[AUTO_PICK] IK fail x{self._ik_fail_streak} @ {self._phase} "
                    f"cmd={np.round(cmd, 3).tolist()} "
                    f"err={err if err is not None else float('nan'):.3f}m "
                    f"down_dot={self._ee_down_dot()} "
                    f"pos_only={pos_only}",
                    flush=True,
                )
        elif ok is True:
            self._ik_fail_streak = 0

    def tick(self) -> None:
        self.redraw_die_spawn_viz()
        if self._phase == "idle":
            if (
                self._auto_loop
                and self._auto_pending
                and time.monotonic() >= float(self._auto_ready_t)
            ):
                self._auto_pending = False
                self.request(from_auto=True)
            return
        if self._pregrasp_pos is None or self._grasp_pos is None:
            self.cancel()
            self._schedule_auto(reason="abort")
            return

        if self._phase == "open":
            self._hold_left -= 1
            # Pure XYZ transit — do not solve down-orientation yet.
            self._drive_to(self._pregrasp_pos, grip_open=True, pos_only=True)
            if self._hold_left <= 0:
                self._enter_phase("pregrasp")
            return

        if self._phase == "pregrasp":
            self._drive_to(self._pregrasp_pos, grip_open=True, pos_only=True)
            if self._maybe_force_or_stall(self._pregrasp_pos, need_vertical=False):
                self._enter_phase("orient")
            return

        if self._phase == "orient":
            # Hold hover with pos-only IK; tip jaws via wrist_flex (no sky-hook quat IK)
            # and servo wrist_roll to the die's yaw.
            self._servo_roll()
            self._drive_to(
                self._pregrasp_pos,
                grip_open=True,
                pos_only=True,
                assist_wrist_flex=True,
            )
            xy_err = self._ee_xy_error(self._pregrasp_pos)
            hover_ok = self._ee_reached(self._pregrasp_pos, soft=True) or (
                xy_err is not None and xy_err <= float(AUTO_PICK_XY_TOL_M)
            )
            if self._jaws_vertical() and hover_ok and self._yaw_aligned():
                print(
                    f"[AUTO_PICK] jaws vertical down_dot={self._ee_down_dot()} "
                    f"yaw_err={np.degrees(self._yaw_error() or 0.0):.1f}deg",
                    flush=True,
                )
                self._enter_phase("descend")
                return
            if self._phase_timed_out():
                dot = self._ee_down_dot()
                yaw_err = self._yaw_error()
                # Prefer soft-descend over abort when already hovering — wall-clock
                # alone is not "stuck"; yaw/tip often need longer than one timeout.
                if hover_ok and (
                    (
                        dot is not None
                        and float(dot) >= float(AUTO_PICK_DOWN_DOT_SOFT)
                        and yaw_err is not None
                        and abs(yaw_err) <= 2.0 * float(AUTO_PICK_YAW_TOL_RAD)
                    )
                    or (
                        dot is not None
                        and float(dot) >= 0.7
                        and yaw_err is not None
                        and abs(yaw_err) <= 3.0 * float(AUTO_PICK_YAW_TOL_RAD)
                    )
                ):
                    print(
                        f"[AUTO_PICK] orient timeout → descend down_dot={dot} "
                        f"yaw_err={np.degrees(yaw_err):.1f}deg",
                        flush=True,
                    )
                    self._enter_phase("descend")
                elif not self._hard_stalled():
                    # Keep tipping / rolling; only abort after hard stall.
                    if not self._stall_logged:
                        self._stall_logged = True
                        print(
                            f"[AUTO_PICK] orient waiting "
                            f"down_dot={dot if dot is not None else float('nan'):.3f} "
                            f"yaw_err="
                            f"{np.degrees(yaw_err) if yaw_err is not None else float('nan'):.1f}deg",
                            flush=True,
                        )
                else:
                    self._abort_episode(
                        f"orient unreachable down_dot="
                        f"{dot if dot is not None else float('nan'):.3f}"
                    )
            return

        if self._phase == "descend":
            # Keep wrist tipped and yaw locked while going down.
            self._servo_roll()
            self._drive_to(
                self._grasp_pos,
                grip_open=True,
                pos_only=True,
                assist_wrist_flex=True,
                step_m=float(AUTO_PICK_DESCEND_STEP_M),
            )
            z_err = self._ee_z_error(self._grasp_pos)
            z_ok = z_err is not None and z_err <= float(AUTO_PICK_DESCEND_Z_TOL_M)
            z_soft = z_err is not None and z_err <= float(AUTO_PICK_DESCEND_Z_SOFT_M)
            pos_gate = self._maybe_force_or_stall(self._grasp_pos, need_vertical=False)
            # Stall abort resets phase to idle inside _maybe_force_or_stall.
            if self._phase != "descend":
                return
            # After timeout: soft XY alone used to return True forever while Z stayed
            # outside the tight pinch band → never close, never PLACE SUCCESS, discard.
            allow_pinch = pos_gate and z_ok
            if (not allow_pinch) and self._phase_timed_out() and pos_gate:
                z_force = float(AUTO_PICK_SOFT_TOL_M)
                if z_err is not None and float(z_err) <= z_force:
                    allow_pinch = True
                    print(
                        f"[AUTO_PICK] pinch after soft-timeout "
                        f"z_err={float(z_err):.3f}m (≤{z_force:.3f})",
                        flush=True,
                    )
                elif z_soft:
                    allow_pinch = True
            if allow_pinch:
                if not self._jaws_vertical() and (
                    self._ee_down_dot() is None
                    or float(self._ee_down_dot() or 0.0) < 0.7
                ):
                    if not self._stall_logged:
                        self._stall_logged = True
                        print(
                            f"[AUTO_PICK] refuse pinch (slanted) "
                            f"down_dot={self._ee_down_dot()}",
                            flush=True,
                        )
                    if self._hard_stalled():
                        self._abort_episode("slanted jaws")
                    return
                print(
                    f"[AUTO_PICK] pinch z_err={z_err if z_err is not None else float('nan'):.3f}m",
                    flush=True,
                )
                self._hold_left = int(AUTO_PICK_HOLD_CLOSE_STEPS)
                close_grip = self._api.get("close_gripper")
                if callable(close_grip):
                    close_grip()
                self._enter_phase("close")
                return
            if self._phase_timed_out() and not self._stall_logged:
                self._stall_logged = True
                print(
                    f"[AUTO_PICK] descend waiting for Z "
                    f"z_err={z_err if z_err is not None else float('nan'):.3f}m "
                    f"(need≤{AUTO_PICK_DESCEND_Z_TOL_M:.3f}, "
                    f"soft≤{AUTO_PICK_DESCEND_Z_SOFT_M:.3f})",
                    flush=True,
                )
            if self._hard_stalled():
                self._abort_episode(
                    f"descend hang z_err="
                    f"{z_err if z_err is not None else float('nan'):.3f}m"
                )
            return

        if self._phase == "close":
            # Freeze XYZ during pinch — chasing the target knocks the die loose.
            # Grip stays shut via space_gripper_held from the initial close_gripper().
            self._hold_left -= 1
            if self._hold_left <= 0:
                soft = self._grasp_pos.copy()
                soft[2] = float(soft[2]) + float(AUTO_PICK_SOFT_LIFT_M)
                self._target_pos = soft
                self._hold_left = int(AUTO_PICK_SOFT_LIFT_STEPS)
                self._enter_phase("soft_lift")
            return

        if self._phase == "soft_lift":
            # Creep a few cm while clamped so contact can settle before full lift.
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
            )
            self._hold_left -= 1
            if self._ee_reached(self._target_pos, soft=True) or self._hold_left <= 0:
                lift = self._grasp_pos.copy()
                lift[2] = max(
                    float(lift[2]) + float(AUTO_PICK_LIFT_CLEARANCE_M),
                    self._table_z + float(AUTO_PICK_LIFT_CLEARANCE_M),
                )
                self._target_pos = lift
                self._enter_phase("lift")
            return

        if self._phase == "lift":
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
            )
            if self._maybe_force_or_stall(self._target_pos, need_vertical=False):
                tx, ty = self._sync_tray_xy()
                place = np.array(
                    [
                        float(tx),
                        float(ty),
                        self._table_z + float(AUTO_PICK_TRAY_CLEARANCE_M),
                    ],
                    dtype=float,
                )
                self._target_pos = place
                self._enter_phase("to_tray")
            return

        if self._phase == "to_tray":
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
                assist_wrist_flex=True,
            )
            if self._maybe_force_or_stall(self._target_pos, need_vertical=False):
                # Hover reached — creep down over the tray before opening.
                lower = self._target_pos.copy()
                lower[2] = float(self._table_z) + float(AUTO_PICK_PLACE_RELEASE_Z_M)
                self._target_pos = lower
                self._enter_phase("place_lower")
            return

        if self._phase == "place_lower":
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
                assist_wrist_flex=True,
                step_m=float(AUTO_PICK_DESCEND_STEP_M),
            )
            if self._maybe_force_or_stall(self._target_pos, need_vertical=True):
                self._hold_left = int(AUTO_PICK_HOLD_OPEN_STEPS)
                open_grip = self._api.get("open_gripper")
                if callable(open_grip):
                    open_grip()
                self._enter_phase("release")
            return

        if self._phase == "release":
            assert self._target_pos is not None
            self._drive_to(self._target_pos, grip_open=True, pos_only=True)
            self._hold_left -= 1
            if self._hold_left <= 0:
                retreat = self._target_pos.copy()
                retreat[2] += 0.06
                self._target_pos = retreat
                self._enter_phase("retreat")
            return

        if self._phase == "retreat":
            assert self._target_pos is not None
            self._drive_to(self._target_pos, grip_open=True, pos_only=True)
            if self._maybe_force_or_stall(self._target_pos, need_vertical=False):
                self._report_place_result()
                self._reset_idle()
                if not self._record_done:
                    self._schedule_auto(reason="episode done")
            return

        self.cancel()
        self._schedule_auto(reason="abort")

    def _report_place_result(self) -> None:
        """Log tray success/fail; on success re-roll tray + die and arm→rest."""
        die = self._die
        if die is None:
            print("[AUTO_PICK] done (no die tracked)", flush=True)
            return
        pos = _to_np3(die.get_pos())
        if pos is None:
            print("[AUTO_PICK] PLACE FAIL die pose unavailable", flush=True)
            return
        tray_xy = self._sync_tray_xy()
        ok = die_in_tray(pos, tray_xy=tray_xy, table_z=self._table_z)
        die_id = getattr(die, "id", None) or getattr(die, "name", "?")
        if not ok:
            # Near-miss: die clearly over the tray footprint after a full place —
            # still count as success so recording is not thrown away on rim/Z jitter.
            tx, ty = float(tray_xy[0]), float(tray_xy[1])
            dxy = max(abs(float(pos[0]) - tx), abs(float(pos[1]) - ty))
            z_off = float(pos[2]) - float(self._table_z)
            if dxy <= float(TRAY_HALF_M) + 0.025 and -0.03 <= z_off <= 0.12:
                ok = True
                print(
                    f"[AUTO_PICK] PLACE near-miss → SUCCESS die={die_id} "
                    f"dxy={dxy:.3f} z_off={z_off:+.3f} (save recording)",
                    flush=True,
                )
        if ok:
            print(
                f"[AUTO_PICK] PLACE SUCCESS die={die_id} "
                f"pos={np.round(pos, 3).tolist()} tray_xy={list(tray_xy)}",
                flush=True,
            )
            # Commit this rollout BEFORE respawn so the episode is only the
            # pick→place trajectory (one success = one LeRobot episode).
            self._record_commit_success()
            self._reroll_tray()
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            reset_arm = self._api.get("reset_arm_home")
            if callable(reset_arm):
                reset_arm()
            again = (
                "auto continues"
                if self._auto_loop and not self._record_done
                else (
                    "recording finished"
                    if self._record_done
                    else f"press {AUTO_PICK_KEY_NAME} again"
                )
            )
            print(
                f"[AUTO_PICK] respawn die={die_id} "
                f"xy=[{x:.3f},{y:.3f}] quat={np.round(quat, 3).tolist()} "
                f"+ arm→rest ({again})",
                flush=True,
            )
            return
        self._record_discard_rollout(reason="place fail")
        tx, ty = tray_xy
        half = float(TRAY_SUCCESS_HALF_M)
        dx = abs(float(pos[0]) - tx)
        dy = abs(float(pos[1]) - ty)
        print(
            f"[AUTO_PICK] PLACE FAIL die={die_id} "
            f"pos={np.round(pos, 3).tolist()} "
            f"dxy=[{dx:.3f},{dy:.3f}] (need≤{half:.3f}) "
            f"z_off={float(pos[2]) - self._table_z:+.3f}m "
            f"(no respawn; press {AUTO_PICK_KEY_NAME} / Z)",
            flush=True,
        )


class So101LerobotAsyncInference:
    """Drive SO101 from a LeRobot async policy server (no teleop / auto-pick)."""

    help_line = (
        "POLICY: LeRobot async inference owns joints; "
        "Z = restore locked tray+die (or re-roll if unlocked); RealSense/keyboard EE ignored"
    )

    def __init__(
        self,
        *,
        client: Any,
        task: str = RECORD_TASK,
        camera_handles: dict[str, str] | None = None,
        action_hz: float = float(RECORD_FPS),
        image_hw: tuple[int, int] = (int(OBS_CAM_RES[1]), int(OBS_CAM_RES[0])),
        table_z: float = DIE_TABLE_Z,
        scene_init: dict[str, Any] | None = None,
        video_path: Path | str | None = None,
        max_applied: int = 0,
    ) -> None:
        self._client = client
        self._task = str(task)
        self._cams: dict[str, str] = dict(camera_handles or {})
        self._api: dict[str, Any] = {}
        self._dice: list[Any] = []
        self._tray: Any | None = None
        self._table_z = float(table_z)
        # When set, start + Z always snap tray/die to this demo pose (no random).
        self._scene_init: dict[str, Any] | None = scene_init
        self._sent = 0
        self._applied = 0
        self._last_status_t = 0.0
        # Dataset / policy were recorded at RECORD_FPS — do NOT apply one action
        # per Genesis physics step (that burns a 50-step chunk in ~0.2s).
        self._action_period = 1.0 / max(float(action_hz), 1e-6)
        self._next_action_t = 0.0
        self._image_h = int(image_hw[0])
        self._image_w = int(image_hw[1])
        # Cap live camera grabs — ready_to_send can stay true for many physics
        # steps and re-rendering top+wrist every tick freezes the viewer.
        self._obs_min_period = max(1.0 / 10.0, float(self._action_period))
        self._next_obs_t = 0.0
        self._video_path = Path(video_path) if video_path else None
        self._max_applied = max(0, int(max_applied))
        self._video_frames: list[np.ndarray] = []
        self._video_done = False
        self._finished_message = ""

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)

    def set_camera_handles(self, handles: Mapping[str, str] | dict[str, str]) -> None:
        self._cams = dict(handles)

    def set_scene_props(
        self,
        *,
        dice: list[Any] | None = None,
        tray: Any | None = None,
        table_z: float | None = None,
    ) -> None:
        if dice is not None:
            self._dice = list(dice)
        if tray is not None:
            self._tray = tray
        if table_z is not None:
            self._table_z = float(table_z)
        if self._scene_init is not None:
            self._restore_locked_scene(reason="infer start")

    def is_active(self) -> bool:
        # Always claim control so RealSense / remote follow cannot overwrite joints.
        return True

    def register_keybinds(self, **_kwargs: Any) -> list[Any]:
        return []

    def cancel(self) -> None:
        self._drain_actions()

    def _restore_locked_scene(self, *, reason: str) -> None:
        if self._scene_init is None:
            return
        from realsense_so101_purple_die_body_record import apply_scene_init

        apply_scene_init(self._scene_init, dice=self._dice, tray=self._tray)
        die0 = (self._scene_init.get("dice") or [{}])[0]
        print(
            f"[POLICY] locked scene ({reason}) "
            f"die_pos={die0.get('pos')} "
            f"tray={self._scene_init.get('tray', {}).get('pos')}",
            flush=True,
        )

    def on_scene_reset(self) -> None:
        """Z / scene reset: drain policy queue; restore locked demo pose or re-roll."""
        self._drain_actions()
        self._next_action_t = 0.0
        if self._scene_init is not None:
            self._restore_locked_scene(reason="Z reset")
            print(
                "[POLICY] scene reset — drained queue + locked tray/die restored",
                flush=True,
            )
            return
        if self._tray is not None:
            x, y, quat = teleport_tray(
                self._tray, table_z=self._table_z, rng=_DIE_RESPAWN_RNG
            )
            print(
                f"[POLICY] reset tray xy=[{x:.3f},{y:.3f}] "
                f"yaw={np.degrees(np.arctan2(quat[3], quat[0]) * 2.0):.0f}deg",
                flush=True,
            )
        for die in self._dice:
            if die is None:
                continue
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            die_id = getattr(die, "id", None) or getattr(die, "name", "?")
            print(
                f"[POLICY] reset respawn die={die_id} "
                f"xy=[{x:.3f},{y:.3f}] quat={np.round(quat, 3).tolist()}",
                flush=True,
            )
        print(
            "[POLICY] scene reset — drained action queue + tray/die re-rolled",
            flush=True,
        )

    def recording_finished(self) -> bool:
        return bool(self._video_done)

    @property
    def finished_message(self) -> str:
        return str(self._finished_message or "")

    def finalize_video(self) -> Path | None:
        """Write side-by-side camera1|camera2 mp4 from buffered obs frames."""
        if self._video_path is None or not self._video_frames:
            return None
        out = Path(self._video_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fps = max(1.0, 1.0 / float(self._obs_min_period))
        try:
            import imageio.v2 as imageio

            imageio.mimsave(str(out), self._video_frames, fps=fps)
        except Exception:
            import cv2

            h, w = self._video_frames[0].shape[:2]
            writer = cv2.VideoWriter(
                str(out),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(fps),
                (int(w), int(h)),
            )
            for fr in self._video_frames:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
        print(
            f"[POLICY] wrote video frames={len(self._video_frames)} fps={fps:.1f} → {out}",
            flush=True,
        )
        return out

    def _drain_actions(self) -> None:
        while self._client.get_action(block=False) is not None:
            pass

    @staticmethod
    def _to_uint8_rgb(image: Any, height: int, width: int) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (3, 4):
            # CHW → HWC
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
            return np.zeros((height, width, 3), dtype=np.uint8)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            if (
                np.issubdtype(arr.dtype, np.floating)
                and float(np.nanmax(arr)) <= 1.0 + 1e-3
            ):
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if int(arr.shape[0]) != int(height) or int(arr.shape[1]) != int(width):
            try:
                import cv2

                arr = cv2.resize(
                    arr, (int(width), int(height)), interpolation=cv2.INTER_AREA
                )
            except Exception:
                from PIL import Image

                arr = np.asarray(
                    Image.fromarray(arr).resize(
                        (int(width), int(height)), Image.BILINEAR
                    )
                )
        return np.ascontiguousarray(arr)

    def _read_images(self) -> dict[str, np.ndarray]:
        sim = self._api.get("sim")
        h, w = self._image_h, self._image_w
        out: dict[str, np.ndarray] = {}
        for short, hid in self._cams.items():
            rgb = None
            if sim is not None and hid and hasattr(sim, "get_sensor_output"):
                try:
                    frame = sim.get_sensor_output(hid)
                    if isinstance(frame, dict):
                        rgb = frame.get("rgb")
                except Exception:
                    rgb = None
            if rgb is None:
                out[str(short)] = np.zeros((h, w, 3), dtype=np.uint8)
            else:
                out[str(short)] = self._to_uint8_rgb(rgb, h, w)
        return out

    def _buffer_video_frame(self, images: dict[str, np.ndarray]) -> None:
        if self._video_path is None:
            return
        left = images.get("camera1")
        right = images.get("camera2")
        if left is None and right is None:
            return
        h, w = self._image_h, self._image_w
        if left is None:
            left = np.zeros((h, w, 3), dtype=np.uint8)
        if right is None:
            right = np.zeros((h, w, 3), dtype=np.uint8)
        self._video_frames.append(np.concatenate([left, right], axis=1))

    def tick(self) -> None:
        if self._video_done:
            return
        get_state = self._api.get("get_joint_state")
        apply_q = self._api.get("apply_joint_qpos")
        if not callable(get_state) or not callable(apply_q):
            return
        now = time.monotonic()
        if now >= float(self._next_obs_t) and self._client.ready_to_send_observation():
            from unisis.inference.lerobot_async import pack_so101_raw_observation

            images = self._read_images()
            self._buffer_video_frame(images)
            raw = pack_so101_raw_observation(
                state=get_state(),
                images=images,
                task=self._task,
            )
            if self._client.offer_observation(raw, task=self._task):
                self._sent += 1
                self._next_obs_t = now + float(self._obs_min_period)
            else:
                # Still paid for a render; back off briefly.
                self._next_obs_t = now + 0.05
        # Pace action playback to dataset FPS (same as official robot_client control loop).
        if now < float(self._next_action_t):
            return
        action = self._client.get_action(block=False)
        if action is None:
            return
        from unisis.inference.lerobot_async import (
            action_tensor_to_so101_dict,
            so101_dict_to_qpos,
        )

        arm, grip = so101_dict_to_qpos(action_tensor_to_so101_dict(action))
        apply_q(arm, grip)
        self._applied += 1
        self._next_action_t = now + float(self._action_period)
        if (
            self._max_applied > 0
            and self._applied >= int(self._max_applied)
            and not self._video_done
        ):
            self._video_done = True
            path = self.finalize_video()
            self._finished_message = (
                f"[POLICY] headless done applied={self._applied} video={path or 'none'}"
            )
            print(self._finished_message, flush=True)
            return
        if now - float(self._last_status_t) >= 2.0:
            self._last_status_t = now
            qsz = (
                self._client.queue_size() if hasattr(self._client, "queue_size") else -1
            )
            print(
                f"[POLICY] sent={self._sent} applied={self._applied} queue={qsz} "
                f"hz={1.0 / self._action_period:.0f} "
                f"a={np.round(np.asarray(action, dtype=float).reshape(-1), 3).tolist()}",
                flush=True,
            )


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
            # Keep jaw STL as collision (same file as visual); do not inflate via hull.
            "convexify": False,
            "merge_fixed_links": False,
            "prioritize_urdf_material": True,
        }
    )
    return robot, dice, tray


def run(
    port: int,
    hand: str,
    *,
    show_viewer: bool = True,
    synthetic: bool = False,
    max_steps: int = 0,
    auto_loop: bool = False,
    record_episodes: int = 0,
    infer: bool = False,
    replay_episode: int | None = None,
    policy_server_address: str = "",
    policy_pretrained_path: str = "",
    policy_type: str = "smolvla",
    policy_device: str = "cuda",
    policy_actions_per_chunk: int = 50,
    policy_chunk_size_threshold: float = 0.5,
    policy_task: str = RECORD_TASK,
    paper_trial: Any | None = None,
) -> None:
    if not SO101_URDF.is_file():
        raise FileNotFoundError(f"SO101 URDF missing: {SO101_URDF}")
    if not DIE_OBJ.is_file():
        raise FileNotFoundError(f"Purple die OBJ missing: {DIE_OBJ}")
    if not TRAY_OBJ.is_file():
        raise FileNotFoundError(f"Rounded tray OBJ missing: {TRAY_OBJ}")

    if infer and replay_episode is not None:
        raise ValueError("--infer and --replay are mutually exclusive")
    if infer:
        if not policy_server_address:
            raise ValueError("--infer requires --server-address host:port")
        if not policy_pretrained_path:
            raise ValueError(
                "--infer requires --pretrained-path (loaded on the server)"
            )
        if auto_loop:
            print("[POLICY] --auto ignored under --infer", flush=True)
        if int(record_episodes) > 0:
            print("[POLICY] --record ignored under --infer", flush=True)
    if replay_episode is not None:
        if auto_loop:
            print("[REPLAY] --auto ignored under --replay", flush=True)
        if int(record_episodes) > 0:
            print("[REPLAY] --record ignored under --replay", flush=True)

    # Optional remote links: only when the caller exports the URL env vars.
    # Defaults above are documentation — do not auto-enable (avoids spam when robot PC is down).
    if "SO101_STATE_URL" in os.environ and "SO101_STATE_HZ" not in os.environ:
        os.environ["SO101_STATE_HZ"] = "60"
    if "SO101_SIM2REAL_URL" in os.environ and "SO101_SIM2REAL_HZ" not in os.environ:
        os.environ["SO101_SIM2REAL_HZ"] = "30"

    # Local USB follower (this Mac's SO101) — preferred over HTTP sim2real when present.
    # Do not auto-enable if user already set SO101_SIM2REAL_URL (colleague remote).
    # SO101_LOCAL_DISABLE=1 → force sim-only (debug body→sim without risking the arm).
    if (os.environ.get("SO101_LOCAL_DISABLE") or "").strip() in (
        "1",
        "true",
        "True",
        "yes",
    ):
        os.environ.pop("SO101_LOCAL_PORT", None)
        print("[LOCAL] disabled (SO101_LOCAL_DISABLE) — sim-only", flush=True)
    _local_port = (os.environ.get("SO101_LOCAL_PORT") or "").strip()
    if not _local_port and "SO101_SIM2REAL_URL" not in os.environ:
        if (os.environ.get("SO101_LOCAL_DISABLE") or "").strip() not in (
            "1",
            "true",
            "True",
            "yes",
        ):
            _default_follower = "/dev/tty.usbmodem5B901032431"
            if os.path.exists(_default_follower):
                os.environ["SO101_LOCAL_PORT"] = _default_follower
                os.environ.setdefault("SO101_LOCAL_ID", "wt_follower_arm")
                os.environ.setdefault("SO101_LOCAL_HZ", "30")
                print(
                    f"[LOCAL] SO101 follower port auto-set {_default_follower} "
                    f"(id={os.environ['SO101_LOCAL_ID']})",
                    flush=True,
                )
    elif _local_port:
        os.environ.setdefault("SO101_LOCAL_ID", "wt_follower_arm")
        os.environ.setdefault("SO101_LOCAL_HZ", "30")

    _drive = (
        f"local USB {os.environ.get('SO101_LOCAL_PORT')}"
        if (os.environ.get("SO101_LOCAL_PORT") or "").strip()
        else (
            f"HTTP sim2real {os.environ.get('SO101_SIM2REAL_URL')}"
            if (os.environ.get("SO101_SIM2REAL_URL") or "").strip()
            else "sim-only (no real follower)"
        )
    )
    print(
        f"[PAPER PATH] RealSense/keyboard → sim IK → {_drive}; "
        f"UDP {port}; leader arm not required",
        flush=True,
    )

    scene_holder: dict[str, Any] = {
        "dice": [],
        "tray": None,
        "tray_xy": TRAY_XY,
        "record_handles": {},
    }

    def _scene_builder(sim: Unisis) -> tuple[Any, list[Any]]:
        robot, dice, tray = add_so101_purple_die_scene(sim)
        scene_holder["dice"] = dice
        scene_holder["tray"] = tray
        tpos = _to_np3(tray.get_pos()) if tray is not None else None
        if tpos is not None:
            scene_holder["tray_xy"] = (float(tpos[0]), float(tpos[1]))
        return robot, dice

    policy_client = None
    auto_pick: Any = None
    policy_owns = bool(infer) or (replay_episode is not None)
    if replay_episode is not None:
        actions = load_lerobot_episode_actions(DATASET_ROOT, int(replay_episode))
        teleop_extension: Any = So101LerobotDatasetReplay(
            actions=actions,
            episode_index=int(replay_episode),
            action_hz=float(RECORD_FPS) * float(REPLAY_SPEED),
            dataset_root=DATASET_ROOT,
        )
        print(
            f"[REPLAY] loaded episode={int(replay_episode)} "
            f"frames={len(actions)} from {DATASET_ROOT} "
            f"speed={REPLAY_SPEED}x (~{RECORD_FPS * REPLAY_SPEED:.1f} Hz)",
            flush=True,
        )
    elif infer:
        from unisis.inference.lerobot_async import (
            AsyncPolicyClient,
            AsyncPolicyClientConfig,
        )

        policy_client = AsyncPolicyClient(
            AsyncPolicyClientConfig(
                server_address=str(policy_server_address),
                policy_type=str(policy_type),
                pretrained_name_or_path=str(policy_pretrained_path),
                actions_per_chunk=int(policy_actions_per_chunk),
                policy_device=str(policy_device),
                client_device="cpu",
                chunk_size_threshold=float(policy_chunk_size_threshold),
                # Match checkpoint image feature names (not Unisis record keys top/wrist).
                camera_keys=INFER_CAMERA_KEYS,
                image_height=int(OBS_CAM_RES[1]),
                image_width=int(OBS_CAM_RES[0]),
                fps=int(RECORD_FPS),
            )
        )
        if not policy_client.start():
            raise RuntimeError(
                f"Failed to connect policy server at {policy_server_address}"
            )
        policy_client.start_action_receiver()
        playback_hz = float(RECORD_FPS) * float(REPLAY_SPEED)
        # Force the single body-record demo layout so infer matches that episode.
        from realsense_so101_purple_die_body_record import (
            DATASET_ROOT as _BODY_DATASET_ROOT,
        )
        from realsense_so101_purple_die_body_record import (
            load_scene_init as _load_body_scene_init,
        )

        locked_scene = _load_body_scene_init(0)
        if locked_scene is None:
            raise FileNotFoundError(
                "Missing body-record scene_init for locked infer: "
                f"{_BODY_DATASET_ROOT / 'meta' / 'scene_init' / 'episode_000000.json'}"
            )
        video_path = None
        max_applied = 0
        if not show_viewer:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            video_path = INFER_VIDEO_DIR / f"infer_{stamp}.mp4"
            max_applied = int(INFER_VIDEO_MAX_APPLIED)
        teleop_extension = So101LerobotAsyncInference(
            client=policy_client,
            task=str(policy_task),
            # Same wall-clock pace as --replay (debug watch). Not the real 30 Hz eval rate.
            action_hz=playback_hz,
            scene_init=locked_scene,
            video_path=video_path,
            max_applied=max_applied,
        )
        die0 = (locked_scene.get("dice") or [{}])[0]
        print(
            f"[POLICY] connected {policy_server_address} "
            f"type={policy_type} path={policy_pretrained_path} "
            f"playback={REPLAY_SPEED}x (~{playback_hz:.1f} Hz); "
            f"LOCKED die={die0.get('pos')} tray={locked_scene.get('tray', {}).get('pos')}"
            + (
                f"; headless video→{video_path} stop@{max_applied}"
                if video_path is not None
                else ""
            ),
            flush=True,
        )
    else:
        auto_pick = So101DieAutoPickPlace(
            dice=[],
            tray=None,
            tray_xy=TRAY_XY,
            table_z=DIE_TABLE_Z,
            auto_loop=bool(auto_loop),
        )
        teleop_extension = auto_pick

    def _after_create(sim: Unisis, robot: Any) -> None:
        caps = register_observation_cameras(sim, robot)
        rh = scene_holder["record_handles"]
        rh.clear()
        rh["top"] = caps["camera1"]
        rh["wrist"] = caps["camera2"]
        if replay_episode is not None:
            return
        if infer:
            # camera1=front (record top), camera2=wrist (record wrist) — same images,
            # names required by the remote SmolVLA checkpoint / official robot_client.
            teleop_extension.set_camera_handles(
                {
                    "camera1": caps["camera1"],
                    "camera2": caps["camera2"],
                }
            )
            teleop_extension.set_scene_props(
                dice=list(scene_holder.get("dice") or []),
                tray=scene_holder.get("tray"),
                table_z=DIE_TABLE_Z,
            )
            return
        assert auto_pick is not None
        auto_pick._dice = list(scene_holder.get("dice") or [])
        auto_pick.set_tray(
            scene_holder.get("tray"),
            tray_xy=scene_holder.get("tray_xy"),
        )
        auto_pick.set_scene(sim.get_scene())
        if auto_loop:
            auto_pick.enable_auto_loop(True)

    recording_spec = None
    record_handles: dict[str, str] | None = None
    record_n = 0 if policy_owns else max(0, int(record_episodes))
    if record_n > 0:
        from unisis.engine.data.recording import RecordingSpec

        # Absolute output under the repo so the train path is unambiguous.
        out_dir = str((PROJECT_ROOT / RECORD_OUTPUT_DIR).resolve())
        recording_spec = RecordingSpec.so101_vla(
            repo_id=RECORD_REPO_ID,
            task=RECORD_TASK,
            output_dir=out_dir,
            camera_keys=RECORD_CAMERA_KEYS,
            image_height=int(OBS_CAM_RES[1]),
            image_width=int(OBS_CAM_RES[0]),
            fps=RECORD_FPS,
            record_hz=float(RECORD_FPS),
            resume=True,
        )
        record_handles = scene_holder["record_handles"]

    record_tag = (
        f"; record×{record_n}→"
        + str((PROJECT_ROOT / RECORD_OUTPUT_DIR / RECORD_REPO_ID).resolve())
        if record_n > 0
        else "; record off"
    )
    if replay_episode is not None:
        mode_tag = f"; REPLAY episode={int(replay_episode)} from {DATASET_ROOT.name}"
    elif infer:
        mode_tag = f"; POLICY infer @ {policy_server_address}"
    else:
        mode_tag = (
            f"; auto-pick {AUTO_PICK_KEY_NAME}"
            f"{' LOOP' if auto_loop else ''}"
            f"{record_tag}; keyboard EE on"
        )
    print(
        f"SO101 purple-die scene; {len(DIE_XY)} die @ {DIE_OBJ.name} "
        f"spawn=[{DIE_SPAWN_X_MIN:.2f}:{DIE_SPAWN_X_MAX:.2f},"
        f"{DIE_SPAWN_Y_MIN:.2f}:{DIE_SPAWN_Y_MAX:.2f}]; "
        f"tray @ {TRAY_OBJ.name} left-disk r≤{TRAY_SPAWN_RADIUS_M:.2f}m "
        f"x≤{TRAY_SPAWN_X_MAX:.2f}; "
        f"wood tabletop mesh @ {WOOD_TABLETOP_OBJ.name}; "
        f"remote follow {os.environ.get('SO101_STATE_URL') or 'off'}; "
        f"sim2real {os.environ.get('SO101_SIM2REAL_URL') or 'off'}; "
        f"obs cams camera1/front+camera2/gripper-side+camera3/side; "
        f"Unity sync {'on' if show_viewer else 'off'}; rest start"
        f"{mode_tag}; "
        f"UDP {port}; CPU Genesis",
        flush=True,
    )
    try:
        run_so101_teleop(
            port,
            hand,
            show_viewer=show_viewer,
            synthetic=synthetic if not policy_owns else True,
            max_steps=max_steps,
            scene_builder=_scene_builder,
            initial_arm=FOLDED_ARM,
            # enable_keyboard_ee=True for manual teleop (off for --infer / --replay).
            enable_keyboard_ee=(not policy_owns),
            grip_close_width_m=GRIP_CLOSE_WIDTH_M,
            # Headless infer: skip Unity bridge (extra sync cost, no one watching).
            enable_unity_sync=bool(show_viewer),
            after_create_scene=_after_create,
            teleop_extension=teleop_extension,
            recording_spec=recording_spec,
            recording_camera_handles=record_handles,
            record_max_success_episodes=record_n,
            paper_trial=paper_trial,
        )
    finally:
        if hasattr(teleop_extension, "finalize_video"):
            try:
                if not getattr(teleop_extension, "recording_finished", lambda: False)():
                    teleop_extension.finalize_video()
            except Exception as exc:
                print(f"[POLICY] finalize_video failed: {exc}", flush=True)
        if policy_client is not None:
            policy_client.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RealSense SO101 teleop grasping purple 30 mm dice on the table"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default="right")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Loop auto pick-place without pressing G; Z still random-resets then continues",
    )
    parser.add_argument(
        "--record",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Record N successful place rollouts to LeRobot under "
            f"{RECORD_OUTPUT_DIR}/{RECORD_REPO_ID} (default: 0 = no recording). "
            "Appends if the dataset already exists."
        ),
    )
    parser.add_argument(
        "--infer",
        action="store_true",
        help=(
            "Pure LeRobot async policy inference (no RealSense/keyboard EE/auto-pick). "
            "Requires --server-address and --pretrained-path."
        ),
    )
    parser.add_argument(
        "--replay",
        type=int,
        nargs="?",
        const=0,
        default=None,
        metavar="EP",
        help=(
            "Replay one exported LeRobot episode (joint actions @ "
            f"{RECORD_FPS} Hz) from {RECORD_OUTPUT_DIR}/{RECORD_REPO_ID}, "
            "looping until Ctrl-C. Omit EP to use episode 0. Z restarts the episode."
        ),
    )
    parser.add_argument(
        "--server-address",
        type=str,
        default="",
        help="Policy server host:port (required with --infer)",
    )
    parser.add_argument(
        "--pretrained-path",
        type=str,
        default=os.environ.get("LEROBOT_PRETRAINED_PATH", DEFAULT_POLICY_PRETRAINED),
        help="Checkpoint path/id loaded on the policy server (required with --infer)",
    )
    parser.add_argument("--policy-type", type=str, default="smolvla")
    parser.add_argument("--policy-device", type=str, default="cuda")
    parser.add_argument("--actions-per-chunk", type=int, default=25)
    parser.add_argument("--chunk-size-threshold", type=float, default=0.3)
    parser.add_argument("--task", type=str, default=RECORD_TASK)
    parser.add_argument(
        "--paper-exp4",
        action="store_true",
        help="Paper Exp4 real-robot trial: 120s, manual S/F, log Paper/exp4_so101/",
    )
    parser.add_argument(
        "--paper-task",
        choices=("T1", "T2", "T3"),
        default="T1",
        help="Exp4 task id (see Paper/exp4_so101/README.md)",
    )
    parser.add_argument(
        "--paper-interface",
        choices=("body", "leader", "anyteleop"),
        default="body",
        help="Exp4 interface label written to trials.csv",
    )
    parser.add_argument(
        "--paper-operator",
        default="",
        help="Operator id for Exp4 trials.csv",
    )
    args = parser.parse_args()
    if int(args.record) < 0:
        parser.error("--record N must be >= 0")
    if args.replay is not None and int(args.replay) < 0:
        parser.error("--replay EP must be >= 0")
    if args.infer and args.replay is not None:
        parser.error("--infer and --replay are mutually exclusive")
    if args.infer:
        if not args.server_address:
            parser.error("--infer requires --server-address")
        if not args.pretrained_path:
            parser.error("--infer requires --pretrained-path")

    paper_trial = None
    if args.paper_exp4:
        from pathlib import Path as _Path

        _libero = _Path(__file__).resolve().parent / "libero"
        if str(_libero) not in sys.path:
            sys.path.insert(0, str(_libero))
        from paper_exp4 import make_exp4_trial

        paper_trial = make_exp4_trial(
            project_root=PROJECT_ROOT,
            task=str(args.paper_task),
            interface=str(args.paper_interface),
            operator=str(args.paper_operator),
        )

    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=bool(args.synthetic),
        max_steps=args.max_steps,
        auto_loop=bool(args.auto),
        record_episodes=int(args.record),
        infer=bool(args.infer),
        replay_episode=None if args.replay is None else int(args.replay),
        policy_server_address=str(args.server_address),
        policy_pretrained_path=str(args.pretrained_path),
        policy_type=str(args.policy_type),
        policy_device=str(args.policy_device),
        policy_actions_per_chunk=int(args.actions_per_chunk),
        policy_chunk_size_threshold=float(args.chunk_size_threshold),
        policy_task=str(args.task),
        paper_trial=paper_trial,
    )


if __name__ == "__main__":
    main()
