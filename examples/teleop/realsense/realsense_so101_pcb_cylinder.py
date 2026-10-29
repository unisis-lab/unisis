"""RealSense UDP teleop for SO101 on the PCB board + scattered cubes scene.

Robot files live in ``assets/SO101`` (official SO-ARM100 MJCF/URDF).

SO101 reach is ~0.3 m, so the base sits on the table (same 90° yaw / -Y camera
as Franka PCB). Palm retarget matches Franka; Genesis IK drives the arm.
Viewer shows Franka-style red EE probe + yellow aim disc on surface hits.

Camera side must already be running:
    bash run_native_demo.sh   # in ego-human-demonstration

Then from Unisis root (CPU):
    uv run python examples/teleop/realsense/realsense_so101_pcb_cylinder.py
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import time
from dataclasses import replace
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
from unisis.teleop.devices.realsense.stream_franka import target_from_packet
from unisis.teleop.retarget.franka import (
    FrankaHandTarget,
    LockedWristRoll,
    RelativeFrankaPose,
    StableFrankaTarget,
    _matrix_from_quat_wxyz,
    apply_franka_vertical_offset,
    apply_palm_depth_forward,
    apply_palm_image_height,
    apply_palm_image_lateral,
    fold_angle_to_nearest,
    franka_teleop_calibration_for_mount,
    live_camera_points,
    orthonormal_basis_for_axis,
    palm_screen_roll_angle,
)

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from realsense_franka_genesis import (  # noqa: E402
    EE_APPROACH_PROBE_LENGTH_M,
    ROLL_RING_DRAW_PERIOD_S,
    SKELETON_DRAW_PERIOD_S,
    MeasuredSkeletonOverlay,
    _entity_link_pose,
    _synthetic_packet,
    franka_joint_indices,
)
from realsense_franka_pcb_cylinder import (  # noqa: E402
    PCB_ASSETS,
)

from unisis.utils.genesis_ee_probe_line import GenesisEEProbeLine
from unisis.utils.genesis_ee_roll_ring import GenesisEERollRing

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SO101_URDF = PROJECT_ROOT / "assets" / "SO101" / "so101_new_calib.urdf"
SO101_ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
SO101_GRIPPER_JOINT = "gripper"
SO101_EE_CANDIDATES = ("gripper_frame_link", "gripper_link", "moving_jaw_so101_v1_link")
SO101_EE_FALLBACK = "gripper_frame_link"
# Hover above the board, fingers toward the pegs (world +Y after 90° yaw).
# wrist_roll +90°: jaw open along world ±X so both pads face the front camera
# (URDF roll=0 opens front–back → one finger toward camera, one into the scene).
READY_ARM = np.array([0.0, -0.35, 0.55, 0.55, np.pi / 2.0], dtype=float)
# Official SO-101 new_calib rest (deg → rad): pan 0, lift −90, elbow +90;
# wrist_flex 70° (was ~37.82° LeRobot rest; tip a bit more down without folding into itself);
# wrist_roll +90° vs LeRobot's 0 so pads face +Y (see READY).
FOLDED_ARM = np.array(
    [0.0, -np.pi / 2.0, np.pi / 2.0, np.deg2rad(70.0), np.pi / 2.0],
    dtype=float,
)
REST_ARM = FOLDED_ARM  # alias: this is the standard rest, not a custom tuck
GRIPPER_CLOSED_RAD = -0.174533
GRIPPER_OPEN_RAD = 1.74533
# SPACE close target as jaw opening (m). 0 → fully shut. Contact is solver-side
# (GJK + stiff sol_params + PD); do not freeze/bias the command on touch.
DEFAULT_GRIP_CLOSE_WIDTH_M = 0.0
# PD close. Force used to be ±5 with kv=14, so the jaw crept at ~0.4 rad/s
# (several seconds to shut). Higher force, less damping: full close ~0.3 s.
GRIPPER_KP = 90.0
GRIPPER_KV = 6.0
GRIPPER_FORCE_LIM = 40.0
# Match shadow-hand teleop: Genesis clamps timeconst to >= 2*substep_dt.
CONTACT_TIMECONST = 0.008
# sol_params: timeconst, dampratio, dmin, dmax, width, mid, power
HARD_SOL_PARAMS = [CONTACT_TIMECONST, 0.8, 0.9, 0.95, 0.001, 0.5, 2.0]
# Per 30 Hz command tick. Full travel is ~1.9 rad, so 1.0 closes the
# command in about two ticks instead of crawling for ~0.4 s.
GRIPPER_JOINT_SLEW_RAD = 1.0
# Keyboard EE nudges (avoid WASD/QE — those drive the Genesis viewer camera).
KB_EE_STEP_M = 0.004
KB_WRIST_STEP_RAD = 0.05
KB_TELEOP_HELP = (
    "KEYBOARD EE: I/K ±Y  J/L ±X  U/O ±Z  ,/. wrist_roll  "
    "(plus X/V/Z/SPACE RealSense binds)"
)
# Genesis DefaultControlsPlugin shortcuts that steal teleop keys (above F11 in the help overlay).
_GENESIS_DEFAULT_VIEWER_KEYBINDS = (
    "record_video",
    "save_image",
    "reset_camera",
    "camera_rotation",
    "shadow",
    "face_normals",
    "vertex_normals",
    "world_frame",
    "link_frame",
    "wireframe",
    "camera_mode",
    "camera_frustum",
    "reload_shader",
)


def _strip_genesis_default_viewer_keybinds(viewer: Any) -> None:
    """Drop built-in viewer toggles so teleop keys (I/J/K/L/U/O/…) are not stolen."""
    remove = getattr(viewer, "remove_keybind", None)
    if not callable(remove):
        return
    removed: list[str] = []
    for name in _GENESIS_DEFAULT_VIEWER_KEYBINDS:
        try:
            remove(name)
            removed.append(name)
        except Exception:
            pass
    if removed:
        print(
            f"Disabled Genesis viewer shortcuts: {', '.join(removed)} (kept F11 fullscreen)",
            flush=True,
        )


# On-table, centered on peg X, short of the cluster in -Y. Same yaw as Franka PCB.
SO101_BASE_POS = np.array([0.40, -0.18, 0.87], dtype=float)
SO101_BASE_ROT = [0.7071068, 0.0, 0.0, 0.7071068]  # wxyz, +90° yaw → face +Y
SO101_BASE_YAW_RAD = float(np.deg2rad(90.0))
# Copy Franka PCB teleop anchors (relative to base), not a shrunk SO101-only pair.
SKELETON_ORIGIN = SO101_BASE_POS + np.array([0.0, 0.0, 0.40], dtype=float)
PALM_LOCK_ORIGIN = SO101_BASE_POS + np.array([0.0, 0.55, 0.42], dtype=float)
CAMERA_POS = (0.40, -1.6, 1.55)
CAMERA_LOOKAT = (0.40, 0.10, 0.95)
SIM_DT = 0.004
POLICY_PERIOD_S = 1.0 / 30.0
TELEOP_MAX_STEP_M = 0.08
# Reject Genesis IK branch flips: max |Δq| from seed per joint (rad).
IK_MAX_JOINT_DELTA_RAD = 0.55
# RealSense teleop from folded / USB-synced rest needs a looser gate or XYZ freezes
# (only grip + wrist_roll keep updating — see SIM2REAL cmd[0:4] stuck).
RS_IK_MAX_JOINT_DELTA_RAD = 1.5
# Max |Δq| per teleop tick (~30 Hz) so startup does not slam folded→stretch.
RS_JOINT_SLEW_RAD = 0.12
# Startup: drive real arm to sim rest (start_arm) before accepting hand teleop.
HOME_REAL_TO_SIM_SLEW_RAD = 0.06
HOME_REAL_TO_SIM_TIMEOUT_S = 5.0
HOME_REAL_TO_SIM_TOL_RAD = 0.08
FRANKA_OPEN_WIDTH_M = 0.080
RESET_KEY_NAME = "Z"
VERTICAL_ONLY_KEY_NAME = "V"
# SO101 wrist_roll joint limits (URDF). Sign matches palm twist → joint.
WRIST_ROLL_LOW = -2.74385
WRIST_ROLL_HIGH = 2.84121
WRIST_ROLL_SIGN = 1.0
# wrist_flex (pitch): palm tip down → flex up; palm tip up → flex down.
WRIST_FLEX_LOW = -1.50
WRIST_FLEX_HIGH = 1.65
WRIST_FLEX_AT_PALM_DOWN = 1.55
WRIST_FLEX_AT_PALM_UP = -1.20
WRIST_FLEX_SLEW_RAD = 0.22
# Green elbow_flex ← palm HEIGHT. Full joint span ≈ visual 0° (folded) … 180° (straight).
ELBOW_FLEX_LOW = -1.69
ELBOW_FLEX_HIGH = 1.69
ELBOW_AT_PALM_LOW = ELBOW_FLEX_HIGH  # palm low → ~0° look (folded)
ELBOW_AT_PALM_HIGH = ELBOW_FLEX_LOW  # palm high → ~180° look (straight)
# Orange shoulder_lift ← RealSense palm depth (metres).
# Close to camera → stretch forward; far from camera → fold backward hard.
# (Endpoints flipped: previous close/far assignment was inverted for the user.)
SHOULDER_LIFT_LOW = -1.74533
SHOULDER_LIFT_HIGH = 1.74533
LIFT_AT_DEPTH_CLOSE = SHOULDER_LIFT_HIGH  # +1.75 stretch forward
LIFT_AT_DEPTH_FAR = SHOULDER_LIFT_LOW  # −1.75 fold back
# Saturate forward early: RealSense close-range is often still ~0.35–0.50 m,
# so requiring depth≤0.22 never reached the +1.75 stretch limit.
LIFT_DEPTH_CLOSE_M = 0.48
LIFT_DEPTH_FAR_M = 0.78
LIFT_DEPTH_GAIN = 3.0
ORIENTATION_NAMES = ("down", "up", "left", "right", "forward")
# Same as Franka: native RealSense HUD listens here for orientation_locked.
ROBOT_OVERLAY_UDP_ADDRESS = ("127.0.0.1", 8766)
# Genesis X + RealSense X often both fire for one physical key; ignore the duplicate.
ORIENT_LOCK_DEBOUNCE_S = 0.35
# Slightly smaller than the old pegs; varied heights; denser around the board.
CUBE_RHO = 2700.0
CUBE_FRICTION = 0.55
CUBE_FOOTPRINT = 0.032  # xy size (m); smaller than old Ø≈0.053 cylinders
CUBE_TABLE_Z = 0.87  # board/table top; cube centers sit at z + height/2
# (x, y, height_m) — more blocks scattered in front of the SO101 mount.
CUBE_XY_H: tuple[tuple[float, float, float], ...] = (
    (0.22, -0.02, 0.035),
    (0.22, 0.06, 0.050),
    (0.22, 0.14, 0.028),
    (0.22, 0.22, 0.042),
    (0.30, -0.06, 0.045),
    (0.30, 0.02, 0.030),
    (0.30, 0.10, 0.055),
    (0.30, 0.18, 0.038),
    (0.30, 0.26, 0.048),
    (0.38, 0.00, 0.032),
    (0.38, 0.08, 0.060),
    (0.38, 0.16, 0.040),
    (0.38, 0.24, 0.052),
    (0.46, 0.04, 0.036),
    (0.46, 0.12, 0.044),
    (0.46, 0.20, 0.058),
    (0.18, 0.10, 0.025),
    (0.50, 0.08, 0.033),
    (0.50, 0.16, 0.047),
    (0.34, 0.30, 0.029),
)
# Viewer debug: IK target as Genesis-style RGB axes frame (not a magenta ball/line).
_IK_FRAME_AXIS_LENGTH = 0.08
_IK_FRAME_ORIGIN_SIZE = 0.006
_IK_FRAME_AXIS_RADIUS = 0.003

# Viewer look: milky-white printed shells + uniform black STS3215 servos.
SO101_SHELL_RGBA = (0.95, 0.94, 0.90, 1.0)
SO101_SERVO_RGBA = (0.06, 0.06, 0.06, 1.0)


def so101_debug_colored_urdf(source: Path = SO101_URDF) -> Path:
    """Rewrite SO101 materials: milky-white plastics, uniform black servos."""
    text = source.read_text(encoding="utf-8")
    mesh_root = (source.parent / "assets").resolve()
    text = text.replace('filename="assets/', f'filename="{mesh_root.as_posix()}/')

    sr, sg, sb, sa = SO101_SHELL_RGBA
    vr, vg, vb, va = SO101_SERVO_RGBA
    materials_block = (
        "  <!-- Materials -->\n"
        '  <material name="3d_printed">\n'
        f'    <color rgba="{sr:.3f} {sg:.3f} {sb:.3f} {sa:.1f}"/>\n'
        "  </material>\n"
        '  <material name="sts3215">\n'
        f'    <color rgba="{vr:.3f} {vg:.3f} {vb:.3f} {va:.1f}"/>\n'
        "  </material>\n\n"
    )
    text = re.sub(
        r"  <!-- Materials -->.*?  <!-- Link base -->",
        materials_block + "  <!-- Link base -->",
        text,
        count=1,
        flags=re.S,
    )

    out_dir = Path(__file__).resolve().parent / ".cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "so101_milky_shell_black_servo.urdf"
    out.write_text(text, encoding="utf-8")
    return out


def print_so101_link_color_legend() -> None:
    sr, sg, sb = (int(255 * c) for c in SO101_SHELL_RGBA[:3])
    vr, vg, vb = (int(255 * c) for c in SO101_SERVO_RGBA[:3])
    print(
        "SO101 look: milky-white 3d_printed shells + uniform black STS3215 servos "
        f"(shell RGB=({sr},{sg},{sb}), servo RGB=({vr},{vg},{vb}))",
        flush=True,
    )


def so101_calibration(
    base_xy: np.ndarray | list[float] | None = None,
    base_z: float | None = None,
):
    """Same Franka PCB mount teleop map; only shorten forward reach for the short arm.

    Pass the *actual* robot base (e.g. purple-die shifted XY) so palm image center
    lands on the arm midline — not the PCB default mount.
    """
    xy = (
        SO101_BASE_POS[:2].copy()
        if base_xy is None
        else np.asarray(base_xy, dtype=float).reshape(2).copy()
    )
    z = float(SO101_BASE_POS[2] if base_z is None else base_z)
    calibration = franka_teleop_calibration_for_mount(
        xy,
        z,
        float(SO101_BASE_YAW_RAD),
    )
    # Forward reach when palm is close to the camera = workspace_high[0].
    # 1.5× previous 0.38 m so close-hand teleop actually stretches out.
    forward_far_m = 0.38 * 1.5  # ← tune this ( metres, robot +X / world +Y )
    # Hand at frame bottom → base_z + reach_z_low_rel. Short arm needs nearer the board
    # than Franka (was +0.01 ≈ 0.88 m, still floated above props).
    z_low_rel = -0.02  # ← tune low EE height (world ≈ 0.85 m on this mount)
    return replace(
        calibration,
        workspace_low=np.array([0.05, -0.70, z_low_rel], dtype=float),
        workspace_high=np.array([forward_far_m, 0.70, 0.42], dtype=float),
        reach_z_low_rel=z_low_rel,
        reach_z_high_rel=0.42,
        max_reach_m=forward_far_m,
        position_scale=np.array([2.2, 1.8, 1.6], dtype=float),
    )


def _control_scalar(control: dict[str, Any], key: str, hand: str) -> float | None:
    value = control.get(key)
    if isinstance(value, dict):
        value = value.get(hand)
        if value is None and len(control.get(key) or {}) == 1:
            value = next(iter(control[key].values()))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _palm_across_from_control(control: dict[str, Any], hand: str) -> np.ndarray | None:
    raw = control.get("palm_across")
    if isinstance(raw, dict):
        value = raw.get(hand)
        if value is None and len(raw) == 1:
            value = next(iter(raw.values()))
    else:
        value = raw
    try:
        across = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if across.size < 2 or not np.all(
        np.isfinite(across[:3] if across.size >= 3 else across)
    ):
        return None
    return across


def wrist_roll_from_palm(
    packet: dict[str, Any],
    hand: str,
    target: FrankaHandTarget | None,
    last_roll: float,
) -> float:
    """Map human wrist twist onto SO101 ``wrist_roll`` (continuous, rate-friendly)."""
    control = packet.get("control", {})
    if not isinstance(control, dict):
        control = {}
    across = _palm_across_from_control(control, hand)
    angle = palm_screen_roll_angle(across)
    if angle is None and target is not None:
        # Fallback: tool +X angle about tool +Z (Franka palm frame).
        rotation = _matrix_from_quat_wxyz(target.rotation_wxyz)
        approach = rotation[:, 2]
        palm_x = rotation[:, 0]
        u, v, _ = orthonormal_basis_for_axis(approach)
        angle = float(np.arctan2(np.dot(palm_x, v), np.dot(palm_x, u)))
    if angle is None or not np.isfinite(angle):
        return float(last_roll)
    commanded = float(WRIST_ROLL_SIGN) * float(angle)
    commanded = fold_angle_to_nearest(commanded, last_roll, period=2.0 * np.pi)
    return float(np.clip(commanded, WRIST_ROLL_LOW, WRIST_ROLL_HIGH))


def wrist_flex_from_palm(
    packet: dict[str, Any],
    hand: str,
    calibration: Any,
    last_flex: float,
) -> float:
    """Map hand tip up/down onto SO101 ``wrist_flex`` (unlocked teleop only).

    Primary signal: wrist→middle-fingertip elevation in camera (+y up).
    Does **not** require X; caller must freeze the value while orientation is locked.
    """
    del calibration
    points = packet.get("hands", {}).get(hand)
    if points is None:
        return float(last_flex)
    try:
        pts = live_camera_points(np.asarray(points, dtype=float))
    except Exception:
        return float(last_flex)
    if pts.ndim != 2 or pts.shape[0] < 13 or pts.shape[1] < 3:
        return float(last_flex)
    if not np.all(np.isfinite(pts[[0, 12], :3])):
        return float(last_flex)
    # Wrist → middle fingertip: tips with the hand when user nods / flips.
    forward = pts[12, :3] - pts[0, :3]
    if float(np.linalg.norm(forward)) < 1e-6:
        return float(last_flex)
    # Camera packet: +y up, +z away. elev=+π/2 tip up, −π/2 tip down.
    elev = float(
        np.arctan2(
            float(forward[1]), max(float(np.hypot(forward[0], forward[2])), 1e-6)
        )
    )
    # Negated vs first palm-normal attempt (that felt inverted in teleop).
    t = float(
        np.clip((-elev + 0.5 * np.pi) / np.pi, 0.0, 1.0)
    )  # tip up → 0, tip down → 1
    # tip up → low/neg flex (tip up on SO101); tip down → high flex.
    want = (1.0 - t) * float(WRIST_FLEX_AT_PALM_UP) + t * float(WRIST_FLEX_AT_PALM_DOWN)
    want = float(np.clip(want, WRIST_FLEX_LOW, WRIST_FLEX_HIGH))
    step = float(WRIST_FLEX_SLEW_RAD)
    return float(last_flex + np.clip(want - float(last_flex), -step, step))


def mapped_target(
    packet: dict[str, Any],
    hand: str,
    pose: RelativeFrankaPose,
    calibration,
    *,
    roll_tracker: LockedWristRoll | None = None,
    dt: float | None = None,
) -> FrankaHandTarget | None:
    control = packet.get("control", {})
    if not isinstance(control, dict):
        control = {}
    raw = target_from_packet(
        packet, hand, calibration, roll_tracker=roll_tracker, dt=dt
    )
    mapped = pose.update(raw)
    mapped = apply_franka_vertical_offset(
        mapped, float(control.get("vertical_offset_m", 0.0) or 0.0), calibration
    )
    image_y = _control_scalar(control, "palm_image_y", hand)
    # Short arm: pull mid/low screen heights toward the table sooner than linear Franka map.
    if image_y is not None and np.isfinite(image_y):
        y = float(np.clip(image_y, 0.0, 1.0))
        image_y = 1.0 - (1.0 - y) ** 2.0
    mapped = apply_palm_image_height(mapped, image_y, calibration)
    mapped = apply_palm_image_lateral(
        mapped, _control_scalar(control, "palm_image_x", hand), calibration
    )
    try:
        reach_scale = float(control.get("reach_scale", 1.0))
    except (TypeError, ValueError):
        reach_scale = 1.0
    # Same depth policy as Franka PCB (close→extend). Do not invert here.
    return apply_palm_depth_forward(
        mapped,
        _control_scalar(control, "palm_depth_m", hand),
        calibration,
        reach_scale=reach_scale,
    )


def _packet_cardinal(control: dict[str, Any], hand: str) -> str | None:
    raw = control.get("finger_cardinal")
    if isinstance(raw, dict):
        value = raw.get(hand)
        if value is None and len(raw) == 1:
            value = next(iter(raw.values()))
    else:
        value = raw
    if value in ORIENTATION_NAMES:
        return str(value)
    return None


def _pin_target_xy(
    target: FrankaHandTarget | None, locked_xy: np.ndarray | None
) -> FrankaHandTarget | None:
    if target is None or locked_xy is None:
        return target
    position = np.asarray(target.position, dtype=float).copy()
    position[0] = float(locked_xy[0])
    position[1] = float(locked_xy[1])
    return FrankaHandTarget(
        position,
        np.asarray(target.rotation_wxyz, dtype=float).copy(),
        target.gripper_width,
        target.elbow_preference,
    )


def _entity_link_pos(entity: Any, link_name: str) -> np.ndarray | None:
    try:
        if hasattr(entity, "get_link_pose"):
            pos, _ = entity.get_link_pose(link_name)
            return np.asarray(pos, dtype=float).reshape(3)
    except Exception:
        pass
    return None


def gripper_joint_from_width(width_m: float) -> float:
    t = float(np.clip(width_m / FRANKA_OPEN_WIDTH_M, 0.0, 1.0))
    return float(GRIPPER_CLOSED_RAD + t * (GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD))


def gripper_width_from_hand_continuous(
    packet: dict[str, Any], hand: str
) -> float | None:
    """Thumb–index pinch → jaw. RealSense pinch rarely goes below ~0.5, so that is shut."""
    points = packet.get("hands", {}).get(hand) if isinstance(packet, dict) else None
    if points is None:
        return None
    try:
        hand_pts = np.asarray(points, dtype=float)
    except Exception:
        return None
    if hand_pts.ndim != 2 or hand_pts.shape[0] < 9 or hand_pts.shape[1] < 3:
        return None
    if not np.all(np.isfinite(hand_pts[[4, 5, 8, 17], :3])):
        return None
    palm = float(np.linalg.norm(hand_pts[5, :3] - hand_pts[17, :3]))
    if palm < 1e-6:
        return None
    pinch = float(np.linalg.norm(hand_pts[4, :3] - hand_pts[8, :3])) / palm
    # Camera pinch when "tight" is often ~0.45–0.60, not 0.2. Map that to shut.
    t = float(np.clip((pinch - 0.50) / (0.90 - 0.50), 0.0, 1.0))
    t = float(t * t)  # more closed in the mid range
    return float(t * FRANKA_OPEN_WIDTH_M)


def _harden_entity_contacts(entity: Any) -> None:
    """Stiff Genesis geom sol_params so PD close is resisted by the contact solver."""
    backend = getattr(entity, "_backend_entity", None)
    if backend is None:
        return
    params = list(HARD_SOL_PARAMS)
    for link in getattr(backend, "links", ()) or ():
        for geom in getattr(link, "geoms", ()) or ():
            setter = getattr(geom, "set_sol_params", None)
            if callable(setter):
                setter(params)


def _set_entity_friction(entity: Any, friction: float) -> None:
    backend = getattr(entity, "_backend_entity", None)
    if backend is None:
        return
    mu = float(friction)
    for link in getattr(backend, "links", ()) or ():
        for geom in getattr(link, "geoms", ()) or ():
            setter = getattr(geom, "set_friction", None)
            if callable(setter):
                setter(mu)


def add_so101_pcb_cylinder_scene(sim: Unisis) -> tuple[Any, list[Any]]:
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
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
    sim.add_entity(
        {
            "type": "mesh",
            "file": str(PCB_ASSETS / "board.glb"),
            "fixed": True,
            "decimate": False,
            "convexify": False,
            "group_by_material": True,
            "position": [0.0, 0.05, 0.87],
            "rotation": [1, 0, 0, 0],
        }
    )
    cubes: list[Any] = []
    colors = (
        (0.72, 0.55, 0.35),
        (0.45, 0.65, 0.75),
        (0.55, 0.70, 0.45),
        (0.75, 0.50, 0.55),
        (0.60, 0.60, 0.70),
    )
    for index, (x, y, height) in enumerate(CUBE_XY_H):
        h = float(height)
        fp = float(CUBE_FOOTPRINT)
        rgb = colors[index % len(colors)]
        cubes.append(
            sim.add_entity(
                {
                    "id": f"Cube_{index}",
                    "type": "box",
                    "size": [fp, fp, h],
                    "rho": CUBE_RHO,
                    "friction": CUBE_FRICTION,
                    "surface_color": list(rgb),
                    "position": [
                        float(x),
                        float(y),
                        float(CUBE_TABLE_Z) + 0.5 * h,
                    ],
                    "rotation": [1, 0, 0, 0],
                }
            )
        )
    robot = sim.add_entity(
        {
            "id": "SO101",
            "type": "urdf",
            "file": str(so101_debug_colored_urdf()),
            "position": SO101_BASE_POS.tolist(),
            "rotation": SO101_BASE_ROT,
            "use_fixed_base": True,
            "robot": True,
            "tags": ["robot", "so101"],
            "gravity_compensation": 1.0,
            "collision": True,
            # Keep gripper_frame_link: its +Z is the jaw approach; gripper_link +Z is flipped 180°.
            "merge_fixed_links": False,
            # Prefer the debug URDF materials over mesh-embedded black STS paints.
            "prioritize_urdf_material": True,
        }
    )
    return robot, cubes


def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = (q / n).tolist()
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _pose_to_T(pos: np.ndarray, quat_wxyz: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, 3] = np.asarray(pos, dtype=float).reshape(3)
    if quat_wxyz is not None:
        T[:3, :3] = _quat_wxyz_to_rotmat(quat_wxyz)
    return T


def _arm_from_ik_q(
    q_all: np.ndarray, arm_idx: list[int], motor_indices: list[int]
) -> np.ndarray | None:
    q_all = np.asarray(q_all, dtype=float).reshape(-1)
    if q_all.size >= max(motor_indices) + 1:
        return np.asarray([q_all[i] for i in arm_idx], dtype=float)
    if q_all.size >= 5:
        return np.asarray(q_all[:5], dtype=float)
    return None


def elbow_flex_from_palm_height(z_m: float, calibration) -> float:
    """Map palm height → green elbow over the full ~0°…180° joint span (linear)."""
    low, high = calibration.world_workspace_bounds()
    z0 = float(low[2])
    z1 = float(high[2])
    t = float(np.clip((float(z_m) - z0) / max(z1 - z0, 1e-6), 0.0, 1.0))
    elbow = (1.0 - t) * float(ELBOW_AT_PALM_LOW) + t * float(ELBOW_AT_PALM_HIGH)
    return float(np.clip(elbow, ELBOW_FLEX_LOW, ELBOW_FLEX_HIGH))


def shoulder_lift_from_palm_depth(depth_m: float | None) -> float:
    """Map RealSense palm depth → orange shoulder_lift.

    Smaller depth (hand nearer camera) → LIFT_AT_DEPTH_CLOSE (stretch forward).
    Larger depth (hand away) → LIFT_AT_DEPTH_FAR (fold backward hard).
    """
    if depth_m is None or not np.isfinite(depth_m) or depth_m <= 0.0:
        return 0.0
    span = max(float(LIFT_DEPTH_FAR_M) - float(LIFT_DEPTH_CLOSE_M), 1e-6)
    t = (float(depth_m) - float(LIFT_DEPTH_CLOSE_M)) / span
    t = float(np.clip(0.5 + (t - 0.5) * float(LIFT_DEPTH_GAIN), 0.0, 1.0))
    lift = (1.0 - t) * float(LIFT_AT_DEPTH_CLOSE) + t * float(LIFT_AT_DEPTH_FAR)
    return float(np.clip(lift, SHOULDER_LIFT_LOW, SHOULDER_LIFT_HIGH))


def _clamp_tcp_to_so101_workspace(pos: np.ndarray, calibration: Any) -> np.ndarray:
    """Keep Cartesian targets inside the SO101 mount AABB (stops out-of-reach IK thrash)."""
    out = np.asarray(pos, dtype=float).reshape(3).copy()
    low, high = calibration.world_workspace_bounds()
    out = np.minimum(np.maximum(out, low), high)
    # Soft radial clamp in robot XY (short arm; AABB alone still allows corners).
    rel = calibration.world_xy_to_robot(out[:2])
    reach = float(np.linalg.norm(rel))
    max_r = float(getattr(calibration, "max_reach_m", 0.55) or 0.55)
    if reach > max_r > 1e-6:
        rel = rel * (max_r / reach)
        out[:2] = calibration.robot_xy_to_world(rel)
    return out


def _so101_joint_from_palm_target(
    packet: dict[str, Any],
    hand: str,
    target: FrankaHandTarget,
    *,
    seed_arm: np.ndarray,
    wrist_roll: float,
    wrist_flex: float,
    calibration: Any,
    max_step_rad: float = 0.12,
) -> np.ndarray:
    """When Genesis IK fails: joint map that still follows the hand (rate-limited)."""
    control = packet.get("control", {})
    if not isinstance(control, dict):
        control = {}
    pos = np.asarray(target.position, dtype=float).reshape(3)
    seed = np.asarray(seed_arm, dtype=float).reshape(5)
    rel = calibration.world_xy_to_robot(pos[:2])
    fx = float(rel[0])
    fy = float(rel[1])
    want = np.array(
        [
            float(np.clip(np.arctan2(fy, max(fx, 0.08)), -1.6, 1.6)),
            shoulder_lift_from_palm_depth(
                _control_scalar(control, "palm_depth_m", hand)
            ),
            elbow_flex_from_palm_height(float(pos[2]), calibration),
            float(np.clip(wrist_flex, WRIST_FLEX_LOW, WRIST_FLEX_HIGH)),
            float(wrist_roll),
        ],
        dtype=float,
    )
    step = float(max_step_rad)
    delta = np.clip(want - seed, -step, step)
    delta[3] = float(
        np.clip(
            want[3] - seed[3], -float(WRIST_FLEX_SLEW_RAD), float(WRIST_FLEX_SLEW_RAD)
        )
    )
    delta[4] = float(np.clip(want[4] - seed[4], -0.35, 0.35))
    return seed + delta


def _rate_limit_arm(
    current: np.ndarray, desired: np.ndarray, *, max_step_rad: float = 0.12
) -> np.ndarray:
    """Prevent one-frame jumps (startup: real folded → IK stretch) that look frozen."""
    cur = np.asarray(current, dtype=float).reshape(5)
    des = np.asarray(desired, dtype=float).reshape(5)
    step = float(max_step_rad)
    return cur + np.clip(des - cur, -step, step)


def _slew_real_to_rest(
    *,
    sim2real: Any,
    robot: Any,
    motor_indices: list[int],
    from_arm: np.ndarray,
    from_grip: float,
    rest_arm: np.ndarray,
    rest_grip: float,
    joint_limits: Any,
    sim: Any,
    label: str,
) -> tuple[np.ndarray, float]:
    """Rate-limit real arm toward sim rest; hold sim at rest. Returns final (arm, grip).

    Timing must not depend on ``sim.step()``: after Viewer close / Ctrl+C, step
    fails instantly and a step-paced loop would finish in ms then disable torque
    before the physical arm moves.
    """
    home_cmd = np.asarray(from_arm, dtype=float).reshape(5).copy()
    home_grip = float(from_grip)
    target_arm = np.asarray(rest_arm, dtype=float).reshape(5).copy()
    target_grip = float(rest_grip)
    hz = float(getattr(sim2real, "hz", 30.0) or 30.0)
    period = 1.0 / max(hz, 1.0)
    print(
        f"SO101 {label}: from={np.round(home_cmd, 3).tolist()} "
        f"→ to={np.round(target_arm, 3).tolist()} "
        f"(slew≤{HOME_REAL_TO_SIM_SLEW_RAD} rad/tick @ {hz:.0f}Hz, "
        f"timeout={HOME_REAL_TO_SIM_TIMEOUT_S:.0f}s)",
        flush=True,
    )
    home_t0 = time.monotonic()
    while True:
        tick_t0 = time.monotonic()
        home_cmd = _rate_limit_arm(
            home_cmd,
            target_arm,
            max_step_rad=float(HOME_REAL_TO_SIM_SLEW_RAD),
        )
        g_delta = float(target_grip - home_grip)
        home_grip = float(
            home_grip
            + float(
                np.clip(
                    g_delta,
                    -float(HOME_REAL_TO_SIM_SLEW_RAD),
                    float(HOME_REAL_TO_SIM_SLEW_RAD),
                )
            )
        )
        if joint_limits is not None:
            home_cmd, home_grip = joint_limits.clamp_sim_q(
                home_cmd,
                home_grip,
                closed_rad=float(GRIPPER_CLOSED_RAD),
                open_rad=float(GRIPPER_OPEN_RAD),
            )
        rest_cmd = target_arm.tolist() + [target_grip]
        try:
            robot.set_dofs_position(rest_cmd, motor_indices)
            robot.control_joint_positions(rest_cmd, joint_indices=motor_indices)
        except Exception:
            pass
        sim2real.maybe_send(home_cmd, home_grip, now_mono=time.monotonic(), force=True)
        try:
            sim.step()
        except Exception:
            pass
        # Wall-clock pace so Feetech can actually track when viewer is dead.
        remain = period - (time.monotonic() - tick_t0)
        if remain > 0.0:
            time.sleep(remain)
        err = float(np.max(np.abs(home_cmd - target_arm)))
        if err <= float(HOME_REAL_TO_SIM_TOL_RAD) and abs(
            home_grip - target_grip
        ) <= float(HOME_REAL_TO_SIM_TOL_RAD):
            print(f"SO101 {label} done (err={err:.3f} rad); holding…", flush=True)
            break
        if time.monotonic() - home_t0 >= float(HOME_REAL_TO_SIM_TIMEOUT_S):
            print(
                f"SO101 {label} timeout (err={err:.3f} rad); holding…",
                flush=True,
            )
            break
    # Hold final goal briefly so motors settle before disconnect/disable.
    hold_t0 = time.monotonic()
    while time.monotonic() - hold_t0 < 0.6:
        tick_t0 = time.monotonic()
        sim2real.maybe_send(
            target_arm, target_grip, now_mono=time.monotonic(), force=True
        )
        remain = period - (time.monotonic() - tick_t0)
        if remain > 0.0:
            time.sleep(remain)
    return target_arm.copy(), target_grip


def _publish_so101_overlay(
    sender: socket.socket,
    *,
    orientation_locked: bool,
    orientation_cardinal: str | None,
    tcp_position: np.ndarray | None = None,
) -> None:
    """Mirror Franka: push lock state so the RealSense HUD stays in sync."""
    payload: dict[str, Any] = {
        "source": "unisis-so101-genesis",
        "timestamp_ms": int(time.monotonic() * 1000),
        "orientation_locked": bool(orientation_locked),
        "orientation_cardinal": str(orientation_cardinal or ""),
    }
    if tcp_position is not None:
        pos = np.asarray(tcp_position, dtype=float).reshape(-1)
        if pos.size >= 3 and np.all(np.isfinite(pos[:3])):
            payload["tcp_position"] = pos[:3].tolist()
    try:
        sender.sendto(
            json.dumps(payload, separators=(",", ":")).encode(),
            ROBOT_OVERLAY_UDP_ADDRESS,
        )
    except OSError:
        pass


def _solve_ik(
    entity: Any,
    ee_link: str,
    target: FrankaHandTarget,
    arm_idx: list[int],
    motor_indices: list[int],
    *,
    seed_arm: np.ndarray | None = None,
    wrist_roll: float | None = None,
    apply_wrist_roll: bool = False,
    wrist_flex: float | None = None,
    apply_wrist_flex: bool = False,
    allow_pos_only_fallback: bool = True,
    pos_only: bool = False,
    max_joint_delta_rad: float = IK_MAX_JOINT_DELTA_RAD,
) -> np.ndarray | None:
    """EE IK; optional locked ``wrist_flex`` / ``wrist_roll`` (excluded from free DOFs).

    Rejects solutions that jump too far from ``seed_arm`` (Genesis IK can flip
    between valid branches on tiny EE nudges).
    """
    pos = np.asarray(target.position, dtype=float).reshape(3)
    quat = np.asarray(target.rotation_wxyz, dtype=float).reshape(4).tolist()
    seed = (
        None
        if seed_arm is None
        else np.asarray(seed_arm, dtype=float).reshape(-1).copy()
    )
    if seed is not None and seed.size >= 5:
        if apply_wrist_flex and wrist_flex is not None:
            seed[3] = float(wrist_flex)
        if apply_wrist_roll and wrist_roll is not None:
            seed[4] = float(wrist_roll)
    init_qpos = None
    if seed is not None and seed.size >= 5:
        try:
            full = np.asarray(entity.get_dof_positions(None), dtype=float).reshape(-1)
            if full.size > 0 and np.all(np.isfinite(full)):
                init_qpos = full.copy()
                for local_i, dof_i in enumerate(arm_idx):
                    if local_i < 5 and dof_i < len(init_qpos):
                        init_qpos[dof_i] = float(seed[local_i])
        except Exception:
            init_qpos = None

    def _near_seed(arm_cand: np.ndarray) -> bool:
        if seed is None or seed.size < 5:
            return True
        delta = np.abs(np.asarray(arm_cand[:5], dtype=float) - seed[:5])
        if apply_wrist_flex:
            delta[3] = 0.0
        if apply_wrist_roll:
            delta[4] = 0.0
        return bool(np.all(delta <= float(max_joint_delta_rad)))

    free_dofs = list(arm_idx)
    # Lock wrist_flex out of IK so palm pitch cannot fight the Cartesian solve.
    # wrist_roll stays in the free set and is overwritten after IK (same as before
    # palm-flex) — excluding it broke locked-X twist following.
    if apply_wrist_flex and wrist_flex is not None and len(free_dofs) >= 4:
        free_dofs = [d for i, d in enumerate(free_dofs) if i != 3]

    arm: np.ndarray | None = None
    # Prefer position+orientation. Position-only fallback often lands on another
    # IK branch and looks like a sudden twist — keep it optional and seed-gated.
    # pos_only=True: never try quat first (auto-pick transit must not sky-hook).
    if pos_only:
        modes = (False,)
    elif allow_pos_only_fallback:
        modes = (True, False)
    else:
        modes = (True,)
    for use_quat in modes:
        try:
            kwargs: dict[str, Any] = {"dofs_idx_local": list(free_dofs)}
            if init_qpos is not None:
                kwargs["init_qpos"] = init_qpos
            result = entity.inverse_kinematics(
                pos.tolist(), ee_link, quat if use_quat else None, **kwargs
            )
            cand = _arm_from_ik_q(
                np.asarray(result[0], dtype=float), arm_idx, motor_indices
            )
            if cand is None or not np.all(np.isfinite(cand)):
                continue
            if apply_wrist_flex and wrist_flex is not None and cand.size >= 4:
                cand = np.asarray(cand, dtype=float).copy()
                cand[3] = float(wrist_flex)
            if apply_wrist_roll and wrist_roll is not None and cand.size >= 5:
                cand = np.asarray(cand, dtype=float).copy()
                cand[4] = float(wrist_roll)
            if not _near_seed(cand):
                continue
            arm = cand
            break
        except Exception:
            arm = None
    if arm is None:
        return None
    arm = np.asarray(arm, dtype=float).copy()
    if apply_wrist_flex and wrist_flex is not None and arm.size >= 4:
        arm[3] = float(wrist_flex)
    if apply_wrist_roll and wrist_roll is not None and arm.size >= 5:
        arm[4] = float(wrist_roll)
        if seed is not None and seed.size >= 5:
            # Wrist override alone is fine; keep other joints if somehow drifted.
            if not _near_seed(arm):
                arm[:3] = seed[:3]
                if not apply_wrist_flex:
                    arm[3] = seed[3]
                else:
                    arm[3] = float(wrist_flex)
                arm[4] = float(wrist_roll)
    return arm


def run(
    port: int,
    hand: str,
    *,
    show_viewer: bool = True,
    synthetic: bool = False,
    max_steps: int = 0,
    scene_builder=None,
    initial_arm: np.ndarray | None = None,
    enable_keyboard_ee: bool = False,
    grip_close_width_m: float = DEFAULT_GRIP_CLOSE_WIDTH_M,
    enable_unity_sync: bool = False,
    after_create_scene: Any = None,
    teleop_extension: Any = None,
    recording_spec: Any = None,
    recording_camera_handles: dict[str, str] | None = None,
    record_max_success_episodes: int = 0,
    paper_trial: Any | None = None,
) -> None:
    if not SO101_URDF.is_file():
        raise FileNotFoundError(f"SO101 URDF missing: {SO101_URDF}")

    build_scene = scene_builder or add_so101_pcb_cylinder_scene
    start_arm = np.asarray(
        initial_arm if initial_arm is not None else READY_ARM, dtype=float
    ).reshape(5)
    close_width_m = float(max(0.0, grip_close_width_m))
    close_grip_rad = gripper_joint_from_width(close_width_m)
    # service=None disables Unity; omit service to load host/port from unisis config.
    if enable_unity_sync:
        sim = Unisis(backend="genesis", device=Device.CPU)
    else:
        sim = Unisis(backend="genesis", service=None, device=Device.CPU)
    sim.initialize()
    robot, props = build_scene(sim)
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=CAMERA_POS,
            camera_lookat=CAMERA_LOOKAT,
            camera_fov=45,
            max_FPS=60,
            res=(1280, 720),
            enable_viewer_gui=False,
            enable_help_text=False,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81), substeps=4),
        rigid_options=RigidOptionsConfig(
            iterations=150,
            ls_iterations=150,
            noslip_iterations=10,
            constraint_timeconst=CONTACT_TIMECONST,
            enable_collision=True,
            enable_joint_limit=True,
            enable_multi_contact=True,
            use_gjk_collision=True,
        ),
        show_viewer=show_viewer,
        enable_unity_sync=bool(enable_unity_sync),
    )
    if after_create_scene is not None:
        after_create_scene(sim, robot)
    sim.build_scene(sync_entity_pose=True)

    joint_names = SO101_ARM_JOINTS + (SO101_GRIPPER_JOINT,)
    motor_indices = franka_joint_indices(robot, joint_names)
    if len(motor_indices) != 6:
        raise RuntimeError(
            f"SO101 joints not found: want {joint_names}, got indices={motor_indices} "
            f"from {getattr(robot, 'get_joint_names', lambda: [])()}"
        )
    ee_link = robot.resolve_preferred_link_name(SO101_EE_CANDIDATES, SO101_EE_FALLBACK)
    arm_idx = motor_indices[:5]
    grip_dof_i = int(motor_indices[5]) if len(motor_indices) > 5 else -1

    def _read_sim_arm_grip() -> tuple[np.ndarray, float]:
        """Measured sim joint q after physics — sole source for sim→real."""
        try:
            full = np.asarray(robot.get_dof_positions(None), dtype=float).reshape(-1)
        except Exception:
            return np.asarray(last_arm, dtype=float).reshape(5).copy(), float(last_grip)
        arm = _arm_from_ik_q(full, arm_idx, motor_indices)
        if arm is None:
            arm = np.asarray(last_arm, dtype=float).reshape(5).copy()
        grip = float(last_grip)
        if grip_dof_i >= 0 and grip_dof_i < full.size:
            grip = float(full[grip_dof_i])
        return np.asarray(arm, dtype=float).reshape(5).copy(), grip

    ready = start_arm.tolist() + [gripper_joint_from_width(FRANKA_OPEN_WIDTH_M)]
    robot.set_dofs_position(ready, motor_indices)
    robot.set_joint_gains(
        [1200.0] * 5 + [float(GRIPPER_KP)],
        [80.0] * 5 + [float(GRIPPER_KV)],
        motor_indices,
    )
    try:
        robot.set_joint_force_range(
            [-80.0] * 5 + [-float(GRIPPER_FORCE_LIM)],
            [80.0] * 5 + [float(GRIPPER_FORCE_LIM)],
            motor_indices,
        )
    except Exception as exc:
        print(f"SO101 gripper force_range unavailable: {exc}", flush=True)
    robot.control_joint_positions(ready, joint_indices=motor_indices)
    _harden_entity_contacts(robot)
    _set_entity_friction(robot, 1.2)
    for prop in props or []:
        if prop is None:
            continue
        _set_entity_friction(prop, 1.2)
    print(
        f"SO101 gripper: PD close_width={close_width_m * 1000:.1f}mm "
        f"kp={GRIPPER_KP} force±{GRIPPER_FORCE_LIM}; "
        "GJK+stiff sol_params (no contact freeze)",
        flush=True,
    )

    remote_state = None
    try:
        from unisis.teleop.devices.so101_remote import So101RemoteStateClient

        remote_state = So101RemoteStateClient.from_env(
            closed_rad=float(GRIPPER_CLOSED_RAD),
            open_rad=float(GRIPPER_OPEN_RAD),
        )
    except Exception as exc:
        print(f"SO101 remote state client unavailable: {exc}", flush=True)
        remote_state = None
    if remote_state is not None:
        remote_state.start()
        try:
            remote_state.poll_once()
        except Exception as exc:
            print(f"SO101 remote follow: initial poll failed ({exc})", flush=True)
        print(
            f"SO101 remote follow: {remote_state.base_url} "
            f"(robot_id={remote_state.robot_id}, hz={remote_state.hz}, "
            f"status={remote_state.latest_status()})",
            flush=True,
        )

    sim2real = None
    sim2real_fail: str | None = None
    joint_limits = None
    try:
        from unisis.teleop.devices.so101_remote import (
            So101LocalFeetechDriver,
            So101Sim2RealDriver,
        )

        # USB follower (SO101_LOCAL_PORT) takes priority over HTTP sim2real.
        sim2real = So101LocalFeetechDriver.from_env(
            closed_rad=float(GRIPPER_CLOSED_RAD),
            open_rad=float(GRIPPER_OPEN_RAD),
        )
        if sim2real is None:
            sim2real = So101Sim2RealDriver.from_env(
                closed_rad=float(GRIPPER_CLOSED_RAD),
                open_rad=float(GRIPPER_OPEN_RAD),
            )
    except Exception as exc:
        print(f"SO101 sim2real/local client unavailable: {exc}", flush=True)
        sim2real = None

    # Scene builders (purple-die) may shift the base; teleop must follow that pose
    # or palm center maps ~30 cm to the robot's right (PCB default x=0.40).
    try:
        teleop_base = np.asarray(robot.get_pos(), dtype=float).reshape(3).copy()
    except Exception:
        teleop_base = SO101_BASE_POS.copy()
    if not np.all(np.isfinite(teleop_base)):
        teleop_base = SO101_BASE_POS.copy()
    skeleton_origin = teleop_base + np.array([0.0, 0.0, 0.40], dtype=float)
    palm_lock_origin = teleop_base + np.array([0.0, 0.55, 0.42], dtype=float)
    calibration = so101_calibration(teleop_base[:2], float(teleop_base[2]))
    print(
        f"SO101 teleop base xy=({teleop_base[0]:.3f}, {teleop_base[1]:.3f}) "
        f"z={teleop_base[2]:.3f} (palm x=0.5 → robot midline)",
        flush=True,
    )
    pose = RelativeFrankaPose(
        world_anchor=skeleton_origin.copy(),
        calibration=calibration,
        absolute=True,
    )
    stabilizer = StableFrankaTarget(max_step_m=TELEOP_MAX_STEP_M)
    wrist_roll_tracker = LockedWristRoll()
    orientation_locked = [False]
    locked_cardinal = ["down"]
    last_live_cardinal = ["down"]
    vertical_only_held = [False]
    vertical_only_xy: list[np.ndarray | None] = [None]
    reset_requested = [False]
    space_gripper_held = [False]
    last_lock_seq = [-1]
    lock_seq_origin = [0]
    last_lock_toggle_t = [0.0]
    last_tracking_mode = "shoulder"
    overlay_sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    last_arm = start_arm.copy()
    last_wrist_roll = float(start_arm[4])
    last_wrist_flex = float(start_arm[3])
    last_grip = gripper_joint_from_width(FRANKA_OPEN_WIDTH_M)
    last_target: FrankaHandTarget | None = None
    last_target_time = 0.0
    last_policy_time = 0.0
    last_packet_time = 0.0
    last_local_command_t = [0.0]
    last_status = time.monotonic()
    last_skeleton_time = 0.0
    ik_fail_count = 0
    step = 0
    # Body-record follow-gate: detect True→False so we reseed instead of leaping.
    was_auto_driving = [False]

    if sim2real is not None:
        # Cache limits only — do NOT pull sim to real pose (we will home real→sim rest).
        pre_limits = sim2real.refresh_limits()
        if pre_limits is not None:
            joint_limits = pre_limits
            print(
                f"SO101 joint limits (from /state): {pre_limits.summary()}", flush=True
            )
        print(
            f"SO101 sim2real pending enable at loop start: {sim2real.client.url} "
            f"(arm={sim2real.arm}, hz={sim2real.hz}); "
            f"sim stays at rest {np.round(start_arm, 3).tolist()}",
            flush=True,
        )
    elif remote_state is not None:
        # No sim2real URL: still try to read limits from the follow host.
        try:
            from unisis.teleop.devices.so101_remote import fetch_joint_limits

            joint_limits = fetch_joint_limits(remote_state.base_url)
            if joint_limits is not None:
                print(
                    f"SO101 joint limits (from follow /state): {joint_limits.summary()}",
                    flush=True,
                )
        except Exception as exc:
            print(f"SO101 joint limits unavailable: {exc}", flush=True)
    scene = sim.get_scene()
    # Orange measured-hand skeleton overlay — off (clutters teleop view).
    skeleton = None
    ee_probe_line = None
    roll_ring = None
    if show_viewer and scene is not None:
        ee_probe_line = GenesisEEProbeLine(
            scene,
            robot,
            ee_link,
            mode="tool_z",
            max_length=EE_APPROACH_PROBE_LENGTH_M,
            radius=0.0025,
            show_surface_marker=True,
        )
        if not ee_probe_line.enabled:
            ee_probe_line = None
        roll_ring = GenesisEERollRing(scene)
        if not roll_ring.enabled:
            roll_ring = None
        if ee_probe_line is not None:
            print(
                "EE aids: red probe + yellow aim disc (Franka-style); "
                "roll ring when orientation locked",
                flush=True,
            )
    _pose_debug_nodes: list[Any] = []
    _ik_frame_node: list[Any | None] = [None]
    last_roll_ring_time = 0.0

    def _clear_pose_debug() -> None:
        if scene is None:
            return
        for node in _pose_debug_nodes:
            try:
                scene.clear_debug_object(node)
            except Exception:
                pass
        _pose_debug_nodes.clear()
        if _ik_frame_node[0] is not None:
            try:
                scene.clear_debug_object(_ik_frame_node[0])
            except Exception:
                pass
            _ik_frame_node[0] = None

    def _draw_mapped_vs_ee(
        target_pos: np.ndarray | None,
        target_quat: np.ndarray | None = None,
    ) -> None:
        """IK target = Genesis official-style RGB coordinate frame (clear, low occlusion)."""
        if scene is None or target_pos is None:
            return
        if not hasattr(scene, "draw_debug_frame"):
            return
        T = _pose_to_T(target_pos, target_quat)
        node = _ik_frame_node[0]
        if node is None:
            try:
                node = scene.draw_debug_frame(
                    T,
                    axis_length=_IK_FRAME_AXIS_LENGTH,
                    origin_size=_IK_FRAME_ORIGIN_SIZE,
                    axis_radius=_IK_FRAME_AXIS_RADIUS,
                )
            except Exception:
                return
            _ik_frame_node[0] = node
            return
        # Apply all control targets together before stepping.
        try:
            ctx = getattr(getattr(scene, "visualizer", None), "context", None)
            if ctx is not None and hasattr(ctx, "update_debug_objects"):
                ctx.update_debug_objects((node,), (T,))
                return
        except Exception:
            pass
        try:
            scene.clear_debug_object(node)
        except Exception:
            pass
        _ik_frame_node[0] = None
        try:
            _ik_frame_node[0] = scene.draw_debug_frame(
                T,
                axis_length=_IK_FRAME_AXIS_LENGTH,
                origin_size=_IK_FRAME_ORIGIN_SIZE,
                axis_radius=_IK_FRAME_AXIS_RADIUS,
            )
        except Exception:
            _ik_frame_node[0] = None

    def _set_orientation_lock(want_locked: bool, *, force: bool = False) -> None:
        """Authoritative lock set (not edge-toggle). Debounced against dual X delivery."""
        if want_locked == orientation_locked[0]:
            return
        now = time.monotonic()
        if not force and (now - last_lock_toggle_t[0]) < ORIENT_LOCK_DEBOUNCE_S:
            print(
                f"ORIENT toggle ignored (debounce {ORIENT_LOCK_DEBOUNCE_S:.2f}s)",
                flush=True,
            )
            return
        last_lock_toggle_t[0] = now
        orientation_locked[0] = bool(want_locked)
        wrist_roll_tracker.release()
        if orientation_locked[0]:
            locked_cardinal[0] = last_live_cardinal[0]
            print(
                f"ORIENT LOCKED: {locked_cardinal[0]} — wrist roll only (X to unlock)",
                flush=True,
            )
        else:
            print("ORIENT UNLOCKED: approach follows palm", flush=True)
        _publish_overlay_step()

    def _toggle_orientation_lock() -> None:
        _set_orientation_lock(not orientation_locked[0])

    def _vertical_only_press() -> None:
        nonlocal last_target
        vertical_only_held[0] = True
        source = last_target
        if source is None:
            pos = _entity_link_pos(robot, ee_link)
            if pos is None:
                vertical_only_xy[0] = None
                print("VERTICAL_ONLY ON: waiting for EE pose", flush=True)
                return
            vertical_only_xy[0] = pos[:2].copy()
        else:
            vertical_only_xy[0] = np.asarray(source.position[:2], dtype=float).copy()
        print(
            f"VERTICAL_ONLY ON: XY locked at {np.round(vertical_only_xy[0], 3).tolist()} (Z free)",
            flush=True,
        )

    def _vertical_only_release() -> None:
        vertical_only_held[0] = False
        vertical_only_xy[0] = None
        print("VERTICAL_ONLY OFF: XY follows hand again", flush=True)

    def _apply_reset() -> None:
        nonlocal pose, stabilizer, last_arm, last_wrist_roll, last_wrist_flex
        nonlocal last_grip, last_target
        nonlocal last_tracking_mode, ik_fail_count
        sim.reset_scene()
        robot.set_dofs_position(ready, motor_indices)
        robot.control_joint_positions(ready, joint_indices=motor_indices)
        pose = RelativeFrankaPose(
            world_anchor=skeleton_origin.copy(),
            calibration=calibration,
            absolute=True,
        )
        stabilizer = StableFrankaTarget(max_step_m=TELEOP_MAX_STEP_M)
        wrist_roll_tracker.release()
        orientation_locked[0] = False
        locked_cardinal[0] = "down"
        last_lock_seq[0] = -1
        last_lock_toggle_t[0] = 0.0
        vertical_only_held[0] = False
        vertical_only_xy[0] = None
        space_gripper_held[0] = False
        last_arm = start_arm.copy()
        last_wrist_roll = float(start_arm[4])
        last_wrist_flex = float(start_arm[3])
        last_grip = gripper_joint_from_width(FRANKA_OPEN_WIDTH_M)
        last_target = None
        last_tracking_mode = "shoulder"
        ik_fail_count = 0
        if skeleton is not None:
            skeleton.reset_palm_reference()
        _clear_pose_debug()
        print("SCENE_RESET: SO101 rest pose; ORIENT UNLOCKED", flush=True)
        if teleop_extension is not None and hasattr(teleop_extension, "on_scene_reset"):
            teleop_extension.on_scene_reset()
        _publish_overlay_step()

    def _publish_overlay_step() -> None:
        tcp = None
        if last_target is not None:
            tcp = np.asarray(last_target.position, dtype=float)
        else:
            tcp = _entity_link_pos(robot, ee_link)
        _publish_so101_overlay(
            overlay_sender,
            orientation_locked=orientation_locked[0],
            orientation_cardinal=(
                locked_cardinal[0] if orientation_locked[0] else last_live_cardinal[0]
            ),
            tcp_position=tcp,
        )

    def _kb_apply_target(
        pos: np.ndarray,
        quat: np.ndarray,
        *,
        grip_width: float,
        apply_wrist_roll: bool = False,
    ) -> None:
        nonlocal last_arm, last_wrist_roll, last_target, last_grip, last_target_time
        nonlocal last_policy_time, ik_fail_count
        if space_gripper_held[0]:
            grip_width = close_width_m
        target = FrankaHandTarget(
            np.asarray(pos, dtype=float).reshape(3),
            np.asarray(quat, dtype=float).reshape(4),
            float(grip_width),
            None,
        )
        arm = _solve_ik(
            robot,
            ee_link,
            target,
            arm_idx,
            motor_indices,
            seed_arm=last_arm,
            wrist_roll=last_wrist_roll,
            apply_wrist_roll=bool(apply_wrist_roll),
        )
        if arm is not None and np.all(np.isfinite(arm)):
            last_arm = arm
            if not apply_wrist_roll:
                last_wrist_roll = float(arm[4])
            last_target = target
            last_grip = gripper_joint_from_width(float(grip_width))
            ik_fail_count = 0
            now = time.monotonic()
            last_target_time = now
            last_policy_time = now
            last_local_command_t[0] = now
            _draw_mapped_vs_ee(last_target.position, last_target.rotation_wxyz)
        else:
            ik_fail_count += 1
            if ik_fail_count == 1 or ik_fail_count % 20 == 0:
                print(
                    f"KEYBOARD EE: IK fail x{ik_fail_count} "
                    f"pos={np.round(np.asarray(pos, dtype=float).reshape(3), 3).tolist()}",
                    flush=True,
                )

    def _auto_apply_target(
        pos: np.ndarray,
        quat: np.ndarray,
        *,
        grip_width: float,
        apply_wrist_roll: bool = False,
        require_orientation: bool = True,
        pos_only: bool = False,
        max_joint_delta_rad: float | None = None,
        wrist_roll: float | None = None,
    ) -> bool:
        """Auto pick-place IK.

        Transit must use ``pos_only=True`` (never try down-quat first — that
        sky-hooks the arm). ``wrist_roll`` pins the roll joint (gripper yaw
        when pointing down); position IK barely depends on it.
        """
        nonlocal last_arm, last_wrist_roll, last_target, last_grip, last_target_time
        nonlocal last_policy_time, ik_fail_count
        if space_gripper_held[0]:
            grip_width = close_width_m
        if wrist_roll is not None:
            last_wrist_roll = float(
                np.clip(float(wrist_roll), WRIST_ROLL_LOW, WRIST_ROLL_HIGH)
            )
            apply_wrist_roll = True
        target = FrankaHandTarget(
            np.asarray(pos, dtype=float).reshape(3),
            np.asarray(quat, dtype=float).reshape(4),
            float(grip_width),
            None,
        )
        if max_joint_delta_rad is None:
            if pos_only:
                max_joint_delta_rad = 1.2
            elif require_orientation:
                max_joint_delta_rad = 0.55
            else:
                max_joint_delta_rad = 0.8
        arm = _solve_ik(
            robot,
            ee_link,
            target,
            arm_idx,
            motor_indices,
            seed_arm=last_arm,
            wrist_roll=last_wrist_roll,
            apply_wrist_roll=bool(apply_wrist_roll),
            allow_pos_only_fallback=not bool(require_orientation),
            pos_only=bool(pos_only) or not bool(require_orientation),
            max_joint_delta_rad=float(max_joint_delta_rad),
        )
        if arm is not None and np.all(np.isfinite(arm)):
            last_arm = arm
            if not apply_wrist_roll:
                last_wrist_roll = float(arm[4])
            last_target = target
            last_grip = gripper_joint_from_width(float(grip_width))
            ik_fail_count = 0
            now = time.monotonic()
            last_target_time = now
            last_policy_time = now
            last_local_command_t[0] = now
            _draw_mapped_vs_ee(last_target.position, last_target.rotation_wxyz)
            return True
        ik_fail_count += 1
        return False

    def _auto_nudge_wrist_flex(target_rad: float, *, step: float = 0.08) -> None:
        """Joint-space assist so jaws tip down when full 6-DoF IK is stiff."""
        nonlocal last_arm, last_target_time, last_policy_time
        cur = float(np.asarray(last_arm, dtype=float).reshape(5)[3])
        delta = float(np.clip(float(target_rad) - cur, -float(step), float(step)))
        if abs(delta) < 1e-4:
            return
        last_arm = np.asarray(last_arm, dtype=float).reshape(5).copy()
        last_arm[3] = cur + delta
        now = time.monotonic()
        last_local_command_t[0] = now
        last_target_time = now
        last_policy_time = now

    def _kb_nudge_ee(dxyz: tuple[float, float, float]) -> None:
        if last_target is not None:
            pos = np.asarray(last_target.position, dtype=float).copy()
            quat = np.asarray(last_target.rotation_wxyz, dtype=float).copy()
            grip = float(last_target.gripper_width)
        else:
            pose_ee = _entity_link_pose(robot, ee_link)
            if pose_ee[0] is None or pose_ee[1] is None:
                print("KEYBOARD EE: no EE pose yet", flush=True)
                return
            pos = np.asarray(pose_ee[0], dtype=float).reshape(3)
            quat = np.asarray(pose_ee[1], dtype=float).reshape(4)
            grip = close_width_m if space_gripper_held[0] else FRANKA_OPEN_WIDTH_M
        if space_gripper_held[0]:
            grip = close_width_m
        pos = pos + np.asarray(dxyz, dtype=float).reshape(3)
        _kb_apply_target(pos, quat, grip_width=grip, apply_wrist_roll=False)

    def _kb_nudge_wrist(delta_rad: float) -> None:
        nonlocal last_wrist_roll, last_arm, last_target_time, last_policy_time
        last_wrist_roll = float(
            np.clip(last_wrist_roll + float(delta_rad), WRIST_ROLL_LOW, WRIST_ROLL_HIGH)
        )
        now = time.monotonic()
        last_local_command_t[0] = now
        # Wrist roll is a direct joint; avoid a full 6-DoF IK that can branch-flip.
        last_arm = np.asarray(last_arm, dtype=float).reshape(5).copy()
        last_arm[4] = last_wrist_roll
        last_target_time = now
        last_policy_time = now

    def _space_close() -> None:
        nonlocal last_grip, last_target
        space_gripper_held[0] = True
        last_grip = float(close_grip_rad)
        last_local_command_t[0] = time.monotonic()
        if last_target is not None:
            last_target = FrankaHandTarget(
                np.asarray(last_target.position, dtype=float).copy(),
                np.asarray(last_target.rotation_wxyz, dtype=float).copy(),
                float(close_width_m),
                last_target.elbow_preference,
            )
        print(
            f"SPACE_GRIPPER: close (width={close_width_m * 1000:.1f}mm)",
            flush=True,
        )

    def _space_open() -> None:
        nonlocal last_grip, last_target
        space_gripper_held[0] = False
        last_grip = float(GRIPPER_OPEN_RAD)
        last_local_command_t[0] = time.monotonic()
        if last_target is not None:
            last_target = FrankaHandTarget(
                np.asarray(last_target.position, dtype=float).copy(),
                np.asarray(last_target.rotation_wxyz, dtype=float).copy(),
                float(FRANKA_OPEN_WIDTH_M),
                last_target.elbow_preference,
            )
        print("SPACE_GRIPPER: open", flush=True)

    def _on_reset_key() -> None:
        if teleop_extension is not None and hasattr(teleop_extension, "cancel"):
            teleop_extension.cancel()
        if paper_trial is not None:
            paper_trial.mark_reset()
        reset_requested[0] = True

    def _paper_success_key() -> None:
        if paper_trial is None:
            return
        paper_trial.mark_success()
        print("[paper-exp4] manual SUCCESS", flush=True)

    def _paper_fail_key() -> None:
        if paper_trial is None:
            return
        paper_trial.mark_fail()
        print("[paper-exp4] manual FAIL", flush=True)

    def _reset_arm_home() -> None:
        """Snap arm+gripper to the demo start pose without resetting the scene."""
        nonlocal last_arm, last_wrist_roll, last_wrist_flex, last_grip, last_target
        nonlocal last_local_command_t
        space_gripper_held[0] = False
        robot.set_dofs_position(ready, motor_indices)
        robot.control_joint_positions(ready, joint_indices=motor_indices)
        last_arm = start_arm.copy()
        last_wrist_roll = float(start_arm[4])
        last_wrist_flex = float(start_arm[3])
        last_grip = gripper_joint_from_width(FRANKA_OPEN_WIDTH_M)
        last_target = None
        last_local_command_t[0] = time.monotonic()
        print("AUTO_PICK: arm → rest pose", flush=True)

    def _apply_joint_qpos(arm: Any, grip: float) -> None:
        """Write SO101 arm(5)+gripper joint command (policy / dataset replay).

        Only updates the held command; the control loop applies
        ``control_joint_positions`` each physics step. Do NOT ``set_dofs`` here —
        hard-setting every tick (replay lerp / slow infer) stalls Genesis+Unity.
        """
        nonlocal last_arm, last_wrist_roll, last_wrist_flex, last_grip
        nonlocal last_target, last_local_command_t
        last_arm = np.asarray(arm, dtype=float).reshape(5).copy()
        last_wrist_roll = float(last_arm[4])
        last_wrist_flex = float(last_arm[3])
        last_grip = float(grip)
        last_target = None
        last_local_command_t[0] = time.monotonic()

    def _get_joint_state() -> list[float]:
        arm = np.asarray(last_arm, dtype=float).reshape(5)
        return arm.tolist() + [float(last_grip)]

    if teleop_extension is not None:
        teleop_extension.bind(
            apply_ee=_auto_apply_target,
            apply_joint_qpos=_apply_joint_qpos,
            get_joint_state=_get_joint_state,
            nudge_wrist_flex=_auto_nudge_wrist_flex,
            get_wrist_roll=lambda: float(
                np.asarray(last_arm, dtype=float).reshape(5)[4]
            ),
            get_moving_jaw_pos=lambda: _entity_link_pose(
                robot, "moving_jaw_so101_v1_link"
            )[0],
            close_gripper=_space_close,
            open_gripper=_space_open,
            get_ee_pose=lambda: _entity_link_pose(robot, ee_link),
            robot=robot,
            sim=sim,
            props=props,
            close_width_m=close_width_m,
            open_width_m=FRANKA_OPEN_WIDTH_M,
            space_gripper_held=space_gripper_held,
            request_reset=lambda: reset_requested.__setitem__(0, True),
            reset_arm_home=_reset_arm_home,
        )

    if (
        recording_spec is not None
        and recording_camera_handles
        and teleop_extension is not None
    ):
        from unisis.engine.data.recording import register_standard_recorder

        def _obs_state() -> list[float]:
            arm, grip = _read_sim_arm_grip()
            return np.asarray(arm, dtype=float).reshape(5).tolist() + [float(grip)]

        def _obs_action(_sim: Any, _step: int) -> list[float]:
            arm = np.asarray(last_arm, dtype=float).reshape(5)
            return arm.tolist() + [float(last_grip)]

        register_standard_recorder(
            sim,
            recording_spec,
            camera_handles=dict(recording_camera_handles),
            observation_state_provider=_obs_state,
            action_provider=_obs_action,
            align_action_with_previous_observation=True,
        )
        teleop_extension.bind(
            record_start=lambda ep: sim.start_recording_episode(
                episode=int(ep), task=recording_spec.task
            ),
            record_stop_success=sim.stop_recording_episode,
            record_discard=sim.discard_recording_episode,
            record_finalize=sim.finalize_recorder,
            record_max_successes=int(record_max_success_episodes),
        )
        print(
            f"[RECORD] standard LeRobot recorder armed: "
            f"root={recording_spec.dataset_root} "
            f"cams={list(recording_camera_handles)} "
            f"max_success={record_max_success_episodes} "
            f"task={recording_spec.task!r}",
            flush=True,
        )

    scene = sim.get_scene()
    viewer = getattr(scene, "viewer", None) if scene is not None else None
    if show_viewer and viewer is not None and hasattr(viewer, "register_keybinds"):
        try:
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            # Drop Genesis DefaultControlsPlugin binds (R/S/A/H/F/W/L/D/O/C/P/…)
            # so they do not steal teleop keys; F11 fullscreen is left alone.
            _strip_genesis_default_viewer_keybinds(viewer)

            binds = [
                Keybind(
                    "reset_so101_teleop",
                    getattr(Key, RESET_KEY_NAME),
                    KeyAction.PRESS,
                    callback=_on_reset_key,
                ),
                Keybind(
                    "toggle_orientation_lock",
                    Key.X,
                    KeyAction.PRESS,
                    callback=_toggle_orientation_lock,
                ),
                Keybind(
                    "vertical_only_unlock",
                    getattr(Key, VERTICAL_ONLY_KEY_NAME),
                    KeyAction.RELEASE,
                    callback=_vertical_only_release,
                ),
                Keybind(
                    "vertical_only_lock",
                    getattr(Key, VERTICAL_ONLY_KEY_NAME),
                    KeyAction.PRESS,
                    callback=_vertical_only_press,
                ),
                Keybind(
                    "space_close_gripper",
                    Key.SPACE,
                    KeyAction.PRESS,
                    callback=_space_close,
                ),
                Keybind(
                    "space_open_gripper",
                    Key.SPACE,
                    KeyAction.RELEASE,
                    callback=_space_open,
                ),
            ]
            if enable_keyboard_ee:
                step = float(KB_EE_STEP_M)
                wstep = float(KB_WRIST_STEP_RAD)
                binds.extend(
                    [
                        Keybind(
                            "kb_ee_py",
                            Key.I,
                            KeyAction.HOLD,
                            callback=_kb_nudge_ee,
                            args=((0.0, step, 0.0),),
                        ),
                        Keybind(
                            "kb_ee_my",
                            Key.K,
                            KeyAction.HOLD,
                            callback=_kb_nudge_ee,
                            args=((0.0, -step, 0.0),),
                        ),
                        Keybind(
                            "kb_ee_mx",
                            Key.J,
                            KeyAction.HOLD,
                            callback=_kb_nudge_ee,
                            args=((-step, 0.0, 0.0),),
                        ),
                        Keybind(
                            "kb_ee_px",
                            Key.L,
                            KeyAction.HOLD,
                            callback=_kb_nudge_ee,
                            args=((step, 0.0, 0.0),),
                        ),
                        Keybind(
                            "kb_ee_pz",
                            Key.U,
                            KeyAction.HOLD,
                            callback=_kb_nudge_ee,
                            args=((0.0, 0.0, step),),
                        ),
                        Keybind(
                            "kb_ee_mz",
                            Key.O,
                            KeyAction.HOLD,
                            callback=_kb_nudge_ee,
                            args=((0.0, 0.0, -step),),
                        ),
                        Keybind(
                            "kb_wrist_m",
                            Key.COMMA,
                            KeyAction.HOLD,
                            callback=_kb_nudge_wrist,
                            args=(-wstep,),
                        ),
                        Keybind(
                            "kb_wrist_p",
                            Key.PERIOD,
                            KeyAction.HOLD,
                            callback=_kb_nudge_wrist,
                            args=(wstep,),
                        ),
                    ]
                )
            if teleop_extension is not None:
                extra = teleop_extension.register_keybinds(
                    Key=Key, KeyAction=KeyAction, Keybind=Keybind
                )
                if extra:
                    binds.extend(list(extra))
            if paper_trial is not None:
                binds.extend(
                    [
                        Keybind(
                            "paper_exp4_success",
                            Key.S,
                            KeyAction.PRESS,
                            callback=_paper_success_key,
                        ),
                        Keybind(
                            "paper_exp4_fail",
                            Key.F,
                            KeyAction.PRESS,
                            callback=_paper_fail_key,
                        ),
                    ]
                )
            viewer.register_keybinds(*binds, overwrite=True)
            print(
                "KEYBOARD: X=lock/unlock approach, V hold=XY lock (Z only), "
                "Z=reset, SPACE hold=close / release=open",
                flush=True,
            )
            if paper_trial is not None:
                print(
                    "PAPER-EXP4: S=success  F=fail  Z=reset(计时)  "
                    f"timeout={paper_trial.timeout_s:.0f}s",
                    flush=True,
                )
            if enable_keyboard_ee:
                print(KB_TELEOP_HELP, flush=True)
            if teleop_extension is not None:
                help_line = getattr(teleop_extension, "help_line", None)
                if callable(help_line):
                    line = help_line()
                    if line:
                        print(line, flush=True)
                elif isinstance(help_line, str) and help_line:
                    print(help_line, flush=True)
        except Exception as exc:
            print(f"KEYBOARD binds unavailable: {exc}", flush=True)

    # Unity Game-view focus: forward teleop keys over Sync (same actions as Genesis binds).
    # Genesis viewer binds still work when that window is focused / Unity is closed.
    def _on_unity_teleop_key(cmd: dict) -> None:
        if not isinstance(cmd, dict):
            return
        key = str(cmd.get("key", "")).strip().lower()
        phase = str(cmd.get("phase", "press")).strip().lower()
        if not key:
            return
        if phase in ("hold", "down"):
            if not enable_keyboard_ee:
                return
            step = float(KB_EE_STEP_M)
            wstep = float(KB_WRIST_STEP_RAD)
            if key in ("i",):
                _kb_nudge_ee((0.0, step, 0.0))
            elif key in ("k",):
                _kb_nudge_ee((0.0, -step, 0.0))
            elif key in ("j",):
                _kb_nudge_ee((-step, 0.0, 0.0))
            elif key in ("l",):
                _kb_nudge_ee((step, 0.0, 0.0))
            elif key in ("u",):
                _kb_nudge_ee((0.0, 0.0, step))
            elif key in ("o",):
                _kb_nudge_ee((0.0, 0.0, -step))
            elif key in (",", "comma"):
                _kb_nudge_wrist(-wstep)
            elif key in (".", "period", "dot"):
                _kb_nudge_wrist(wstep)
            return
        if phase == "press":
            if key in ("z",):
                _on_reset_key()
            elif key in ("x",):
                _toggle_orientation_lock()
            elif key in ("v",):
                _vertical_only_press()
            elif key in ("space", " "):
                _space_close()
            return
        if phase == "release":
            if key in ("v",):
                _vertical_only_release()
            elif key in ("space", " "):
                _space_open()

    try:
        sim.set_unity_callbacks(on_teleop_key=_on_unity_teleop_key)
        print(
            "KEYBOARD bridge: Unity Sync teleop_key → same EE/grip binds "
            "(focus Unity Game view; Genesis window still works alone)",
            flush=True,
        )
    except Exception as exc:
        print(f"KEYBOARD Unity bridge unavailable: {exc}", flush=True)

    receiver = None
    if not synthetic:
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        receiver.bind(("127.0.0.1", port))
        receiver.setblocking(False)

    print(
        f"SO101 teleop; UDP {port}; ee={ee_link}; "
        f"base={np.round(SO101_BASE_POS, 3).tolist()}; "
        f"pose IK + wrist_flex from palm pitch + wrist_roll from palm; "
        f"source must be realsense-depth; CPU Genesis",
        flush=True,
    )
    print(
        "DEBUG overlay: IK target = RGB axes frame (Genesis IK demo style); "
        "cyan EE probe = tool approach. Close to camera → tip forward (Franka PCB).",
        flush=True,
    )
    print_so101_link_color_legend()
    # Enable immediately before the control loop and send the first heartbeat.
    # Server command_timeout (~0.5s) invalidates sessions with no /target.
    if sim2real is not None:
        enabled_state = sim2real.enable()
        if enabled_state is None:
            sim2real_fail = (
                f"{sim2real.last_error or 'enable failed'} ({sim2real.client.url})"
            )
            if sim2real.limits is not None:
                joint_limits = sim2real.limits
            print(
                "SO101 real-arm ENABLE FAILED — follower will NOT follow until "
                f"enable succeeds. {sim2real_fail}. "
                "For USB local: stop lerobot-teleoperate, check power/USB/calib id. "
                "For HTTP remote: nudge joints toward mid-range / restart sim2real.py.",
                flush=True,
            )
        else:
            if sim2real.limits is not None:
                joint_limits = sim2real.limits
            # Keep sim at demo rest; slew real from measured → start_arm.
            rest_arm = np.asarray(start_arm, dtype=float).reshape(5).copy()
            rest_grip = float(gripper_joint_from_width(FRANKA_OPEN_WIDTH_M))
            from_arm = rest_arm.copy()
            from_grip = rest_grip
            init_q = sim2real.init_q
            if init_q is not None:
                from_arm = np.asarray(init_q[0], dtype=float).reshape(5).copy()
                from_grip = float(init_q[1])
            last_arm, last_grip = _slew_real_to_rest(
                sim2real=sim2real,
                robot=robot,
                motor_indices=motor_indices,
                from_arm=from_arm,
                from_grip=from_grip,
                rest_arm=rest_arm,
                rest_grip=rest_grip,
                joint_limits=joint_limits,
                sim=sim,
                label="home real→sim rest",
            )
            print("SO101 home done; teleop unlocked", flush=True)
            last_wrist_roll = float(last_arm[4])
            last_wrist_flex = float(last_arm[3])
            print(
                "SO101 wrist_flex follows palm tip up/down (locked for IK)",
                flush=True,
            )
            print(
                f"SO101 sim2real drive: {sim2real.client.url} "
                f"(arm={sim2real.arm}, hz={sim2real.hz}, "
                f"session={sim2real.client.session})",
                flush=True,
            )
    # Seed keyboard EE from current sim EE (same frame RealSense IK uses).
    _seed_pose = _entity_link_pose(robot, ee_link)
    if _seed_pose[0] is not None and _seed_pose[1] is not None:
        _grip_w = close_width_m if space_gripper_held[0] else FRANKA_OPEN_WIDTH_M
        last_target = FrankaHandTarget(
            np.asarray(_seed_pose[0], dtype=float).reshape(3),
            np.asarray(_seed_pose[1], dtype=float).reshape(4),
            float(_grip_w),
            None,
        )
    try:
        if paper_trial is not None:
            paper_trial.arm_timer()
        while max_steps <= 0 or step < max_steps:
            if paper_trial is not None:
                if paper_trial.result is not None:
                    break
                if paper_trial.timed_out():
                    paper_trial.mark_timeout_fail()
                    print(
                        f"[paper-exp4] TIMEOUT after {paper_trial.elapsed_s:.1f}s",
                        flush=True,
                    )
                    break
            if reset_requested[0]:
                reset_requested[0] = False
                if teleop_extension is not None and hasattr(teleop_extension, "cancel"):
                    teleop_extension.cancel()
                _apply_reset()

            following_remote = False
            now_loop = time.monotonic()
            # Drain UDP first so gated extensions (body-record follow pause) still
            # see palm_image_y and can resume when the hand returns to upper view.
            packet: dict[str, Any] | None = (
                _synthetic_packet(step, hand) if synthetic else None
            )
            if receiver is not None:
                try:
                    while True:
                        raw, _ = receiver.recvfrom(65535)
                        packet = json.loads(raw)
                except BlockingIOError:
                    pass
                except (UnicodeDecodeError, json.JSONDecodeError):
                    packet = None
            auto_driving = False
            if teleop_extension is not None:
                on_packet = getattr(teleop_extension, "on_packet", None)
                if callable(on_packet) and packet is not None:
                    on_packet(packet, hand=hand)
                # Always tick: idle --auto schedules next G; also refreshes spawn viz.
                teleop_extension.tick()
                auto_driving = bool(teleop_extension.is_active())
                if getattr(teleop_extension, "recording_finished", lambda: False)():
                    done_msg = getattr(teleop_extension, "finished_message", None)
                    print(
                        done_msg
                        or "[RECORD] target successful rollouts reached; exiting control loop",
                        flush=True,
                    )
                    break
            local_driving = (
                auto_driving
                or space_gripper_held[0]
                or (now_loop - float(last_local_command_t[0])) < 0.5
                or (now_loop - last_target_time) < 0.5
            )
            # When sim→real is active, sim is master: do not overwrite from /state.
            allow_remote_follow = sim2real is None or not sim2real.enabled
            if (
                allow_remote_follow
                and remote_state is not None
                and not local_driving
                and not auto_driving
            ):
                remote_q = remote_state.latest_sim_q()
                if remote_q is not None:
                    last_arm = np.asarray(remote_q[0], dtype=float).reshape(5)
                    last_wrist_roll = float(last_arm[4])
                    last_wrist_flex = float(last_arm[3])
                    last_grip = float(remote_q[1])
                    last_target_time = time.monotonic()
                    following_remote = True
            if was_auto_driving[0] and not auto_driving:
                # Leaving follow-gate / auto-pick: reseed from current EE so the
                # RGB IK guide and arm do not leap from the pre-pause target.
                stabilizer = StableFrankaTarget(max_step_m=TELEOP_MAX_STEP_M)
                ee_now, ee_quat_now = _entity_link_pose(robot, ee_link)
                if ee_now is not None:
                    seed = FrankaHandTarget(
                        np.asarray(ee_now, dtype=float).reshape(3).copy(),
                        (
                            np.asarray(ee_quat_now, dtype=float).reshape(4).copy()
                            if ee_quat_now is not None
                            else np.array([1.0, 0.0, 0.0, 0.0])
                        ),
                        float(
                            close_width_m
                            if space_gripper_held[0]
                            else FRANKA_OPEN_WIDTH_M
                        ),
                        -1.6,
                    )
                    stabilizer.seed(seed)
                    last_target = seed
                    _draw_mapped_vs_ee(seed.position, seed.rotation_wxyz)
                last_packet_time = time.monotonic()
            was_auto_driving[0] = bool(auto_driving)
            if following_remote or auto_driving:
                packet = None
            if packet is not None and not following_remote and not auto_driving:
                control = packet.get("control", {})
                if not isinstance(control, dict):
                    control = {}
                live_cardinal = _packet_cardinal(control, hand)
                if live_cardinal is not None:
                    last_live_cardinal[0] = live_cardinal
                try:
                    lock_seq = int(
                        control.get("orientation_lock_seq", last_lock_seq[0])
                    )
                except (TypeError, ValueError):
                    lock_seq = last_lock_seq[0]
                if last_lock_seq[0] < 0:
                    last_lock_seq[0] = lock_seq
                    lock_seq_origin[0] = lock_seq
                elif lock_seq != last_lock_seq[0]:
                    last_lock_seq[0] = lock_seq
                    # Debounced toggle: one physical X often hits Genesis bind + RealSense seq.
                    _toggle_orientation_lock()
                patched = dict(control)
                patched["orientation_locked"] = bool(orientation_locked[0])
                if orientation_locked[0]:
                    patched["finger_cardinal"] = {hand: locked_cardinal[0]}
                packet = dict(packet)
                packet["control"] = patched
                control = patched

                tracking_mode = str(control.get("tracking_mode", "shoulder"))
                if tracking_mode != last_tracking_mode:
                    anchor = (
                        palm_lock_origin if tracking_mode == "palm" else skeleton_origin
                    )
                    pose = RelativeFrankaPose(
                        world_anchor=np.asarray(anchor, dtype=float).copy(),
                        calibration=calibration,
                        absolute=tracking_mode != "palm",
                    )
                    stabilizer = StableFrankaTarget(max_step_m=TELEOP_MAX_STEP_M)
                    last_tracking_mode = tracking_mode
                    if skeleton is not None:
                        skeleton.reset_palm_reference()
                    print(f"TRACKING_MODE={tracking_mode}", flush=True)
                now = time.monotonic()
                packet_dt = (now - last_packet_time) if last_packet_time > 0.0 else None
                # Gate pause can span seconds; huge dt makes wrist filters leap.
                if packet_dt is not None:
                    packet_dt = float(min(max(packet_dt, 0.0), 0.05))
                last_packet_time = now
                mapped = mapped_target(
                    packet,
                    hand,
                    pose,
                    calibration,
                    roll_tracker=wrist_roll_tracker,
                    dt=packet_dt,
                )
                if space_gripper_held[0] and mapped is not None:
                    mapped = FrankaHandTarget(
                        np.asarray(mapped.position, dtype=float).copy(),
                        np.asarray(mapped.rotation_wxyz, dtype=float).copy(),
                        float(close_width_m),
                        mapped.elbow_preference,
                    )
                target = stabilizer.update(mapped)
                if vertical_only_held[0]:
                    if vertical_only_xy[0] is None and target is not None:
                        vertical_only_xy[0] = np.asarray(
                            target.position[:2], dtype=float
                        ).copy()
                    target = _pin_target_xy(target, vertical_only_xy[0])
                if (
                    skeleton is not None
                    and now - last_skeleton_time >= SKELETON_DRAW_PERIOD_S
                ):
                    palm_override = (
                        None
                        if target is None
                        else np.asarray(target.position, dtype=float).reshape(3)
                    )
                    skeleton.draw(packet, palm_world_override=palm_override)
                    last_skeleton_time = now
                if target is not None and now - last_policy_time >= POLICY_PERIOD_S:
                    locked = bool(orientation_locked[0])
                    last_wrist_roll = wrist_roll_from_palm(
                        packet, hand, target, last_wrist_roll
                    )
                    # Unlocked: palm tip drives wrist_flex. Locked (X): freeze flex.
                    if not locked:
                        last_wrist_flex = wrist_flex_from_palm(
                            packet, hand, calibration, last_wrist_flex
                        )
                    # Clamp wild palm targets into SO101 reach before IK.
                    tcp = _clamp_tcp_to_so101_workspace(target.position, calibration)
                    target = FrankaHandTarget(
                        tcp,
                        np.asarray(target.rotation_wxyz, dtype=float).copy(),
                        float(target.gripper_width),
                        target.elbow_preference,
                    )
                    arm = _solve_ik(
                        robot,
                        ee_link,
                        target,
                        arm_idx,
                        motor_indices,
                        seed_arm=last_arm,
                        wrist_roll=last_wrist_roll,
                        apply_wrist_roll=locked,
                        wrist_flex=last_wrist_flex,
                        apply_wrist_flex=True,
                        allow_pos_only_fallback=True,
                        pos_only=not locked,
                        max_joint_delta_rad=float(RS_IK_MAX_JOINT_DELTA_RAD),
                    )
                    # Folded USB seed often cannot jump to workspace — retry from READY.
                    if arm is None or not np.all(np.isfinite(arm)):
                        arm = _solve_ik(
                            robot,
                            ee_link,
                            target,
                            arm_idx,
                            motor_indices,
                            seed_arm=READY_ARM,
                            wrist_roll=last_wrist_roll,
                            apply_wrist_roll=locked,
                            wrist_flex=last_wrist_flex,
                            apply_wrist_flex=True,
                            allow_pos_only_fallback=True,
                            pos_only=True,
                            max_joint_delta_rad=3.0,
                        )
                    if arm is not None and np.all(np.isfinite(arm)):
                        last_arm = _rate_limit_arm(
                            last_arm, arm, max_step_rad=float(RS_JOINT_SLEW_RAD)
                        )
                        last_arm[3] = float(last_wrist_flex)
                        if locked:
                            last_arm[4] = float(last_wrist_roll)
                        last_target = target
                        if not locked:
                            last_wrist_roll = float(last_arm[4])
                        ik_fail_count = 0
                    else:
                        # Last resort: SO101 joint map (depth→lift, height→elbow, XY→pan).
                        last_arm = _so101_joint_from_palm_target(
                            packet,
                            hand,
                            target,
                            seed_arm=last_arm,
                            wrist_roll=last_wrist_roll,
                            wrist_flex=last_wrist_flex,
                            calibration=calibration,
                            max_step_rad=float(RS_JOINT_SLEW_RAD),
                        )
                        last_target = target
                        ik_fail_count += 1
                        if ik_fail_count == 1 or ik_fail_count % 30 == 0:
                            print(
                                f"REALSENSE IK fail → joint map x{ik_fail_count} "
                                f"tcp={np.round(tcp, 3).tolist()} "
                                f"arm={np.round(last_arm, 3).tolist()}",
                                flush=True,
                            )
                    live_w = gripper_width_from_hand_continuous(packet, hand)
                    binary_w = float(target.gripper_width)
                    # Fist/gather from shared retarget still wins closed; pinch can
                    # close earlier. Never trust "open" from a missing pinch.
                    if live_w is None:
                        want_w = binary_w
                    else:
                        want_w = float(min(float(live_w), binary_w))
                    want_grip = gripper_joint_from_width(want_w)
                    last_grip = float(
                        last_grip
                        + np.clip(
                            want_grip - float(last_grip),
                            -float(GRIPPER_JOINT_SLEW_RAD),
                            float(GRIPPER_JOINT_SLEW_RAD),
                        )
                    )
                    last_target_time = now
                    last_policy_time = now
                    last_local_command_t[0] = now
                    _draw_mapped_vs_ee(
                        None if last_target is None else last_target.position,
                        None if last_target is None else last_target.rotation_wxyz,
                    )
            if space_gripper_held[0] and not following_remote:
                last_grip = float(close_grip_rad)
            # Sim teleop: never command past server calibration limits.
            if joint_limits is not None:
                last_arm, last_grip = joint_limits.clamp_sim_q(
                    last_arm,
                    last_grip,
                    closed_rad=float(GRIPPER_CLOSED_RAD),
                    open_rad=float(GRIPPER_OPEN_RAD),
                )
                last_wrist_roll = float(last_arm[4])
                last_wrist_flex = float(last_arm[3])
            command = last_arm.tolist() + [last_grip]
            # PD only in the teleop loop. set_dofs every tick teleports the
            # gripper into the die and looks twitchy.
            robot.control_joint_positions(command, joint_indices=motor_indices)
            sim.step()
            if sim2real is not None and sim2real.enabled:
                sim2real.maybe_send(last_arm, last_grip, now_mono=time.monotonic())
            _publish_overlay_step()
            now = time.monotonic()
            if now - last_status > 1.0:
                if sim2real is not None and sim2real.enabled:
                    sim_arm, _sim_grip = _read_sim_arm_grip()
                    print(
                        "SIM2REAL "
                        f"sim={np.round(sim_arm, 3).tolist()} "
                        f"cmd={np.round(last_arm, 3).tolist()} "
                        f"grip={last_grip:+.3f} "
                        f"ik_fail={ik_fail_count} "
                        f"seq={sim2real.client.sequence} "
                        f"err={sim2real.last_error or '-'}",
                        flush=True,
                    )
                elif following_remote:
                    print(
                        "REMOTE FOLLOW "
                        f"arm={np.round(last_arm, 3).tolist()} "
                        f"grip={last_grip:+.3f} "
                        f"status={remote_state.latest_status() if remote_state else '?'}",
                        flush=True,
                    )
                elif remote_state is not None and remote_state.latest_error():
                    print(
                        f"REMOTE WAIT err={remote_state.latest_error()} "
                        f"status={remote_state.latest_status()}",
                        flush=True,
                    )
                else:
                    active = now - last_target_time < 0.4
                    if active and last_target is not None:
                        p = np.asarray(last_target.position, dtype=float)
                        lock_txt = (
                            f"orient={locked_cardinal[0]}"
                            if orientation_locked[0]
                            else "orient=free"
                        )
                        xy_txt = "xy=lock" if vertical_only_held[0] else "xy=free"
                        print(
                            f"REAL DEPTH ACTIVE tcp={np.round(p, 3).tolist()} "
                            f"z={p[2]:.3f} lift={last_arm[1]:+.2f} elbow={last_arm[2]:+.2f} "
                            f"wrist_flex={last_arm[3]:+.2f} "
                            f"wrist_roll={last_wrist_roll:+.2f} {lock_txt} {xy_txt} "
                            f"ik_fail={ik_fail_count}",
                            flush=True,
                        )
                    # Idle "waiting for RealSense" — do not spam every status tick.
                last_status = now
            if ee_probe_line is not None:
                tcp_position, tcp_quaternion = _entity_link_pose(robot, ee_link)
                ee_probe_line.set_hold_active(
                    bool(space_gripper_held[0])
                    or float(last_grip) <= float(close_grip_rad) + 0.05
                )
                ee_probe_line.update(tcp_position, tcp_quaternion)
                if (
                    roll_ring is not None
                    and time.monotonic() - last_roll_ring_time
                    >= ROLL_RING_DRAW_PERIOD_S
                ):
                    roll_ring.update(
                        tcp_position,
                        tcp_quaternion,
                        current_angle_rad=last_wrist_roll,
                        target_angle_rad=last_wrist_roll,
                        active=bool(orientation_locked[0]),
                    )
                    last_roll_ring_time = time.monotonic()
            step += 1
    finally:
        # Ctrl+C / normal exit: slew real back to sim rest before disconnect.
        if sim2real is not None and bool(getattr(sim2real, "enabled", False)):
            try:
                rest_arm = np.asarray(start_arm, dtype=float).reshape(5).copy()
                rest_grip = float(gripper_joint_from_width(FRANKA_OPEN_WIDTH_M))
                _slew_real_to_rest(
                    sim2real=sim2real,
                    robot=robot,
                    motor_indices=motor_indices,
                    from_arm=np.asarray(last_arm, dtype=float).reshape(5),
                    from_grip=float(last_grip),
                    rest_arm=rest_arm,
                    rest_grip=rest_grip,
                    joint_limits=joint_limits,
                    sim=sim,
                    label="exit home real→sim rest",
                )
            except KeyboardInterrupt:
                print(
                    "SO101 exit home interrupted — disconnecting anyway",
                    flush=True,
                )
            except Exception as exc:
                print(f"SO101 exit home failed: {exc}", flush=True)
        if sim2real is not None:
            try:
                sim2real.stop(disable=True)
            except Exception as exc:
                print(f"SO101 sim2real stop: {exc}", flush=True)
        if remote_state is not None:
            remote_state.stop()
        if receiver is not None:
            receiver.close()
        overlay_sender.close()
        if paper_trial is not None:
            try:
                paper_trial.finalize()
            except Exception as exc:
                print(f"[paper-exp4] finalize failed: {exc}", flush=True)
        sim.close_scene()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RealSense SO101 teleop on the PCB cylinder-to-hole scene"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default="right")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()
    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=bool(args.synthetic),
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
