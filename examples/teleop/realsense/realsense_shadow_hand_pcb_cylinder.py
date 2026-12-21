"""Floating Inspire RH56DFX dual-hand teleop on the PCB cylinder scene.

Uses Inspire Robotics RH56DFX left+right URDFs with geometric finger mapping
(G1 FTP policy), while keeping the RealSense UDP root-pose / XYZ pipeline.

Floating hands use free-base + high-gain PD (no kinematic ``set_pos``), with
mesh collision enabled, so contacts can resist teleop while still tracking.

Flip ``SIM_BACKEND`` between ``\"genesis\"`` and ``\"newton\"`` — same scene code.
Default is Genesis (much smoother on CPU for dual-hand teleop).

Camera side must already be running:
    bash run_native_demo.sh   # in ego-human-demonstration

Then from Unisis root (CPU):
    uv run python examples/teleop/realsense/realsense_shadow_hand_pcb_cylinder.py
    # Flat high-friction palm pads instead of RH56 (pinch-lift test):
    uv run python examples/teleop/realsense/realsense_shadow_hand_pcb_cylinder.py --gripper-pads
    # Newton needs: uv sync --extra newton
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import weakref
from pathlib import Path
from typing import Any, Callable

import numpy as np

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)
from unisis.teleop.devices.realsense.stream_franka import (
    target_from_packet as franka_target_from_packet,
)
from unisis.teleop.devices.realsense.stream_shadow import target_from_packet
from unisis.teleop.retarget.franka import (
    RelativeFrankaPose,
    apply_franka_vertical_offset,
    apply_palm_depth_forward,
    apply_palm_image_height,
    apply_palm_image_lateral,
    franka_teleop_calibration_for_mount,
)
from unisis.teleop.retarget.shadow import (
    ShadowHandCalibration,
    ShadowHandTarget,
    StableShadowPose,
    _matrix_from_quat_wxyz,
    _quat_wxyz,
)

# Flip this to run the same teleop stack on Genesis or Newton.
SIM_BACKEND = "genesis"

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from realsense_franka_pcb_cylinder import (  # noqa: E402
    CAMERA_LOOKAT,
    CAMERA_POS,
    CYLINDER_HEIGHT,
    CYLINDER_RADIUS,
    CYLINDER_XY,
    CYLINDER_Z,
    PALM_LOCK_ORIGIN,
    PANDA_BASE_POS,
    PCB_ASSETS,
    SKELETON_ORIGIN,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RH56DFX_RIGHT_URDF = PROJECT_ROOT / "assets/inspire_rh56dfx/rh56dfx_right.urdf"
RH56DFX_LEFT_URDF = PROJECT_ROOT / "assets/inspire_rh56dfx/rh56dfx_left.urdf"

# Right hand at the Franka palm-lock point; left hand offset toward world -X.
RIGHT_SPAWN_POS = np.asarray(PALM_LOCK_ORIGIN, dtype=float).copy()
LEFT_HAND_OFFSET_X = -0.28
LEFT_SPAWN_POS = RIGHT_SPAWN_POS + np.array([LEFT_HAND_OFFSET_X, 0.0, 0.0], dtype=float)
HAND_GAP_M = abs(LEFT_HAND_OFFSET_X)
# Cardboard box between the two hands. Half the previous edge length; keep the
# same world center as the old full-size cube so spawn pose does not drop.
_BOX_SIZE_FULL_M = HAND_GAP_M - 0.04  # was 0.24 m when gap is 0.28 m
BOX_SIZE_M = _BOX_SIZE_FULL_M  # 2x previous half-size box
BOX_POS = 0.5 * (LEFT_SPAWN_POS + RIGHT_SPAWN_POS)
BOX_POS[2] = 0.87 + 0.5 * _BOX_SIZE_FULL_M + 0.04
BOX_COLOR = [0.76, 0.60, 0.42]  # khaki / cardboard
# Genesis clamps friction roughly to [0.01, 5]; keep near the top so two-hand lifts stick.
GRASP_FRICTION = 4.5
# Empty cardboard: keep very light so kinematic pad / proxy pinch can lift it.
BOX_RHO = 25.0
HAND_SCALE = 1.0
HAND_SIDES = ("left", "right")
# Gripper-pad / legacy proxy helpers (RH56 path uses free-base PD + mesh collision).
PALM_PROXY_SIZE = [0.11, 0.13, 0.055]
TIP_PROXY_RADIUS = 0.032
GRIPPER_PAD_SIZE = [0.022, 0.14, 0.10]
GRIPPER_PAD_COLOR = [0.15, 0.55, 0.85]
PAD_SQUEEZE_FORCE_N = 100.0
PAD_SQUEEZE_REACH_M = 0.10
PAD_DOF_KP = 12000.0
PAD_DOF_KV = 1000.0
PROXY_SNAP_DIST_M = 0.04
# Free-floating RH56: high-gain PD tracks teleop; contact can push back.
HAND_BASE_KP = 25000.0
HAND_BASE_KV = 2000.0
HAND_BASE_ROT_KP = 3000.0
HAND_BASE_ROT_KV = 250.0
HAND_FINGER_KP = 4000.0
HAND_FINGER_KV = 200.0
# Net contact force above this means physics (not the kinematic write) owns the pose.
HAND_CONTACT_FORCE_N = 0.5
HAND_CONTACT_RELEASE_N = 0.15
# Palm/finger reach ~0.10 m; start PD before the mesh is already inside.
HAND_SWEEP_RADIUS_M = 0.16
_HAND_CONTACT_LATCH: dict[int, bool] = {}
# Moving cardboard + cylinders. Snap is forbidden if the palm path clips these.
_SNAP_BLOCKERS: list[tuple[Any, np.ndarray]] = []
TIP_LINK_SUFFIXES = (
    "thumb_tip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "little_tip",
)
# Stiffer contact: Genesis clamps timeconst to >= 2*substep_dt (~0.008 here).
CONTACT_TIMECONST = 0.002
# sol_params: timeconst, dampratio, dmin, dmax, width, mid, power
HARD_SOL_PARAMS = [CONTACT_TIMECONST, 0.5, 0.9, 0.95, 0.001, 0.5, 2.0]
TELEOP_DT = 0.004
TELEOP_SUBSTEPS = 4  # 1 ms contact substep; 1-step 4 ms teleports through the box.
# PCB cylinders are aluminum (rho=2700) for Franka; kinematic fingertip teleop
# cannot shove that mass — lighten only in this hand demo.
TELEOP_CYLINDER_RHO = 400.0
TELEOP_CYLINDER_FRICTION = 2.0
# Match Franka PCB teleop: Z restores build-time entity poses (box + hands/pads).
RESET_KEY_NAME = "Z"

PCB_FRANKA_CALIBRATION = franka_teleop_calibration_for_mount(
    PANDA_BASE_POS[:2].copy(),
    float(PANDA_BASE_POS[2]),
    float(np.deg2rad(90.0)),
)
PCB_SHADOW_CALIBRATION = ShadowHandCalibration(
    flip_palm_root=True,
    flip_root_pitch_x=True,
    flip_root_yaw_z=True,
    reverse_roll_mirror=True,
    mirror_normal_axis="y",
)
_APPLY_YAW180_Z = np.diag([-1.0, -1.0, 1.0])


def rh56_finger_joints(side: str) -> tuple[str, ...]:
    prefix = "left_" if side == "left" else "right_"
    return (
        f"{prefix}thumb_1_joint",
        f"{prefix}thumb_2_joint",
        f"{prefix}thumb_3_joint",
        f"{prefix}thumb_4_joint",
        f"{prefix}index_1_joint",
        f"{prefix}index_2_joint",
        f"{prefix}middle_1_joint",
        f"{prefix}middle_2_joint",
        f"{prefix}ring_1_joint",
        f"{prefix}ring_2_joint",
        f"{prefix}little_1_joint",
        f"{prefix}little_2_joint",
        f"{prefix}wrist_yaw_joint",
        f"{prefix}hand_base_joint",
    )


def rh56_primary_limits(side: str) -> dict[str, float]:
    prefix = "left_" if side == "left" else "right_"
    return {
        f"{prefix}thumb_1_joint": 1.310384,
        f"{prefix}thumb_2_joint": 0.523477,
        f"{prefix}index_1_joint": 1.344277,
        f"{prefix}middle_1_joint": 1.344277,
        f"{prefix}ring_1_joint": 1.344277,
        f"{prefix}little_1_joint": 1.344277,
    }


def packet_to_target_pcb(packet: dict[str, Any], hand: str):
    return target_from_packet(packet, hand, PCB_SHADOW_CALIBRATION)


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-7 else None


def _angle(first: np.ndarray, vertex: np.ndarray, last: np.ndarray) -> float:
    a, b = _unit(first - vertex), _unit(last - vertex)
    if a is None or b is None:
        return 0.0
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def rh56_joints_from_points(points: np.ndarray, side: str) -> dict[str, float] | None:
    """Geometric finger curl → RH56DFX joints (G1 Inspire FTP policy)."""
    hand = np.asarray(points, dtype=float)
    if hand.shape != (21, 3) or not np.all(np.isfinite(hand)):
        return None
    prefix = "left_" if side == "left" else "right_"
    joint_names = rh56_finger_joints(side)
    limits = rh56_primary_limits(side)
    joints = {name: 0.0 for name in joint_names}
    joints[f"{prefix}thumb_1_joint"] = float(
        np.clip(np.pi - _angle(hand[0], hand[1], hand[2]), 0.0, limits[f"{prefix}thumb_1_joint"])
    )
    joints[f"{prefix}thumb_2_joint"] = float(
        np.clip(np.pi - _angle(hand[1], hand[2], hand[3]), 0.0, limits[f"{prefix}thumb_2_joint"])
    )
    joints[f"{prefix}thumb_3_joint"] = float(
        np.clip(1.1425 * joints[f"{prefix}thumb_2_joint"], 0.0, 0.606844)
    )
    joints[f"{prefix}thumb_4_joint"] = float(
        np.clip(0.7508 * joints[f"{prefix}thumb_3_joint"], 0.0, 0.430866)
    )
    for finger, mcp, pip, dip in (
        ("index", 5, 6, 7),
        ("middle", 9, 10, 11),
        ("ring", 13, 14, 15),
        ("little", 17, 18, 19),
    ):
        primary = f"{prefix}{finger}_1_joint"
        proximal = float(
            np.clip(np.pi - _angle(hand[0], hand[mcp], hand[pip]), 0.0, limits[primary])
        )
        joints[primary] = proximal
        measured = float(np.clip(np.pi - _angle(hand[mcp], hand[pip], hand[dip]), 0.0, 1.59562))
        mimicked = float(np.clip(1.1169 * proximal - 0.15, 0.0, 1.59562))
        joints[f"{prefix}{finger}_2_joint"] = 0.5 * measured + 0.5 * mimicked
    return joints


def hand_joint_indices(entity, joint_names: list[str]) -> list[int]:
    """Backend-agnostic local DOF indices for named finger joints."""
    idxs = entity.get_joint_indices(list(joint_names))
    if len(idxs) != len(joint_names):
        raise RuntimeError(
            f"Missing hand joints: want {len(joint_names)}, got {len(idxs)} "
            f"from {getattr(entity, 'get_joint_names', lambda: [])()}"
        )
    return [int(x) for x in idxs]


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


def franka_aligned_world_position(
    packet: dict[str, Any],
    hand: str,
    pose: RelativeFrankaPose,
) -> np.ndarray | None:
    """Reuse the PCB Franka XYZ pipeline; root orientation stays on Shadow path."""
    control = packet.get("control", {})
    if not isinstance(control, dict):
        control = {}
    raw = franka_target_from_packet(packet, hand, PCB_FRANKA_CALIBRATION)
    mapped = pose.update(raw)
    mapped = apply_franka_vertical_offset(
        mapped, float(control.get("vertical_offset_m", 0.0) or 0.0), PCB_FRANKA_CALIBRATION
    )
    mapped = apply_palm_image_height(
        mapped, _control_scalar(control, "palm_image_y", hand), PCB_FRANKA_CALIBRATION
    )
    mapped = apply_palm_image_lateral(
        mapped, _control_scalar(control, "palm_image_x", hand), PCB_FRANKA_CALIBRATION
    )
    try:
        reach_scale = float(control.get("reach_scale", 1.0))
    except (TypeError, ValueError):
        reach_scale = 1.0
    mapped = apply_palm_depth_forward(
        mapped,
        _control_scalar(control, "palm_depth_m", hand),
        PCB_FRANKA_CALIBRATION,
        reach_scale=reach_scale,
    )
    if mapped is None:
        return None
    return np.asarray(mapped.position, dtype=float).copy()


def apply_target_pcb(
    entity,
    target: ShadowHandTarget,
    joint_indices: list[int],
    joint_names: list[str],
    *,
    side: str = "right",
    colliders: list[tuple[Any, str]] | None = None,
) -> None:
    rotation = _APPLY_YAW180_Z @ _matrix_from_quat_wxyz(target.rotation_wxyz)
    # Left hand needs the same fix the right had: 180° about wrist→middle-finger
    # (local Z after the shared root calibration).
    if side == "left":
        rotation = rotation @ np.diag([-1.0, -1.0, 1.0])
    quat = _quat_wxyz(rotation)
    pos = np.asarray(target.position, dtype=float).reshape(3)
    values = [float(target.joints[name]) for name in joint_names]
    cur_pos, cur_quat = _entity_pose(entity, pos, quat)
    snap_pos, path_clear = _last_clear_palm_pos(cur_pos, pos)
    in_contact = _hand_in_contact(entity)
    # Only kinematic-write when the whole palm path is still in free space.
    # Otherwise the next UDP packet teleports through the box *before* contact force exists.
    if path_clear and not in_contact:
        _snap_free_base_pose(entity, pos, quat)
        entity.set_dofs_position(values, joint_indices)
    elif not in_contact and float(np.linalg.norm(snap_pos - cur_pos)) > 0.004:
        # Advance to the last safe point; keep current rotation so a flick cannot spin into the box.
        _snap_free_base_pose(entity, snap_pos, cur_quat)
    _drive_hand_pose(entity, pos, quat)
    entity.control_joint_positions(values, joint_indices)
    if colliders:
        _sync_hand_colliders(colliders, entity, side)


def _entity_pose(
    entity: Any,
    fallback_pos: np.ndarray,
    fallback_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        entity.update_from_backend()
        pos = np.asarray(entity.get_pos(), dtype=float).reshape(3)
        quat = getattr(entity, "get_orientation_quat", None)
        if callable(quat):
            q = np.asarray(quat(), dtype=float).reshape(4)
        else:
            q = np.asarray(entity.get_quat(), dtype=float).reshape(4)
        if np.all(np.isfinite(pos)) and np.all(np.isfinite(q)):
            return pos, q
    except Exception:
        pass
    return np.asarray(fallback_pos, dtype=float).reshape(3), np.asarray(fallback_quat, dtype=float).reshape(4)


def _blocker_aabb(entity: Any, half: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        entity.update_from_backend()
        p = np.asarray(entity.get_pos(), dtype=float).reshape(3)
    except Exception:
        return None
    h = np.asarray(half, dtype=float).reshape(3) + float(HAND_SWEEP_RADIUS_M)
    return p - h, p + h


def _point_in_aabb(p: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> bool:
    return bool(np.all(p >= bmin) and np.all(p <= bmax))


def _segment_hits_aabb(p0: np.ndarray, p1: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> bool:
    d = p1 - p0
    tmin, tmax = 0.0, 1.0
    for i in range(3):
        if abs(float(d[i])) < 1e-12:
            if p0[i] < bmin[i] or p0[i] > bmax[i]:
                return False
            continue
        inv = 1.0 / float(d[i])
        t1 = (float(bmin[i]) - float(p0[i])) * inv
        t2 = (float(bmax[i]) - float(p0[i])) * inv
        tmin = max(tmin, min(t1, t2))
        tmax = min(tmax, max(t1, t2))
        if tmin > tmax:
            return False
    return True


def _palm_path_blocked(p0: np.ndarray, p1: np.ndarray) -> bool:
    for ent, half in _SNAP_BLOCKERS:
        aabb = _blocker_aabb(ent, half)
        if aabb is None:
            continue
        bmin, bmax = aabb
        if _point_in_aabb(p1, bmin, bmax) or _segment_hits_aabb(p0, p1, bmin, bmax):
            return True
    return False


def _last_clear_palm_pos(cur: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, bool]:
    """Last palm point on [cur, tgt] that stays HAND_SWEEP_RADIUS_M outside props."""
    cur = np.asarray(cur, dtype=float).reshape(3)
    tgt = np.asarray(tgt, dtype=float).reshape(3)
    if not _palm_path_blocked(cur, tgt):
        return tgt, True
    lo, hi = 0.0, 1.0
    last = cur.copy()
    delta = tgt - cur
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        p = cur + mid * delta
        if _palm_path_blocked(cur, p):
            hi = mid
        else:
            last = p
            lo = mid
    return last, False


def _register_snap_blocker_halves(pairs: list[tuple[Any, np.ndarray]]) -> None:
    _SNAP_BLOCKERS.clear()
    for ent, half in pairs:
        _SNAP_BLOCKERS.append((ent, np.asarray(half, dtype=float).reshape(3)))


def _register_snap_blockers(cardboard: Any, cylinders: list[Any]) -> None:
    box_h = 0.5 * float(BOX_SIZE_M)
    pairs: list[tuple[Any, np.ndarray]] = [
        (cardboard, np.array([box_h, box_h, box_h], dtype=float))
    ]
    r = float(CYLINDER_RADIUS)
    hz = 0.5 * float(CYLINDER_HEIGHT)
    cyl_half = np.array([r, r, hz], dtype=float)
    for cyl in cylinders:
        pairs.append((cyl, cyl_half))
    _register_snap_blocker_halves(pairs)


def _hand_contact_force_n(entity: Any) -> float:
    be = getattr(entity, "_backend_entity", None)
    getter = getattr(be, "get_links_net_contact_force", None)
    if not callable(getter):
        return 0.0
    try:
        forces = getter()
    except Exception:
        return 0.0
    if hasattr(forces, "detach"):
        forces = forces.detach().cpu().numpy()
    forces = np.asarray(forces, dtype=float).reshape(-1, 3)
    if forces.size == 0:
        return 0.0
    return float(np.max(np.linalg.norm(forces, axis=1)))


def _hand_in_contact(entity: Any) -> bool:
    """Hysteresis so contact flicker does not toggle snap/PD every frame (causes jitter)."""
    force = _hand_contact_force_n(entity)
    key = id(entity)
    latched = _HAND_CONTACT_LATCH.get(key, False)
    if latched:
        latched = force > HAND_CONTACT_RELEASE_N
    else:
        latched = force > HAND_CONTACT_FORCE_N
    _HAND_CONTACT_LATCH[key] = latched
    return latched


def _unwrap_to_current(target_rpy: np.ndarray, current_rpy: np.ndarray) -> np.ndarray:
    """Pick the 2π-equivalent angles closest to the current DOFs."""
    delta = np.remainder(target_rpy - current_rpy + np.pi, 2.0 * np.pi) - np.pi
    return current_rpy + delta


def _closest_genesis_xyz(target_xyz: np.ndarray, current_xyz: np.ndarray) -> np.ndarray:
    """Nearest equivalent intrinsic-xyz Euler (unwrap + the pitch-flip chart)."""
    flip = np.array(
        [target_xyz[0] + np.pi, np.pi - target_xyz[1], target_xyz[2] + np.pi],
        dtype=float,
    )
    best = _unwrap_to_current(target_xyz, current_xyz)
    best_d = float(np.linalg.norm(best - current_xyz))
    other = _unwrap_to_current(flip, current_xyz)
    other_d = float(np.linalg.norm(other - current_xyz))
    return other if other_d < best_d else best


def _free_base_dofs(entity: Any) -> np.ndarray | None:
    be = getattr(entity, "_backend_entity", None)
    if be is None or int(getattr(be, "n_dofs", 0) or 0) < 6:
        return None
    try:
        q = be.get_dofs_position(list(range(6)))
    except Exception:
        return None
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:6]


def _quat_wxyz_to_xyz_rpy(quat_wxyz: np.ndarray | list[float]) -> np.ndarray:
    """Genesis FREE-joint angular DOFs: intrinsic xyz (same math as ``qd_quat_to_xyz``).

    scipy ``as_euler('xyz')`` is extrinsic xyz and was the flip-jitter source.
    """
    q = np.asarray(quat_wxyz, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.zeros(3)
    q = q / n
    if q[0] < 0.0:
        q = -q
    q_w, q_x, q_y, q_z = (float(v) for v in q)
    s = 2.0
    q_xs, q_ys, q_zs = q_x * s, q_y * s, q_z * s
    q_wx, q_wy, q_wz = q_w * q_xs, q_w * q_ys, q_w * q_zs
    q_xx, q_xy, q_xz = q_x * q_xs, q_x * q_ys, q_x * q_zs
    q_yy, q_yz, q_zz = q_y * q_ys, q_y * q_zs, q_z * q_zs
    sinycosp = q_wz - q_xy
    cosycosp = 1.0 - (q_yy + q_zz)
    cosp = float(np.sqrt(cosycosp * cosycosp + sinycosp * sinycosp))
    pitch = float(np.arctan2(q_xz + q_wy, cosp))
    if cosp > 1e-8:
        roll = float(np.arctan2(q_wx - q_yz, 1.0 - (q_xx + q_yy)))
        yaw = float(np.arctan2(sinycosp, cosycosp))
    else:
        roll = 0.0
        yaw = float(np.arctan2(q_wz + q_xy, 1.0 - (q_xx + q_zz)))
    return np.array([roll, pitch, yaw], dtype=float)


def _free_base_target(
    entity: Any,
    pos: np.ndarray | list[float],
    quat_wxyz: np.ndarray | list[float],
) -> np.ndarray:
    """6-DOF free-joint target matching Genesis ``qd_xyz_to_quat``."""
    pos_a = np.asarray(pos, dtype=float).reshape(3)
    xyz = _quat_wxyz_to_xyz_rpy(np.asarray(quat_wxyz, dtype=float).reshape(4))
    current = _free_base_dofs(entity)
    if current is not None:
        xyz = _closest_genesis_xyz(xyz, current[3:6])
    return np.concatenate([pos_a, xyz])


def _drive_hand_pose(
    entity: Any,
    pos: np.ndarray | list[float],
    quat_wxyz: np.ndarray | list[float],
) -> None:
    """PD-track the free base with Genesis-convention Euler targets."""
    be = getattr(entity, "_backend_entity", None)
    if be is None or not hasattr(be, "control_dofs_position"):
        entity.set_position(np.asarray(pos, dtype=float).reshape(3).tolist())
        entity.set_rotation(np.asarray(quat_wxyz, dtype=float).reshape(4).tolist())
        return
    q = _free_base_target(entity, pos, quat_wxyz)
    try:
        be.control_dofs_position(q.astype(np.float32), list(range(6)))
    except Exception:
        entity.set_position(q[:3].tolist())
        entity.set_rotation(np.asarray(quat_wxyz, dtype=float).reshape(4).tolist())


def _snap_free_base_pose(
    entity: Any,
    pos: np.ndarray | list[float],
    quat_wxyz: np.ndarray | list[float],
) -> None:
    """Air snap using quaternion qpos to avoid Euler gimbal lock."""
    entity.set_position(np.asarray(pos, dtype=float).reshape(3).tolist())
    entity.set_rotation(np.asarray(quat_wxyz, dtype=float).reshape(4).tolist())
    be = getattr(entity, "_backend_entity", None)
    zero = getattr(be, "zero_all_dofs_velocity", None) if be is not None else None
    if callable(zero):
        try:
            zero()
        except Exception:
            pass


def _configure_floating_hand_pd(
    entity: Any,
    finger_indices: list[int],
    *,
    base_kp: float = HAND_BASE_KP,
    base_kv: float = HAND_BASE_KV,
    rot_kp: float = HAND_BASE_ROT_KP,
    rot_kv: float = HAND_BASE_ROT_KV,
    finger_kp: float = HAND_FINGER_KP,
    finger_kv: float = HAND_FINGER_KV,
) -> None:
    """PD gains on free-base translation (0..2), rotation (3..5) and finger DOFs.

    Rotation needs its own gains: hand inertia is ~1000x smaller than its mass term,
    so translation gains applied to angles ring instead of tracking.
    """
    be = getattr(entity, "_backend_entity", None)
    if be is None or not hasattr(be, "set_dofs_kp"):
        return
    n = int(getattr(be, "n_dofs", 0) or 0)
    if n < 6:
        return
    kp = np.full(n, float(finger_kp), dtype=np.float64)
    kv = np.full(n, float(finger_kv), dtype=np.float64)
    kp[:3] = float(base_kp)
    kv[:3] = float(base_kv)
    kp[3:6] = float(rot_kp)
    kv[3:6] = float(rot_kv)
    for idx in finger_indices:
        i = int(idx)
        if 6 <= i < n:
            kp[i] = float(finger_kp)
            kv[i] = float(finger_kv)
    try:
        be.set_dofs_kp(kp, list(range(n)))
        be.set_dofs_kv(kv, list(range(n)))
    except Exception:
        pass


def _configure_free_pad_pd(
    entity: Any,
    *,
    kp: float = PAD_DOF_KP,
    kv: float = PAD_DOF_KV,
) -> None:
    """High-gain PD on free-floating pad DOFs so contact can fight the servo."""
    be = getattr(entity, "_backend_entity", None)
    if be is None or not hasattr(be, "set_dofs_kp"):
        return
    n = int(getattr(be, "n_dofs", 0) or 0)
    if n < 6:
        return
    idx = list(range(n))
    try:
        be.set_dofs_kp(np.full(n, float(kp), dtype=np.float64), idx)
        be.set_dofs_kv(np.full(n, float(kv), dtype=np.float64), idx)
    except Exception:
        pass


def _drive_free_pad_pose(
    entity: Any,
    pos: np.ndarray | list[float],
    quat_wxyz: np.ndarray | list[float],
) -> None:
    """PD-track pad pose with Genesis intrinsic-xyz Euler (same as the hand)."""
    _drive_hand_pose(entity, pos, quat_wxyz)


def apply_gripper_pad_target(
    entity,
    target: ShadowHandTarget,
    *,
    side: str = "right",
) -> None:
    """Drive a thin palm-pad box with the same root pose as the RH56 hand."""
    rotation = _APPLY_YAW180_Z @ _matrix_from_quat_wxyz(target.rotation_wxyz)
    if side == "left":
        rotation = rotation @ np.diag([-1.0, -1.0, 1.0])
    _drive_free_pad_pose(entity, target.position, _quat_wxyz(rotation))


def _make_weak_ref(obj: Any) -> Callable[[], Any]:
    """Return a zero-arg weakref accessor, falling back to strong ref for non-weakrefable mocks."""
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda o=obj: o


def _pending_wrenches_scene_matches(sim: Unisis, scene: Any) -> bool:
    scene_ref = getattr(sim, "_pending_example_wrenches_scene", None)
    if scene_ref is None:
        return False
    stored = scene_ref() if callable(scene_ref) else scene_ref
    return stored is scene


def _clear_pending_wrenches(sim: Unisis) -> None:
    """Discard queued Genesis external wrenches (e.g. on scene reset)."""
    pending = getattr(sim, "_pending_example_wrenches", None)
    if pending is not None:
        pending.clear()
    sim._pending_example_wrenches_scene = None


def _ensure_wrench_callbacks(sim: Unisis) -> None:
    """Register before-step flush and reset clear callbacks once (re-register if cleared)."""
    before_cbs = getattr(sim, "_before_step_callbacks", None)
    if before_cbs is not None:
        need_step_cb = _flush_pending_wrenches not in before_cbs
    else:
        need_step_cb = not getattr(sim, "_pending_example_wrenches_registered", False)
    if need_step_cb:
        sim.register_step_callback("before", _flush_pending_wrenches)

    if hasattr(sim, "register_reset_callback"):
        reset_cb = getattr(sim, "_pending_example_wrenches_reset_cb", None)
        if reset_cb is None:
            sim_ref = _make_weak_ref(sim)

            def _on_reset(ref: Callable[[], Any] = sim_ref) -> None:
                target = ref()
                if target is not None:
                    _clear_pending_wrenches(target)

            reset_cb = _on_reset
            sim._pending_example_wrenches_reset_cb = reset_cb
        reset_cbs = getattr(sim, "_reset_callbacks", None)
        if reset_cbs is not None:
            need_reset_cb = reset_cb not in reset_cbs
        else:
            need_reset_cb = not getattr(sim, "_pending_example_wrenches_registered", False)
        if need_reset_cb:
            sim.register_reset_callback(reset_cb)

    sim._pending_example_wrenches_registered = True


def _flush_pending_wrenches(sim: Unisis, _step_idx: int) -> None:
    """Apply queued Genesis external wrenches right before ``step_scene()``."""
    pending = getattr(sim, "_pending_example_wrenches", None)
    if not pending:
        sim._pending_example_wrenches_scene = None
        return
    wrenches = list(pending)
    pending.clear()
    scene = sim.get_scene()
    matched = _pending_wrenches_scene_matches(sim, scene)
    sim._pending_example_wrenches_scene = None
    if not matched or not getattr(scene, "is_built", True):
        return
    rigid_solver = getattr(getattr(scene, "sim", None), "rigid_solver", None)
    if rigid_solver is None:
        return
    import genesis as gs

    ref_com = gs.link_ref_frame.link_COM
    for link_idx, f in wrenches:
        rigid_solver.apply_links_external_wrench(
            force=np.array([f.tolist()], dtype=np.float64),
            links_idx=[link_idx],
            envs_idx=None,
            ref=ref_com,
            local=False,
        )


def _apply_entity_world_force(sim: Unisis, entity: Any, force_xyz: np.ndarray) -> None:
    """Apply a world-frame force on an entity root link (Genesis / Newton)."""
    be = getattr(entity, "_backend_entity", None)
    if be is None:
        return
    f = np.asarray(force_xyz, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(f)):
        return
    scene = sim.get_scene()
    # Genesis RigidEntity: queue until before-step callback so Unisis.step()'s
    # clear_scene_residual_state() does not wipe pre-step external wrenches.
    links = getattr(be, "links", None)
    if (
        links is not None
        and len(links) > 0
        and getattr(getattr(scene, "sim", None), "rigid_solver", None) is not None
    ):
        link_idx = getattr(links[0], "idx", None)
        if link_idx is None:
            return
        link_idx_int = int(link_idx)
        if link_idx_int < 0:
            return
        pending = getattr(sim, "_pending_example_wrenches", None)
        if pending is None:
            pending = []
            sim._pending_example_wrenches = pending
        if not _pending_wrenches_scene_matches(sim, scene):
            pending.clear()
            sim._pending_example_wrenches_scene = _make_weak_ref(scene)
        _ensure_wrench_callbacks(sim)
        pending.append((link_idx_int, f.copy()))
        return
    # Newton body force queue
    root = getattr(be, "_root_body_index", None)
    nscene = getattr(be, "_scene", None)
    if callable(root) and nscene is not None and hasattr(nscene, "queue_external_body_force"):
        bi = int(root())
        if bi >= 0:
            nscene.queue_external_body_force(bi, f)


def apply_inward_squeeze_forces(
    sim: Unisis,
    pads: dict[str, Any],
    box: Any,
    *,
    force_n: float = PAD_SQUEEZE_FORCE_N,
    reach_m: float = PAD_SQUEEZE_REACH_M,
) -> bool:
    """Push left pad toward box and right pad toward box (continuous clamp)."""
    if "left" not in pads or "right" not in pads or box is None:
        return False
    return apply_proxy_lists_squeeze_forces(
        sim,
        [pads["left"]],
        [pads["right"]],
        box,
        force_n=force_n,
        reach_m=reach_m,
        contact_half_m=0.5 * float(GRIPPER_PAD_SIZE[0]),
    )


def apply_proxy_lists_squeeze_forces(
    sim: Unisis,
    left_proxies: list[Any],
    right_proxies: list[Any],
    box: Any,
    *,
    force_n: float = PAD_SQUEEZE_FORCE_N,
    reach_m: float = PAD_SQUEEZE_REACH_M,
    contact_half_m: float | None = None,
) -> bool:
    """Franka-style clamp: every near left/right proxy gets inward force toward the box."""
    if not left_proxies or not right_proxies or box is None:
        return False
    box.update_from_backend()
    pb = np.asarray(box.get_pos(), dtype=float).reshape(3)
    half = (
        float(contact_half_m)
        if contact_half_m is not None
        else max(0.5 * float(PALM_PROXY_SIZE[0]), float(TIP_PROXY_RADIUS))
    )
    max_dist = 0.5 * float(BOX_SIZE_M) + half + float(reach_m)

    def _near(proxies: list[Any]) -> list[tuple[Any, np.ndarray]]:
        out: list[tuple[Any, np.ndarray]] = []
        for ent in proxies:
            ent.update_from_backend()
            p = np.asarray(ent.get_pos(), dtype=float).reshape(3)
            to = pb - p
            dist = float(np.linalg.norm(to))
            if dist <= max_dist and dist > 1e-6:
                out.append((ent, to / dist))
        return out

    left_near = _near(left_proxies)
    right_near = _near(right_proxies)
    if not left_near or not right_near:
        return False
    fl = float(force_n) / float(len(left_near))
    fr = float(force_n) / float(len(right_near))
    for ent, u in left_near:
        _apply_entity_world_force(sim, ent, u * fl)
    for ent, u in right_near:
        _apply_entity_world_force(sim, ent, u * fr)
    return True


def _add_gripper_pad(sim: Unisis, side: str, spawn: np.ndarray) -> Any:
    """Thin high-friction rectangle standing in for a parallel-jaw finger pad."""
    backend = str(getattr(sim, "_backend_name", SIM_BACKEND) or SIM_BACKEND).strip().lower()
    cfg: dict[str, Any] = {
        "id": f"GripperPad_{side}",
        "type": "box",
        "size": list(GRIPPER_PAD_SIZE),
        # Dynamic (not world-fixed) so external squeeze forces affect contact like
        # Franka finger DOF forces. Teleop still sets pose each frame.
        "fixed": False,
        "gravity_compensation": 1.0,
        "collision": True,
        "visualization": True,
        "friction": GRASP_FRICTION,
        "coup_friction": GRASP_FRICTION,
        "rho": 2000.0,
        "surface_color": GRIPPER_PAD_COLOR,
        "position": spawn.tolist(),
        "rotation": [1.0, 0.0, 0.0, 0.0],
    }
    if backend == "newton":
        cfg.update(
            {
                "friction": 1.5,
                "contact_ke": 8000.0,
                "contact_kd": 200.0,
                "contact_kf": 5000.0,
            }
        )
    return sim.add_entity(cfg)


def add_pcb_props_only(sim: Unisis) -> tuple[list[Any], Any]:
    """PCB table / board / pegs / cardboard box without the Franka arm."""
    backend = str(getattr(sim, "_backend_name", SIM_BACKEND) or SIM_BACKEND).strip().lower()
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
        soft = {"contact_ke": 2500.0, "contact_kd": 100.0, "friction": 0.55}
        table_cfg.update(soft)
        board_cfg.update(soft)
    sim.add_entity(table_cfg)
    sim.add_entity(board_cfg)
    cylinders: list[Any] = []
    for index, (x, y) in enumerate(CYLINDER_XY):
        cyl_cfg: dict[str, Any] = {
            "id": f"Cylinder_{index}",
            "type": "cylinder",
            "height": CYLINDER_HEIGHT,
            "radius": CYLINDER_RADIUS,
            "rho": TELEOP_CYLINDER_RHO,
            "friction": TELEOP_CYLINDER_FRICTION,
            "surface_color": [0.72, 0.74, 0.76],
            "position": [float(x), float(y), CYLINDER_Z],
            "rotation": [1, 0, 0, 0],
        }
        if backend == "newton":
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
    # Cardboard box centered between the two floating hands.
    box_cfg: dict[str, Any] = {
        "id": "CardboardBox",
        "type": "box",
        "size": [BOX_SIZE_M, BOX_SIZE_M, BOX_SIZE_M],
        "position": BOX_POS.tolist(),
        "rotation": [1, 0, 0, 0],
        "surface_color": BOX_COLOR,
        "rho": BOX_RHO,
        "friction": GRASP_FRICTION,
        "coup_friction": GRASP_FRICTION,
        "collision": True,
    }
    if backend == "newton":
        box_cfg.update(
            {
                "friction": 1.5,
                "contact_ke": 8000.0,
                "contact_kd": 200.0,
                "contact_kf": 5000.0,
            }
        )
    cardboard = sim.add_entity(box_cfg)
    return cylinders, cardboard


def _set_entity_friction(entity: Any, friction: float) -> None:
    """Set contact friction on every Genesis geom (entity-level setter does not exist)."""
    backend = getattr(entity, "_backend_entity", None)
    if backend is None:
        return
    mu = float(friction)
    for link in getattr(backend, "links", ()) or ():
        for geom in getattr(link, "geoms", ()) or ():
            setter = getattr(geom, "set_friction", None)
            if callable(setter):
                setter(mu)


def _harden_entity_contacts(entity: Any) -> None:
    """Stiff sol_params on every geom so kinematic teleop contacts are not mushy."""
    backend = getattr(entity, "_backend_entity", None)
    if backend is None:
        return
    params = list(HARD_SOL_PARAMS)
    for link in getattr(backend, "links", ()) or ():
        for geom in getattr(link, "geoms", ()) or ():
            setter = getattr(geom, "set_sol_params", None)
            if callable(setter):
                setter(params)


def _drive_kinematic_pose(entity: Any, pos: list[float], quat: list[float]) -> None:
    """Move a proxy: PD on free pads, hard set on fixed/kinematic proxies."""
    be = getattr(entity, "_backend_entity", None)
    if be is not None and int(getattr(be, "n_dofs", 0) or 0) >= 6:
        _drive_free_pad_pose(entity, pos, quat)
        return
    entity.set_position(pos)
    entity.set_rotation(quat)


def _link_world_pose(entity: Any, link_name: str) -> tuple[list[float], list[float]] | None:
    """Return (pos, quat_wxyz) for a named link (Genesis links or Newton body labels)."""
    backend = getattr(entity, "_backend_entity", None)
    if backend is not None:
        for link in getattr(backend, "links", ()) or ():
            name = str(getattr(link, "name", "") or "")
            if name != link_name and not name.endswith(link_name):
                continue
            pos = link.get_pos()
            quat = link.get_quat()
            if hasattr(pos, "detach"):
                pos = pos.detach().cpu().numpy()
            if hasattr(quat, "detach"):
                quat = quat.detach().cpu().numpy()
            pos = np.asarray(pos, dtype=float).reshape(-1)
            quat = np.asarray(quat, dtype=float).reshape(-1)
            return pos[:3].tolist(), quat[:4].tolist()
        names = getattr(backend, "_link_names", None) or []
        getter = getattr(backend, "get_link_world_pose", None)
        if names and callable(getter):
            for i, name in enumerate(names):
                short = str(name).split("/")[-1]
                if (
                    name == link_name
                    or short == link_name
                    or str(name).endswith(link_name)
                ):
                    link_local = -1 if i == 0 else i - 1
                    pos, quat = getter(link_local)
                    return list(pos[:3]), list(quat[:4])
    return None


def _add_hand_colliders(sim: Unisis, side: str, spawn: np.ndarray) -> list[tuple[Any, str]]:
    """Invisible fat primitives that do the real contact work for one hand."""
    backend = str(getattr(sim, "_backend_name", SIM_BACKEND) or SIM_BACKEND).strip().lower()
    colliders: list[tuple[Any, str]] = []
    palm_cfg: dict[str, Any] = {
        "id": f"PalmProxy_{side}",
        "type": "box",
        "size": list(PALM_PROXY_SIZE),
        "position": spawn.tolist(),
        "rotation": [1.0, 0.0, 0.0, 0.0],
        # Dynamic so squeeze forces work (Franka-style); pose still synced each frame.
        "fixed": False,
        "gravity_compensation": 1.0,
        "collision": True,
        "visualization": False,
        "friction": GRASP_FRICTION,
        "coup_friction": GRASP_FRICTION,
        "rho": 2000.0,
    }
    if backend == "newton":
        palm_cfg.update(
            {
                "friction": 1.5,
                "contact_ke": 8000.0,
                "contact_kd": 200.0,
                "contact_kf": 5000.0,
            }
        )
    palm = sim.add_entity(palm_cfg)
    colliders.append((palm, f"{side}_palm"))
    for suffix in TIP_LINK_SUFFIXES:
        tip_cfg: dict[str, Any] = {
            "id": f"TipProxy_{side}_{suffix}",
            "type": "sphere",
            "radius": TIP_PROXY_RADIUS,
            "position": spawn.tolist(),
            "rotation": [1.0, 0.0, 0.0, 0.0],
            # Same as palm pads: free + PD track so squeeze/contact can lift.
            "fixed": False,
            "gravity_compensation": 1.0,
            "collision": True,
            "visualization": False,
            "friction": GRASP_FRICTION,
            "coup_friction": GRASP_FRICTION,
            "rho": 2000.0,
        }
        if backend == "newton":
            tip_cfg.update(
                {
                    "friction": 1.5,
                    "contact_ke": 8000.0,
                    "contact_kd": 200.0,
                    "contact_kf": 5000.0,
                }
            )
        tip = sim.add_entity(tip_cfg)
        colliders.append((tip, f"{side}_{suffix}"))
    return colliders


def _sync_hand_colliders(
    colliders: list[tuple[Any, str]], hand: Any, side: str
) -> None:
    """Glue each proxy to its hand link: snap if lagged, then PD-track for contact."""
    for proxy, link_name in colliders:
        pose = _link_world_pose(hand, link_name)
        if pose is None and link_name.endswith("_palm"):
            pose = _link_world_pose(hand, f"{side}_hand_base")
        if pose is None:
            continue
        pos, quat = pose
        tgt = np.asarray(pos, dtype=float).reshape(3)
        quat_a = np.asarray(quat, dtype=float).reshape(4)
        try:
            proxy.update_from_backend()
            cur = np.asarray(proxy.get_pos(), dtype=float).reshape(3)
            lag = float(np.linalg.norm(cur - tgt))
        except Exception:
            lag = PROXY_SNAP_DIST_M + 1.0
        if lag > PROXY_SNAP_DIST_M:
            _snap_free_base_pose(proxy, tgt, quat_a)
        _drive_free_pad_pose(proxy, tgt, quat_a)


def _make_pose_calibrator(tracking_mode: str, side: str) -> RelativeFrankaPose:
    if tracking_mode == "palm":
        anchor = LEFT_SPAWN_POS if side == "left" else RIGHT_SPAWN_POS
        absolute = False
    else:
        anchor = SKELETON_ORIGIN
        absolute = True
    return RelativeFrankaPose(
        world_anchor=np.asarray(anchor, dtype=float).copy(),
        calibration=PCB_FRANKA_CALIBRATION,
        absolute=absolute,
    )


def run(
    port: int,
    hands: tuple[str, ...],
    *,
    gripper_pads: bool = False,
    build_props: Callable[[Unisis], dict[str, Any]] | None = None,
    left_spawn: np.ndarray | None = None,
    right_spawn: np.ndarray | None = None,
    camera_pos: tuple[float, float, float] | None = None,
    camera_lookat: tuple[float, float, float] | None = None,
    calibration: Any | None = None,
    skeleton_origin: np.ndarray | None = None,
) -> None:
    global LEFT_SPAWN_POS, RIGHT_SPAWN_POS, PCB_FRANKA_CALIBRATION, SKELETON_ORIGIN
    if left_spawn is not None:
        LEFT_SPAWN_POS = np.asarray(left_spawn, dtype=float).reshape(3)
    if right_spawn is not None:
        RIGHT_SPAWN_POS = np.asarray(right_spawn, dtype=float).reshape(3)
    if calibration is not None:
        PCB_FRANKA_CALIBRATION = calibration
    if skeleton_origin is not None:
        SKELETON_ORIGIN = np.asarray(skeleton_origin, dtype=float).reshape(3)
    cam_pos = CAMERA_POS if camera_pos is None else camera_pos
    cam_lookat = CAMERA_LOOKAT if camera_lookat is None else camera_lookat

    if not gripper_pads:
        for side, path in (("left", RH56DFX_LEFT_URDF), ("right", RH56DFX_RIGHT_URDF)):
            if side in hands and not path.is_file():
                raise FileNotFoundError(f"Inspire RH56DFX {side} URDF missing: {path}")

    backend = str(SIM_BACKEND).strip().lower() or "genesis"
    sim = Unisis(backend=backend, service=None, device=Device.CPU)
    sim.initialize()
    squeeze_target: Any | None
    if build_props is None:
        _cylinders, cardboard = add_pcb_props_only(sim)
        _register_snap_blockers(cardboard, _cylinders)
        squeeze_target = cardboard
        harden: list[Any] = []
        scene_label = "PCB"
    else:
        info = build_props(sim)
        squeeze_target = info.get("squeeze_target")
        harden = list(info.get("harden") or [])
        _register_snap_blocker_halves(list(info.get("blockers") or []))
        scene_label = str(info.get("scene_label") or "custom")
        cardboard = squeeze_target
        _cylinders = []

    entities: dict[str, Any] = {}
    hand_colliders: dict[str, list[tuple[Any, str]]] = {}
    joint_names: dict[str, list[str]] = {}
    joint_indices: dict[str, list[int]] = {}
    for side in hands:
        spawn = LEFT_SPAWN_POS if side == "left" else RIGHT_SPAWN_POS
        if gripper_pads:
            entities[side] = _add_gripper_pad(sim, side, spawn)
            hand_colliders[side] = []
            joint_names[side] = []
        else:
            urdf = RH56DFX_LEFT_URDF if side == "left" else RH56DFX_RIGHT_URDF
            entities[side] = sim.add_entity(
                {
                    "type": "urdf",
                    "file": str(urdf),
                    "position": spawn.tolist(),
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "fixed": False,
                    "robot": True,
                    "gravity_compensation": 1.0,
                    "batch_fixed_verts": True,
                    "merge_fixed_links": False,
                    "scale": HAND_SCALE,
                    "prioritize_urdf_material": True,
                    "collision": True,
                }
            )
            hand_colliders[side] = []
            joint_names[side] = list(rh56_finger_joints(side))

    # Newton/CPU: SolverMuJoCo on dual RH56 is heavy — keep iters modest and
    # decouple idle viewer FPS from physics; contact frames still step physics.
    scene_kwargs: dict[str, Any] = {}
    if backend == "newton":
        rigid = RigidOptionsConfig(
            iterations=20,
            ls_iterations=20,
            noslip_iterations=2,
            constraint_timeconst=CONTACT_TIMECONST,
            enable_collision=True,
            enable_joint_limit=True,
        )
        scene_kwargs["newton_solver"] = "mujoco"
        scene_kwargs["mujoco_njmax"] = 25000
        scene_kwargs["mujoco_nconmax"] = 100000
    else:
        # Keep max_collision_pairs near Genesis default (150); large values OOM.
        rigid = RigidOptionsConfig(
            iterations=150,
            ls_iterations=150,
            noslip_iterations=10,
            constraint_timeconst=CONTACT_TIMECONST,
            enable_collision=True,
            enable_joint_limit=True,
            enable_multi_contact=True,
            use_gjk_collision=True,
            max_collision_pairs=200,
        )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=cam_pos,
            camera_lookat=cam_lookat,
            camera_fov=45,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(
            dt=TELEOP_DT,
            gravity=(0.0, 0.0, -9.81),
            substeps=TELEOP_SUBSTEPS,
        ),
        rigid_options=rigid,
        show_viewer=True,
        enable_unity_sync=False,
        **scene_kwargs,
    )
    sim.build_scene(sync_entity_pose=True)
    if build_props is None:
        _set_entity_friction(cardboard, GRASP_FRICTION)
        _harden_entity_contacts(cardboard)
        for cyl in _cylinders:
            _set_entity_friction(cyl, TELEOP_CYLINDER_FRICTION)
            _harden_entity_contacts(cyl)
    else:
        for ent in harden:
            _set_entity_friction(ent, GRASP_FRICTION)
            _harden_entity_contacts(ent)
    for side, entity in entities.items():
        if gripper_pads:
            _set_entity_friction(entity, GRASP_FRICTION)
            _harden_entity_contacts(entity)
            _configure_free_pad_pd(entity)
        else:
            _set_entity_friction(entity, GRASP_FRICTION)
            _harden_entity_contacts(entity)
            joint_indices[side] = hand_joint_indices(entity, joint_names[side])
            _configure_floating_hand_pd(entity, joint_indices[side])
            entity.set_joint_gains(
                [HAND_FINGER_KP] * len(joint_indices[side]),
                [HAND_FINGER_KV] * len(joint_indices[side]),
                joint_indices[side],
            )

    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    receiver.bind(("127.0.0.1", port))
    receiver.setblocking(False)

    pose_calibrators = {
        side: _make_pose_calibrator("shoulder", side) for side in hands
    }
    pose_stabilizers = {side: StableShadowPose() for side in hands}
    last_tracking_mode = "shoulder"
    last_target = {side: 0.0 for side in hands}
    last_status = 0.0
    last_phys = 0.0
    # Step after hand updates to resolve proxy contacts; idle gravity runs at ~8 Hz.
    newton_idle_phys_period_s = 0.125
    mode_label = (
        f"gripper-pads={'+'.join(hands)}"
        if gripper_pads
        else f"RH56DFX hands={'+'.join(hands)}"
    )
    xyz_hint = (
        "XYZ aligned to Franka PCB teleop"
        if build_props is None
        else "XYZ aligned to Franka kitchen teleop"
    )
    extra = f"box_rho={BOX_RHO}; " if build_props is None else ""
    print(
        f"Floating {mode_label} on {scene_label}; "
        f"backend={backend}; UDP {port}; {extra}"
        f"source must be realsense-depth; {xyz_hint}"
        + (
            f"; squeeze={PAD_SQUEEZE_FORCE_N:.0f}N + PD proxies "
            f"(pads)"
            if gripper_pads
            else (
                "; free-base PD + mesh collision "
                + (
                    f"(squeeze={PAD_SQUEEZE_FORCE_N:.0f}N)"
                    if squeeze_target is not None
                    else ""
                )
            )
        )
        + (
            "; newton: physics on every hand update (idle viewer decoupled)"
            if backend == "newton"
            else ""
        ),
        flush=True,
    )
    reset_requested = [False]
    scene = sim.get_scene()
    viewer = getattr(scene, "viewer", None) if scene is not None else None
    if backend == "newton" and viewer is not None and hasattr(viewer, "set_reset_callback"):
        try:
            viewer.set_reset_callback(lambda: reset_requested.__setitem__(0, True))
            print("KEYBOARD (Newton): Z or viewer Reset = scene reset", flush=True)
        except Exception as exc:
            print(f"Newton Z-reset unavailable: {exc}", flush=True)
    if viewer is not None and hasattr(viewer, "register_keybinds"):
        try:
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            viewer.register_keybinds(
                # Genesis DefaultControls already owns Z/RELEASE=reset_camera; overwrite
                # so scene reset does not fight / fail registration.
                Keybind(
                    "reset_camera",
                    getattr(Key, RESET_KEY_NAME),
                    KeyAction.RELEASE,
                    callback=lambda: None,
                ),
                Keybind(
                    "reset_shadow_hand_pcb",
                    getattr(Key, RESET_KEY_NAME),
                    KeyAction.PRESS,
                    callback=lambda: reset_requested.__setitem__(0, True),
                ),
                overwrite=True,
            )
            print(f"KEYBOARD: {RESET_KEY_NAME}=reset scene to build-time state", flush=True)
        except Exception as exc:
            print(f"Genesis Z-reset unavailable: {exc}", flush=True)
    try:
        while True:
            if reset_requested[0]:
                reset_requested[0] = False
                sim.reset_scene()
                _HAND_CONTACT_LATCH.clear()
                for side in hands:
                    pose_calibrators[side] = _make_pose_calibrator(
                        last_tracking_mode, side
                    )
                    pose_stabilizers[side] = StableShadowPose()
                    last_target[side] = 0.0
                    if gripper_pads and side in entities:
                        # Hard snap pads to spawn and re-arm PD (clear stale force targets).
                        spawn = LEFT_SPAWN_POS if side == "left" else RIGHT_SPAWN_POS
                        entities[side].set_position(list(spawn))
                        entities[side].set_rotation([1.0, 0.0, 0.0, 0.0])
                        zero = getattr(entities[side], "zero_all_dofs_velocity", None)
                        if callable(zero):
                            try:
                                zero()
                            except Exception:
                                pass
                        _configure_free_pad_pd(entities[side])
                    elif not gripper_pads and side in entities:
                        spawn = LEFT_SPAWN_POS if side == "left" else RIGHT_SPAWN_POS
                        hand = entities[side]
                        _snap_free_base_pose(hand, spawn, [1.0, 0.0, 0.0, 0.0])
                        zeros = [0.0] * len(joint_indices.get(side, []))
                        if zeros:
                            hand.set_dofs_position(zeros, joint_indices[side])
                        zero = getattr(hand, "zero_all_dofs_velocity", None)
                        if callable(zero):
                            try:
                                zero()
                            except Exception:
                                pass
                        _configure_floating_hand_pd(hand, joint_indices[side])
                print("SCENE_RESET", flush=True)
            raw = None
            hands_updated = False
            try:
                while True:
                    raw, _ = receiver.recvfrom(65535)
            except BlockingIOError:
                pass
            if raw is not None:
                try:
                    packet = json.loads(raw)
                    control = packet.get("control", {})
                    if not isinstance(control, dict):
                        control = {}
                    tracking_mode = str(control.get("tracking_mode", "shoulder"))
                    if tracking_mode != last_tracking_mode:
                        pose_calibrators = {
                            side: _make_pose_calibrator(tracking_mode, side)
                            for side in hands
                        }
                        last_tracking_mode = tracking_mode
                        print(f"TRACKING_MODE={tracking_mode}", flush=True)
                    for side in hands:
                        root = packet_to_target_pcb(packet, side)
                        world_pos = franka_aligned_world_position(
                            packet, side, pose_calibrators[side]
                        )
                        if gripper_pads:
                            if root is None or world_pos is None:
                                combined = None
                            else:
                                combined = ShadowHandTarget(
                                    world_pos,
                                    np.asarray(root.rotation_wxyz, dtype=float).copy(),
                                    {},
                                )
                        else:
                            points = packet.get("hands", {}).get(side)
                            fingers = (
                                rh56_joints_from_points(
                                    np.asarray(points, dtype=float), side
                                )
                                if points is not None
                                else None
                            )
                            if (
                                root is not None
                                and world_pos is not None
                                and fingers is not None
                            ):
                                combined = ShadowHandTarget(
                                    world_pos,
                                    np.asarray(root.rotation_wxyz, dtype=float).copy(),
                                    fingers,
                                )
                            else:
                                combined = None
                        target = pose_stabilizers[side].update(combined)
                        if target is not None:
                            if gripper_pads:
                                apply_gripper_pad_target(
                                    entities[side], target, side=side
                                )
                            else:
                                apply_target_pcb(
                                    entities[side],
                                    target,
                                    joint_indices[side],
                                    joint_names[side],
                                    side=side,
                                    colliders=hand_colliders[side],
                                )
                            last_target[side] = time.monotonic()
                            hands_updated = True
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    pass
            now = time.monotonic()
            if now - last_status > 1.0:
                active = [
                    side for side in hands if now - last_target[side] < 0.4
                ]
                status = (
                    f"REAL DEPTH ACTIVE ({'+'.join(active)})"
                    if active
                    else "IDLE"
                )
                print(status, flush=True)
                last_status = now
            squeezing = False
            if (
                squeeze_target is not None
                and "left" in entities
                and "right" in entities
            ):
                if gripper_pads:
                    squeezing = apply_inward_squeeze_forces(sim, entities, squeeze_target)
                else:
                    squeezing = apply_proxy_lists_squeeze_forces(
                        sim,
                        [entities["left"]],
                        [entities["right"]],
                        squeeze_target,
                        contact_half_m=0.08,
                    )
            t0 = time.monotonic()
            if backend == "newton":
                need_phys = (
                    hands_updated
                    or squeezing
                    or (now - last_phys >= newton_idle_phys_period_s)
                )
                if need_phys:
                    sim.step(physics=True)
                    last_phys = time.monotonic()
                else:
                    sim.step(physics=False)
            else:
                sim.step()
            leftover = TELEOP_DT - (time.monotonic() - t0)
            if leftover > 0.0:
                time.sleep(leftover)
    finally:
        receiver.close()
        sim.stop_sync()
        sim.close_scene()



def _entity_world_z(entity: Any) -> float:
    entity.update_from_backend()
    pos = np.asarray(entity.get_pos(), dtype=float).reshape(-1)
    return float(pos[2])


def _lerp_pad_poses(
    left: Any,
    right: Any,
    start_l: np.ndarray,
    start_r: np.ndarray,
    end_l: np.ndarray,
    end_r: np.ndarray,
    sim: Unisis,
    steps: int,
    *,
    cardboard: Any | None = None,
    pads: dict[str, Any] | None = None,
    squeeze: bool = False,
    log_every: int = 25,
    phase: str = "",
) -> None:
    quat = [1.0, 0.0, 0.0, 0.0]
    for i in range(1, steps + 1):
        alpha = float(i) / float(steps)
        pl = (1.0 - alpha) * start_l + alpha * end_l
        pr = (1.0 - alpha) * start_r + alpha * end_r
        _drive_free_pad_pose(left, pl, quat)
        _drive_free_pad_pose(right, pr, quat)
        if squeeze and cardboard is not None and pads is not None:
            apply_inward_squeeze_forces(sim, pads, cardboard)
        sim.step()
        if cardboard is not None and (i % log_every == 0 or i == steps):
            z = _entity_world_z(cardboard)
            print(
                f"AUTO[{phase}] step={i}/{steps} box_z={z:.4f} "
                f"L=[{pl[0]:.3f},{pl[1]:.3f},{pl[2]:.3f}] "
                f"R=[{pr[0]:.3f},{pr[1]:.3f},{pr[2]:.3f}]",
                flush=True,
            )


def run_auto_pinch_lift(*, show_viewer: bool = False) -> bool:
    """Scripted parallel-jaw pad pinch+lift (no RealSense). Returns True if box lifts."""
    backend = str(SIM_BACKEND).strip().lower() or "genesis"
    hands = HAND_SIDES
    sim = Unisis(backend=backend, service=None, device=Device.CPU)
    sim.initialize()
    _cylinders, cardboard = add_pcb_props_only(sim)
    entities: dict[str, Any] = {}
    for side in hands:
        spawn = LEFT_SPAWN_POS if side == "left" else RIGHT_SPAWN_POS
        entities[side] = _add_gripper_pad(sim, side, spawn)

    scene_kwargs: dict[str, Any] = {}
    if backend == "newton":
        rigid = RigidOptionsConfig(
            iterations=20,
            ls_iterations=20,
            noslip_iterations=2,
            constraint_timeconst=CONTACT_TIMECONST,
            enable_collision=True,
            enable_joint_limit=True,
        )
        scene_kwargs.update(
            newton_solver="mujoco",
            mujoco_njmax=25000,
            mujoco_nconmax=100000,
        )
    else:
        rigid = RigidOptionsConfig(
            iterations=150,
            ls_iterations=150,
            noslip_iterations=10,
            constraint_timeconst=CONTACT_TIMECONST,
            enable_collision=True,
            enable_joint_limit=True,
        )
    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=CAMERA_POS,
            camera_lookat=CAMERA_LOOKAT,
            camera_fov=45,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=TELEOP_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=rigid,
        show_viewer=show_viewer,
        enable_unity_sync=False,
        **scene_kwargs,
    )
    sim.build_scene(sync_entity_pose=True)
    _set_entity_friction(cardboard, GRASP_FRICTION)
    _harden_entity_contacts(cardboard)
    for cyl in _cylinders:
        _set_entity_friction(cyl, TELEOP_CYLINDER_FRICTION)
        _harden_entity_contacts(cyl)
    for side in hands:
        _set_entity_friction(entities[side], GRASP_FRICTION)
        _harden_entity_contacts(entities[side])
        _configure_free_pad_pd(entities[side])

    left, right = entities["left"], entities["right"]
    cx, cy, cz = [float(x) for x in BOX_POS]
    half = 0.5 * float(BOX_SIZE_M)
    pad_hx = 0.5 * float(GRIPPER_PAD_SIZE[0])
    open_gap = 0.05
    squeeze = 0.015
    lift_m = 0.12
    settle_steps = 60
    hold_steps = 120

    spawn_l = np.asarray(LEFT_SPAWN_POS, dtype=float).copy()
    spawn_r = np.asarray(RIGHT_SPAWN_POS, dtype=float).copy()
    open_l = np.array([cx - half - pad_hx - open_gap, cy, cz], dtype=float)
    open_r = np.array([cx + half + pad_hx + open_gap, cy, cz], dtype=float)
    pinch_l = np.array([cx - half - pad_hx + squeeze, cy, cz], dtype=float)
    pinch_r = np.array([cx + half + pad_hx - squeeze, cy, cz], dtype=float)
    lift_l = pinch_l + np.array([0.0, 0.0, lift_m], dtype=float)
    lift_r = pinch_r + np.array([0.0, 0.0, lift_m], dtype=float)

    z0 = _entity_world_z(cardboard)
    print(
        f"AUTO_PINCH_LIFT start backend={backend} box_size={BOX_SIZE_M:.3f} "
        f"box_rho={BOX_RHO} box_z0={z0:.4f} center=[{cx:.3f},{cy:.3f},{cz:.3f}] "
        f"pd_kp={PAD_DOF_KP} squeeze_N={PAD_SQUEEZE_FORCE_N}",
        flush=True,
    )

    for i in range(settle_steps):
        sim.step()
        if i % 20 == 0 or i + 1 == settle_steps:
            print(
                f"AUTO[settle] step={i+1}/{settle_steps} "
                f"box_z={_entity_world_z(cardboard):.4f}",
                flush=True,
            )
    z_settle = _entity_world_z(cardboard)
    # Use the settled box center for the pad targets.
    for arr in (open_l, open_r, pinch_l, pinch_r, lift_l, lift_r):
        arr[2] = z_settle
    lift_l[2] = z_settle + lift_m
    lift_r[2] = z_settle + lift_m
    print(
        f"AUTO retarget pads to settled box_z={z_settle:.4f}; "
        f"pinch_L_x={pinch_l[0]:.4f} pinch_R_x={pinch_r[0]:.4f}",
        flush=True,
    )

    pads = {"left": left, "right": right}
    _lerp_pad_poses(
        left, right, spawn_l, spawn_r, open_l, open_r, sim,
        steps=80, cardboard=cardboard, pads=pads, phase="approach",
    )
    _lerp_pad_poses(
        left, right, open_l, open_r, pinch_l, pinch_r, sim,
        steps=60, cardboard=cardboard, pads=pads, squeeze=True,
        phase="pinch", log_every=10,
    )
    for i in range(40):
        _drive_free_pad_pose(left, pinch_l, [1.0, 0.0, 0.0, 0.0])
        _drive_free_pad_pose(right, pinch_r, [1.0, 0.0, 0.0, 0.0])
        apply_inward_squeeze_forces(sim, pads, cardboard)
        sim.step()
        if i % 10 == 0 or i + 1 == 40:
            print(
                f"AUTO[squeeze] step={i+1}/40 box_z={_entity_world_z(cardboard):.4f}",
                flush=True,
            )
    z_pinch = _entity_world_z(cardboard)

    _lerp_pad_poses(
        left, right, pinch_l, pinch_r, lift_l, lift_r, sim,
        steps=100, cardboard=cardboard, pads=pads, squeeze=True,
        phase="lift", log_every=10,
    )
    z_samples: list[float] = []
    for i in range(hold_steps):
        _drive_free_pad_pose(left, lift_l, [1.0, 0.0, 0.0, 0.0])
        _drive_free_pad_pose(right, lift_r, [1.0, 0.0, 0.0, 0.0])
        apply_inward_squeeze_forces(sim, pads, cardboard)
        sim.step()
        z = _entity_world_z(cardboard)
        z_samples.append(z)
        if i % 20 == 0 or i + 1 == hold_steps:
            print(f"AUTO[hold] step={i+1}/{hold_steps} box_z={z:.4f}", flush=True)

    z_end = float(np.mean(z_samples[-30:])) if z_samples else _entity_world_z(cardboard)
    lift_delta = z_end - z_settle
    success = lift_delta >= 0.06 and z_end >= (z_settle + 0.05)
    print(
        f"AUTO_RESULT success={success} z_settle={z_settle:.4f} z_pinch={z_pinch:.4f} "
        f"z_end={z_end:.4f} lift_delta={lift_delta:.4f} "
        f"(need lift_delta>=0.06 and hold above settle+0.05)",
        flush=True,
    )
    sim.stop_sync()
    sim.close_scene()
    return bool(success)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Floating Inspire RH56DFX dual-hand teleop on the PCB scene"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--hand",
        choices=("left", "right", "both"),
        default="both",
        help="Which RH56DFX hand(s) / pads to drive (default: both)",
    )
    parser.add_argument(
        "--gripper-pads",
        action="store_true",
        help=(
            "Replace dexterous hands with thin high-friction rectangular pads "
            "(parallel-jaw style) driven by hand root pose"
        ),
    )
    parser.add_argument(
        "--auto-pinch-lift",
        action="store_true",
        help=(
            "No teleop: script two gripper pads to pinch the box sides and lift; "
            "logs box_z and prints AUTO_RESULT (implies pads, no viewer)"
        ),
    )
    args = parser.parse_args()
    if args.auto_pinch_lift:
        ok = run_auto_pinch_lift(show_viewer=False)
        raise SystemExit(0 if ok else 1)
    hands = HAND_SIDES if args.hand == "both" else (args.hand,)
    run(args.port, hands, gripper_pads=bool(args.gripper_pads))


if __name__ == "__main__":
    main()
