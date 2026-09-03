"""Measured RealSense RGB-D upper-body/hand retargeting for Franka FR3.

This module is deliberately independent from the Shadow Hand retargeter.  A
Franka has seven arm joints but a six-dimensional TCP task, so a human elbow
is represented as an IK posture preference rather than a direct joint-angle
assignment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-7 else None


def _quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.array([
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ])
    else:
        index = int(np.argmax(np.diag(matrix)))
        next_index, last_index = (index + 1) % 3, (index + 2) % 3
        scale = 2.0 * np.sqrt(1.0 + matrix[index, index] - matrix[next_index, next_index] - matrix[last_index, last_index])
        quaternion = np.zeros(4)
        quaternion[index + 1] = 0.25 * scale
        quaternion[0] = (matrix[last_index, next_index] - matrix[next_index, last_index]) / scale
        quaternion[next_index + 1] = (matrix[next_index, index] + matrix[index, next_index]) / scale
        quaternion[last_index + 1] = (matrix[last_index, index] + matrix[index, last_index]) / scale
    return quaternion / max(float(np.linalg.norm(quaternion)), 1e-12)


def _matrix_from_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=float)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    start = np.asarray(first, dtype=float)
    end = np.asarray(second, dtype=float)
    dot = float(np.clip(np.dot(start, end), -1.0, 1.0))
    if dot < 0.0:
        end, dot = -end, -dot
    if dot > 0.9995:
        result = start + fraction * (end - start)
        return result / max(float(np.linalg.norm(result)), 1e-12)
    angle = float(np.arccos(dot))
    result = (np.sin((1.0 - fraction) * angle) * start + np.sin(fraction * angle) * end) / np.sin(angle)
    return result / max(float(np.linalg.norm(result)), 1e-12)


@dataclass(frozen=True)
class FrankaTeleopCalibration:
    """Camera-to-robot convention and bounded FR3 TCP workspace in metres.

    Live packets: +X screen-right, +Y up, +Z away.  Franka/Genesis: +X forward,
    +Y left, +Z up — same rotation as the G1 teleop path.

    Height / reach policy (important for raised or offset LIBERO mounts):
    - ``franka_base_xy`` is the world XY of the pedestal column (same as IK yaw pivot).
    - ``franka_base_z`` is the world-Z of the Franka body bottom / fixed-base mount.
    - ``workspace_low`` / ``workspace_high`` are offsets from that base frame:
      world TCP = base + relative, i.e. world_x = base_x + rel_x, same for Y and Z.
    - Floor-mounted demos leave all base components at zero so relative equals world.
    """

    camera_to_robot: np.ndarray = field(default_factory=lambda: np.array([
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]))
    position_scale: np.ndarray = field(default_factory=lambda: np.array([1.8, 1.8, 1.6]))
    # Pedestal column in world XY and body-bottom height in world Z (zeros = floor mount).
    franka_base_xy: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    franka_base_z: float = 0.0
    # TCP workspace offsets from the pedestal base (not absolute world coordinates).
    workspace_low: np.ndarray = field(default_factory=lambda: np.array([0.08, -0.50, 0.16]))
    workspace_high: np.ndarray = field(default_factory=lambda: np.array([0.90, 0.50, 0.90]))
    # RGB image-Y maps TCP height to base_z + lerp(reach_z_low_rel, reach_z_high_rel).
    reach_z_low_rel: float = 0.18
    reach_z_high_rel: float = 0.88
    min_gripper_width: float = 0.0
    max_gripper_width: float = 0.080
    max_reach_m: float = 0.85
    # Normalized hand-openness endpoints mapped to gripper span (0 closed, 1 open).
    gripper_openness_closed: float = 0.10
    gripper_openness_open: float = 0.75
    # Packet/normalized openness: fully shut at or below this, fully open at or above snap-open.
    gripper_snap_closed_threshold: float = 0.22
    gripper_snap_open_threshold: float = 0.45

    def world_workspace_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return clip bounds in world metres (all axes shifted by the pedestal base)."""
        low = np.asarray(self.workspace_low, dtype=float).copy()
        high = np.asarray(self.workspace_high, dtype=float).copy()
        base_xy = np.asarray(self.franka_base_xy, dtype=float).reshape(2)
        base_z = float(self.franka_base_z)
        low[0] += base_xy[0]
        high[0] += base_xy[0]
        low[1] += base_xy[1]
        high[1] += base_xy[1]
        low[2] += base_z
        high[2] += base_z
        return low, high


def franka_teleop_calibration_for_mount(
    base_xy: np.ndarray | list[float],
    base_z: float,
) -> FrankaTeleopCalibration:
    """Pick RGB reach windows for floor-mounted vs table-mounted Franka bases.

    Both demos share the same ``apply_palm_image_*`` functions.  The floor
    example mounts the arm on the ground with a low box table (~0.18 m), so
    image bottom maps to ``reach_z_low_rel=0.18``.  LIBERO kitchen scenes bolt
    the arm onto the tabletop (~0.82 m); the same 0.18 m offset would leave
    the TCP hovering 18 cm above the dishes, which feels like the hand is at
    the camera bottom while the gripper stays in mid-air.  Table mounts therefore
    use a near-zero low reach and a wider lateral workspace.
    """
    base_xy = np.asarray(base_xy, dtype=float).reshape(2)
    base_z = float(base_z)
    if base_z > 0.35:
        return FrankaTeleopCalibration(
            franka_base_xy=base_xy,
            franka_base_z=base_z,
            workspace_low=np.array([0.08, -0.65, 0.02]),
            workspace_high=np.array([0.90, 0.65, 0.58]),
            reach_z_low_rel=0.02,
            reach_z_high_rel=0.55,
        )
    return FrankaTeleopCalibration(
        franka_base_xy=base_xy,
        franka_base_z=base_z,
        reach_z_low_rel=0.18,
        reach_z_high_rel=0.88,
    )


def clip_franka_position_to_workspace(position: np.ndarray, calibration: FrankaTeleopCalibration) -> np.ndarray:
    """Clip a world-frame TCP position; limits are relative to the Franka pedestal base."""
    low, high = calibration.world_workspace_bounds()
    return np.clip(np.asarray(position, dtype=float), low, high)


_FINGERTIP_INDICES = (4, 8, 12, 16, 20)
_PALM_LANDMARKS = (0, 5, 9, 13, 17)


def hand_openness_ratio(points: np.ndarray) -> float | None:
    """Thumb versus the other fingertips: 0 = pinched, 1 = spread."""
    hand = np.asarray(points, dtype=float)
    if hand.shape != (21, 3) or not np.all(np.isfinite(hand)):
        return None
    palm_width = float(np.linalg.norm(hand[5] - hand[17]))
    if palm_width < 1e-6:
        return None
    thumb = hand[4]
    other_tips = hand[[8, 12, 16, 20]]
    thumb_span = float(np.mean(np.linalg.norm(other_tips - thumb, axis=1))) / palm_width
    pinch = float(np.linalg.norm(hand[4] - hand[8])) / palm_width
    combined = 0.65 * pinch + 0.35 * thumb_span
    return float(np.clip((combined - 0.20) / 0.90, 0.0, 1.0))


def live_camera_point(point: np.ndarray) -> np.ndarray:
    """Camera metres from the upright selfie-mirrored RealSense demo packet."""
    return np.asarray(point, dtype=float).copy()


def robot_relative_from_camera(point: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Map a camera-space point into Franka shoulder-relative metres.

    ``camera_aligned_hand`` deprojects mirrored RGB landmarks, so screen-right
    motion decreases packet +X.  The base rotation maps that to robot +Y (left);
    flip lateral here so the arm follows the RGB overlay left/right.
    """
    relative = np.asarray(transform, dtype=float) @ live_camera_point(point)
    relative[1] *= -1.0
    return relative


def live_camera_points(points: np.ndarray) -> np.ndarray:
    """Apply :func:`live_camera_point` to every row of a landmark array."""
    array = np.asarray(points, dtype=float).copy()
    if array.ndim == 1:
        return live_camera_point(array)
    return np.stack([live_camera_point(row) for row in array], axis=0)


def camera_point_to_franka_world(point: np.ndarray, origin: np.ndarray, transform: np.ndarray | None = None) -> np.ndarray:
    matrix = np.asarray(transform if transform is not None else FrankaTeleopCalibration().camera_to_robot, dtype=float)
    return np.asarray(origin, dtype=float) + robot_relative_from_camera(point, matrix)


@dataclass(frozen=True)
class FrankaHandTarget:
    position: np.ndarray
    rotation_wxyz: np.ndarray
    gripper_width: float
    elbow_preference: float


def apply_franka_vertical_offset(
    target: FrankaHandTarget | None,
    vertical_offset_m: float,
    calibration: FrankaTeleopCalibration,
) -> FrankaHandTarget | None:
    """Apply the UI slider in robot metres after relative scaling and anchoring."""
    if target is None or not np.isfinite(vertical_offset_m):
        return None
    position = np.asarray(target.position, dtype=float).copy()
    position[2] += float(vertical_offset_m)
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


def apply_palm_image_height(
    target: FrankaHandTarget | None,
    image_y: float | None,
    calibration: FrankaTeleopCalibration,
) -> FrankaHandTarget | None:
    """Map RGB image Y (0 top, 1 bottom) onto TCP height above the Franka base.

    The mapped Z is *relative to* ``calibration.franka_base_z`` (pedestal /
    body-bottom mount), not absolute world ground.  Frame bottom stays near
    table height above that base; frame top stretches upward so a raised hand
    can lift the TCP.  Do not hard-code world Z here — raised LIBERO tables
    only work when callers set ``franka_base_z`` to the mount height.
    """
    if target is None or image_y is None or not np.isfinite(image_y):
        return target
    position = np.asarray(target.position, dtype=float).copy()
    image_y = float(np.clip(image_y, 0.0, 1.0))
    base_z = float(calibration.franka_base_z)
    z_low_rel = float(calibration.reach_z_low_rel)
    z_high_rel = float(calibration.reach_z_high_rel)
    position[2] = base_z + z_high_rel + image_y * (z_low_rel - z_high_rel)
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


def apply_palm_image_lateral(
    target: FrankaHandTarget | None,
    image_x: float | None,
    calibration: FrankaTeleopCalibration,
) -> FrankaHandTarget | None:
    """Map RGB wrist X (0 frame-left, 1 frame-right) onto robot ±Y about the base column."""
    if target is None or image_x is None or not np.isfinite(image_x):
        return target
    position = np.asarray(target.position, dtype=float).copy()
    base_y = float(np.asarray(calibration.franka_base_xy, dtype=float).reshape(-1)[1])
    lateral_span = float(calibration.workspace_high[1] - calibration.workspace_low[1])
    position[1] = base_y + (0.5 - float(np.clip(image_x, 0.0, 1.0))) * lateral_span
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


def apply_palm_depth_forward(
    target: FrankaHandTarget | None,
    depth_m: float | None,
    calibration: FrankaTeleopCalibration,
) -> FrankaHandTarget | None:
    """Map measured RealSense palm depth (metres, smaller = closer) onto Franka +X reach.

    Forward reach is expressed relative to ``franka_base_xy[0]`` (pedestal column),
    not absolute world X.  Without that offset a LIBERO arm mounted at x=-0.66 would
    be driven to the same absolute 0.26–0.90 m band as the floor demo and appear
    stuck at max extension.
    """
    if target is None or depth_m is None or not np.isfinite(depth_m) or depth_m <= 0.0:
        return target
    close_m, far_m = 0.12, 0.58
    base_x = float(np.asarray(calibration.franka_base_xy, dtype=float).reshape(-1)[0])
    # Hand close to the camera -> arm more extended along +X from the pedestal.
    forward_near_rel = float(calibration.workspace_high[0])
    forward_far_rel = 0.26
    blend = float(np.clip((depth_m - close_m) / (far_m - close_m), 0.0, 1.0))
    position = np.asarray(target.position, dtype=float).copy()
    position[0] = base_x + forward_near_rel + blend * (forward_far_rel - forward_near_rel)
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


def nudge_franka_target_planar(
    target: FrankaHandTarget,
    column_xy: np.ndarray,
    delta_angle_rad: float,
    calibration: FrankaTeleopCalibration,
    *,
    fallback_radius_m: float = 0.38,
) -> FrankaHandTarget:
    """Rotate the TCP horizontally about the robot-base column, keeping planar radius."""
    position = np.asarray(target.position, dtype=float).copy()
    base = np.asarray(column_xy, dtype=float).reshape(2)
    offset = position[:2] - base
    radius = float(np.linalg.norm(offset))
    angle = float(np.arctan2(offset[1], offset[0])) if radius >= 0.04 else 0.0
    if radius < 0.04:
        radius = float(fallback_radius_m)
    angle += float(delta_angle_rad)
    position[0] = base[0] + radius * float(np.cos(angle))
    position[1] = base[1] + radius * float(np.sin(angle))
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


def nudge_franka_target_vertical(
    target: FrankaHandTarget,
    delta_z: float,
    calibration: FrankaTeleopCalibration,
) -> FrankaHandTarget:
    """Nudge TCP height in world +Z (metres)."""
    position = np.asarray(target.position, dtype=float).copy()
    position[2] += float(delta_z)
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


_SNAP_APPROACH_AXES = {
    "down": np.array([0.0, 0.0, -1.0]),
    "up": np.array([0.0, 0.0, 1.0]),
    "left": np.array([0.0, 1.0, 0.0]),
    "right": np.array([0.0, -1.0, 0.0]),
    "forward": np.array([1.0, 0.0, 0.0]),
}


def _snap_approach_axis(vector: np.ndarray) -> np.ndarray:
    unit_vector = _unit(vector)
    if unit_vector is None:
        return _SNAP_APPROACH_AXES["down"].copy()
    return max(_SNAP_APPROACH_AXES.values(), key=lambda axis: float(np.dot(unit_vector, axis))).copy()


def _frame_from_approach(approach: np.ndarray) -> np.ndarray:
    """Build a gripper frame whose +Z is the snapped approach axis."""
    z_axis = _unit(approach)
    if z_axis is None:
        z_axis = _SNAP_APPROACH_AXES["down"].copy()
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(z_axis, reference))) > 0.85:
        reference = np.array([0.0, 1.0, 0.0])
    x_axis = _unit(np.cross(reference, z_axis))
    if x_axis is None:
        x_axis = _unit(np.cross(np.array([0.0, 1.0, 0.0]), z_axis))
    if x_axis is None:
        x_axis = np.array([1.0, 0.0, 0.0])
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def _palm_across_camera(points: np.ndarray) -> np.ndarray:
    """Index-to-pinky MCP spans the palm; wrist roll rotates this in the approach plane."""
    return np.asarray(points[5] - points[17], dtype=float)


def fold_angle_to_nearest(angle: float, reference: float, *, period: float) -> float:
    """Return ``angle + k * period`` (integer k) closest to ``reference``.

    A parallel-jaw gripper is physically invariant under a half turn about its
    approach axis, so the measured roll is only defined modulo pi.  Folding to
    the representative nearest the previous command removes the 180-degree
    flips that appear when the index/pinky palm span swaps sign, and keeps the
    tracked angle continuous for filtering (no wrap discontinuity).
    """
    half = 0.5 * float(period)
    return float(reference + ((float(angle) - float(reference) + half) % float(period)) - half)


def orthonormal_basis_for_axis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u, v, a)``: a right-handed basis whose third vector is ``axis``.

    ``u``/``v`` span the plane orthogonal to the approach axis and act as the
    fixed angular reference for the locked wrist roll.  The seed axis is the
    world axis least aligned with ``axis``, which keeps the cross products well
    conditioned for every cardinal approach direction.
    """
    a = _unit(np.asarray(axis, dtype=float))
    if a is None:
        a = _SNAP_APPROACH_AXES["down"].copy()
    seed = np.eye(3)[int(np.argmin(np.abs(a)))]
    u = _unit(np.cross(seed, a))
    if u is None:
        u = _unit(np.cross(np.array([0.0, 1.0, 0.0]), a)) or np.array([1.0, 0.0, 0.0])
    v = np.cross(a, u)
    return u, v, a


class LockedWristRoll:
    """Track the single roll degree of freedom left after the approach axis is locked.

    Once the approach axis ``a`` is frozen, the reachable tool orientations form
    the one-parameter subgroup ``R(theta) = [u cos t + v sin t, a x x, a]``.  So
    instead of rebuilding a full frame from noisy landmarks every packet (which
    is ill conditioned whenever the palm span nears ``a``, and which cannot be
    filtered without wrap artefacts), this class estimates the scalar angle
    ``theta`` in the fixed ``(u, v)`` basis and filters *that*:

    1. project the palm span into the plane orthogonal to ``a``;
    2. reject the measurement when the projection is too short to define an
       angle (``|w_perp| / |w|`` is the sine of the palm-versus-axis angle, so
       the angular noise grows like its inverse) and hold the last command;
    3. fold the raw angle modulo pi to the representative nearest the current
       command (jaw symmetry, see :func:`fold_angle_to_nearest`);
    4. apply a deadband, a dt-correct one-pole filter and a slew-rate limit;
    5. rebuild the frame analytically, which is orthonormal by construction.
    """

    def __init__(
        self,
        *,
        min_projection_ratio: float = 0.30,
        deadband_rad: float = float(np.deg2rad(1.5)),
        time_constant_s: float = 0.06,
        max_rate_rad_s: float = float(np.deg2rad(200.0)),
    ) -> None:
        self.min_projection_ratio = float(min_projection_ratio)
        self.deadband_rad = float(deadband_rad)
        self.time_constant_s = float(time_constant_s)
        self.max_rate_rad_s = float(max_rate_rad_s)
        self._axis: np.ndarray | None = None
        self._u = np.array([1.0, 0.0, 0.0])
        self._v = np.array([0.0, 1.0, 0.0])
        self._angle = 0.0

    @property
    def angle_rad(self) -> float:
        return float(self._angle)

    def release(self) -> None:
        """Forget the locked axis so the next lock seeds from the live palm."""
        self._axis = None

    def frame(self) -> np.ndarray:
        """Rebuild the tool frame for the current filtered roll angle."""
        axis = self._axis if self._axis is not None else _SNAP_APPROACH_AXES["down"]
        x_axis = np.cos(self._angle) * self._u + np.sin(self._angle) * self._v
        y_axis = np.cross(axis, x_axis)
        return np.column_stack((x_axis, y_axis, axis))

    def _measure(self, across_robot: np.ndarray | None) -> float | None:
        if across_robot is None or self._axis is None:
            return None
        across = np.asarray(across_robot, dtype=float)
        length = float(np.linalg.norm(across))
        if not np.all(np.isfinite(across)) or length < 1e-9:
            return None
        perpendicular = across - float(np.dot(across, self._axis)) * self._axis
        if float(np.linalg.norm(perpendicular)) / length < self.min_projection_ratio:
            return None
        return float(np.arctan2(np.dot(perpendicular, self._v), np.dot(perpendicular, self._u)))

    def update(self, approach: np.ndarray, across_robot: np.ndarray | None, dt: float | None) -> np.ndarray:
        axis = _unit(np.asarray(approach, dtype=float))
        if axis is None:
            axis = _SNAP_APPROACH_AXES["down"].copy()
        if self._axis is None or float(np.dot(axis, self._axis)) < 0.999:
            self._u, self._v, self._axis = orthonormal_basis_for_axis(axis)
            # Seed from the live palm so engaging the lock never snaps the tool.
            seeded = self._measure(across_robot)
            self._angle = 0.0 if seeded is None else seeded
            return self.frame()
        measured = self._measure(across_robot)
        if measured is None:
            return self.frame()
        # Jaw symmetry: keep the representative continuous with the command.
        target = fold_angle_to_nearest(measured, self._angle, period=np.pi)
        error = target - self._angle
        if abs(error) <= self.deadband_rad:
            return self.frame()
        error -= float(np.sign(error)) * self.deadband_rad
        step_dt = max(float(dt) if dt is not None and np.isfinite(dt) else 0.0, 0.0)
        # One-pole response is defined by a time constant, so behaviour does not
        # change with packet rate; the slew limit bounds commanded wrist speed
        # so IK never receives a step it cannot track.
        blend = 1.0 - float(np.exp(-step_dt / max(self.time_constant_s, 1e-4))) if step_dt > 0.0 else 1.0
        delta = blend * error
        max_delta = self.max_rate_rad_s * step_dt if step_dt > 0.0 else abs(delta)
        self._angle += float(np.clip(delta, -max_delta, max_delta))
        return self.frame()


def _frame_from_approach_and_palm(approach: np.ndarray, across_robot: np.ndarray | None) -> np.ndarray:
    """Lock tool +Z to ``approach`` and tool +X to measured palm width projected into that plane."""
    z_axis = _unit(approach)
    if z_axis is None:
        return _frame_from_approach(approach)
    if across_robot is not None:
        projected = across_robot - float(np.dot(across_robot, z_axis)) * z_axis
        x_axis = _unit(projected)
    else:
        x_axis = None
    if x_axis is None:
        return _frame_from_approach(z_axis)
    y_axis = _unit(np.cross(z_axis, x_axis))
    if y_axis is None:
        return _frame_from_approach(z_axis)
    x_axis = _unit(np.cross(y_axis, z_axis))
    if x_axis is None:
        return _frame_from_approach(z_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def _control_cardinal(control: dict[str, object], hand: str) -> str | None:
    raw = control.get("finger_cardinal")
    if isinstance(raw, dict):
        value = raw.get(hand)
        if value is None and len(raw) == 1:
            value = next(iter(raw.values()))
    else:
        value = raw
    if value in _SNAP_APPROACH_AXES:
        return str(value)
    return None


def _packet_palm_across(control: dict[str, object], hand: str) -> np.ndarray | None:
    """Skeleton-derived index-to-pinky span for wrist roll (independent of flat palm depth)."""
    raw = control.get("palm_across")
    if isinstance(raw, dict):
        value = raw.get(hand)
        if value is None and len(raw) == 1:
            value = next(iter(raw.values()))
    else:
        value = raw
    try:
        across = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if across.shape != (3,) or not np.all(np.isfinite(across)):
        return None
    if float(np.linalg.norm(across)) < 1e-6:
        return None
    return across


def _orientation_locked(control: dict[str, object] | None) -> bool:
    if not isinstance(control, dict):
        return False
    return bool(control.get("orientation_locked"))


def _palm_rotation(
    points: np.ndarray,
    transform: np.ndarray,
    hand: str,
    cardinal: str | None = None,
    control: dict[str, object] | None = None,
    roll_tracker: LockedWristRoll | None = None,
    dt: float | None = None,
) -> np.ndarray | None:
    """Unlocked: snap approach only. Locked: freeze that approach and roll the wrist."""
    if cardinal in _SNAP_APPROACH_AXES:
        approach = _SNAP_APPROACH_AXES[cardinal]
    else:
        forward = _unit(points[9] - points[0])
        if forward is None:
            return None
        approach = _snap_approach_axis(transform @ forward)
    if not _orientation_locked(control):
        if roll_tracker is not None:
            # Drop the locked basis so the next lock seeds from the live palm.
            roll_tracker.release()
        return _frame_from_approach(approach)
    packet_across = _packet_palm_across(control, hand) if control else None
    if packet_across is not None:
        across_robot = robot_relative_from_camera(packet_across, transform)
    else:
        across_robot = robot_relative_from_camera(_palm_across_camera(points), transform)
    if roll_tracker is not None:
        return roll_tracker.update(approach, across_robot, dt)
    return _frame_from_approach_and_palm(approach, across_robot)


def _body_point(body: dict[str, object], index: int) -> np.ndarray | None:
    point = body.get(str(index))
    if point is None:
        return None
    array = np.asarray(point, dtype=float)
    return array if array.shape == (3,) and np.all(np.isfinite(array)) else None


def _elbow_preference(body: dict[str, object], wrist: np.ndarray, hand: str) -> float:
    shoulder_index, elbow_index = (11, 13) if hand == "left" else (12, 14)
    shoulder, elbow = _body_point(body, shoulder_index), _body_point(body, elbow_index)
    if shoulder is None or elbow is None:
        return -1.6
    upper, forearm = _unit(shoulder - elbow), _unit(wrist - elbow)
    if upper is None or forearm is None:
        return -1.6
    angle = float(np.arccos(np.clip(np.dot(upper, forearm), -1.0, 1.0)))
    # FR3 joint4 range from bundled URDF: [-3.0421, -0.1518].  This does not
    # command joint4 directly; it is an IK seed/selection preference.
    return float(np.interp(angle, [0.0, np.pi], [-2.75, -0.38]))


def _packet_hand_openness(control: dict[str, object], hand: str) -> float | None:
    raw = control.get("hand_openness")
    if isinstance(raw, dict):
        value = raw.get(hand)
        if value is None and len(raw) == 1:
            value = next(iter(raw.values()))
    else:
        value = raw
    try:
        openness = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(openness):
        return None
    return float(np.clip(openness, 0.0, 1.0))


def _gripper_width_from_openness(openness: float, calibration: FrankaTeleopCalibration) -> float:
    unit = float(np.clip(openness, 0.0, 1.0))
    closed = float(calibration.gripper_snap_closed_threshold)
    opened = float(calibration.gripper_snap_open_threshold)
    if unit <= closed:
        return float(calibration.min_gripper_width)
    if unit >= opened:
        return float(calibration.max_gripper_width)
    span = max(opened - closed, 1e-6)
    blend = (unit - closed) / span
    return float(
        calibration.min_gripper_width
        + blend * (calibration.max_gripper_width - calibration.min_gripper_width)
    )


def _gripper_width(points: np.ndarray, calibration: FrankaTeleopCalibration) -> float:
    openness = hand_openness_ratio(points)
    if openness is None:
        return calibration.max_gripper_width
    span = float(calibration.gripper_openness_open - calibration.gripper_openness_closed)
    if span < 1e-6:
        return calibration.max_gripper_width
    normalized = float(np.clip((openness - calibration.gripper_openness_closed) / span, 0.0, 1.0))
    return _gripper_width_from_openness(normalized, calibration)


def advance_gripper_width(current: float, target: float, dt: float, *, response_tau_s: float = 0.045) -> float:
    """First-order smoothing for the physical gripper command (metres, total span)."""
    if not np.isfinite(target):
        return float(current)
    target = float(target)
    if target <= 0.001:
        return 0.0
    if target >= 0.079:
        return 0.080
    tau = max(float(response_tau_s), 1e-4)
    step_dt = max(float(dt), 0.0)
    alpha = 1.0 - float(np.exp(-step_dt / tau))
    return float(np.clip(current + alpha * (target - current), 0.0, 0.080))


def retarget_franka(
    hand_points: np.ndarray,
    body: dict[str, object],
    control: dict[str, object],
    hand: str,
    calibration: FrankaTeleopCalibration,
    *,
    roll_tracker: LockedWristRoll | None = None,
    dt: float | None = None,
) -> FrankaHandTarget | None:
    """Convert one measured 21-point hand into a Franka target.

    ``tracking_mode=shoulder`` (default): palm is already shoulder-mid relative.
    ``tracking_mode=palm``: palm is absolute camera metres; caller should map with
    first-frame deltas (RelativeFrankaPose absolute=False).

    Pass ``roll_tracker`` (plus the packet ``dt``) to get filtered locked wrist
    roll; without it the locked frame is rebuilt statelessly per packet.
    """
    points = live_camera_points(np.asarray(hand_points, dtype=float))
    transform = np.asarray(calibration.camera_to_robot, dtype=float)
    if points.shape != (21, 3) or not np.all(np.isfinite(points)) or transform.shape != (3, 3):
        return None
    rotation = _palm_rotation(
        points,
        transform,
        hand,
        _control_cardinal(control, hand),
        control,
        roll_tracker=roll_tracker,
        dt=dt,
    )
    if rotation is None:
        return None
    vertical_offset = float(control.get("vertical_offset_m", 0.0))
    if not np.isfinite(vertical_offset):
        return None
    palm = np.mean(points[[0, 5, 9, 13, 17]], axis=0)
    relative = robot_relative_from_camera(palm, transform)
    reach_scale = float(control.get("reach_scale", 1.0))
    if not np.isfinite(reach_scale):
        return None
    relative = relative * np.asarray(calibration.position_scale, dtype=float)
    relative[0] *= float(np.clip(reach_scale, 0.25, 3.0))
    tracking_mode = str(control.get("tracking_mode", "shoulder"))
    if tracking_mode != "palm":
        length = float(np.linalg.norm(relative))
        if length > calibration.max_reach_m and length > 1e-9:
            relative = relative * (calibration.max_reach_m / length)
    elbow = _elbow_preference(body, points[0], hand) if isinstance(body, dict) and body else -1.6
    gripper = _gripper_width(points, calibration)
    packet_openness = _packet_hand_openness(control, hand)
    if packet_openness is not None:
        gripper = _gripper_width_from_openness(packet_openness, calibration)
    return FrankaHandTarget(relative, _quat_wxyz(rotation), gripper, elbow)


class RelativeFrankaPose:
    """Place mid-relative palm vectors on a fixed FR3 skeleton/TCP origin."""

    def __init__(
        self,
        world_anchor: np.ndarray | None = None,
        calibration: FrankaTeleopCalibration | None = None,
        *,
        absolute: bool = True,
    ) -> None:
        self.calibration = calibration or FrankaTeleopCalibration()
        self.world_anchor = np.asarray(world_anchor if world_anchor is not None else [0.0, 0.0, 0.40], dtype=float)
        self.absolute = bool(absolute)
        self._reference_position: np.ndarray | None = None

    def update(self, target: FrankaHandTarget | None) -> FrankaHandTarget | None:
        if target is None:
            return None
        relative = np.asarray(target.position, dtype=float)
        if self.absolute:
            position = self.world_anchor + relative
        else:
            if self._reference_position is None:
                self._reference_position = relative.copy()
            position = self.world_anchor + (relative - self._reference_position)
        position = clip_franka_position_to_workspace(position, self.calibration)
        return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


class StableFrankaTarget:
    """Low-latency per-frame outlier guard before the costly IK stage."""

    def __init__(self, initial_target: FrankaHandTarget | None = None) -> None:
        self._target: FrankaHandTarget | None = initial_target

    def seed(self, target: FrankaHandTarget | None) -> None:
        """Replace the filtered target (keyboard nudge / scene reset)."""
        self._target = target

    def update(self, target: FrankaHandTarget | None) -> FrankaHandTarget | None:
        if target is None:
            return None
        if self._target is None:
            self._target = target
            return target
        previous = self._target
        requested = np.asarray(target.position, dtype=float)
        position = previous.position.copy()
        # Lateral Y and forward X follow the hand directly.  Only vertical Z is
        # lightly filtered so millimetre depth noise does not bob the arm.
        position[0] = float(requested[0])
        position[1] = float(requested[1])
        dz = float(requested[2] - previous.position[2])
        position[2] = previous.position[2] + float(np.clip(dz, -0.08, 0.08))
        rotation = _slerp(previous.rotation_wxyz, target.rotation_wxyz, 0.82)
        gripper = float(target.gripper_width)
        elbow = float(previous.elbow_preference + 0.35 * (target.elbow_preference - previous.elbow_preference))
        self._target = FrankaHandTarget(position, rotation, gripper, elbow)
        return self._target
