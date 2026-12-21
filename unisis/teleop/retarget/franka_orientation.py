"""Orientation snapping, screen-space palm roll, and locked wrist roll tracking."""
from __future__ import annotations

import numpy as np


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-7 else None


def live_camera_point(point: np.ndarray) -> np.ndarray:
    """Camera metres from the upright selfie-mirrored RealSense demo packet."""
    return np.asarray(point, dtype=float).copy()


def _rotate_xy(vec: np.ndarray, yaw_rad: float) -> np.ndarray:
    if abs(float(yaw_rad)) <= 1e-12:
        return vec
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    out = vec.copy()
    out[0] = c * vec[0] - s * vec[1]
    out[1] = s * vec[0] + c * vec[1]
    return out


def robot_relative_from_camera(
    point: np.ndarray, transform: np.ndarray, *, base_yaw_rad: float = 0.0
) -> np.ndarray:
    """Map a camera-space point into Franka shoulder-relative metres.

    ``camera_aligned_hand`` deprojects mirrored RGB landmarks, so screen-right
    motion decreases packet +X.  The base rotation maps that to robot +Y (left);
    flip lateral in the unrotated robot frame so the arm follows RGB left/right
    even when ``base_yaw_rad`` is non-zero.
    """
    relative = np.asarray(transform, dtype=float) @ live_camera_point(point)
    local = _rotate_xy(relative, -float(base_yaw_rad))
    local[1] *= -1.0
    return _rotate_xy(local, float(base_yaw_rad))


# Cardinal approach directions in the *robot* frame (yaw=0: +X forward, +Y left).
# World axes are these vectors rotated by ``franka_base_yaw_rad`` (see PCB 90° mount).
_SNAP_APPROACH_AXES_ROBOT = {
    "down": np.array([0.0, 0.0, -1.0]),
    "up": np.array([0.0, 0.0, 1.0]),
    "left": np.array([0.0, 1.0, 0.0]),
    "right": np.array([0.0, -1.0, 0.0]),
    "forward": np.array([1.0, 0.0, 0.0]),
}


def _yaw_matrix_world(yaw_rad: float) -> np.ndarray:
    cosine = float(np.cos(yaw_rad))
    sine = float(np.sin(yaw_rad))
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def snap_approach_axes_world(yaw_rad: float = 0.0) -> dict[str, np.ndarray]:
    """Map cardinal names to world-frame approach axes for a base yaw."""
    yaw = float(yaw_rad)
    if abs(yaw) < 1e-12:
        return {name: axis.copy() for name, axis in _SNAP_APPROACH_AXES_ROBOT.items()}
    rotation = _yaw_matrix_world(yaw)
    return {
        name: rotation @ np.asarray(axis, dtype=float)
        for name, axis in _SNAP_APPROACH_AXES_ROBOT.items()
    }


def _snap_approach_axis(vector: np.ndarray, yaw_rad: float = 0.0) -> np.ndarray:
    axes = snap_approach_axes_world(yaw_rad)
    unit_vector = _unit(vector)
    if unit_vector is None:
        return axes["down"].copy()
    return max(axes.values(), key=lambda axis: float(np.dot(unit_vector, axis))).copy()


def _frame_from_approach(approach: np.ndarray) -> np.ndarray:
    """Build a gripper frame whose +Z is the snapped approach axis."""
    z_axis = _unit(approach)
    if z_axis is None:
        z_axis = _SNAP_APPROACH_AXES_ROBOT["down"].copy()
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


def palm_screen_roll_angle(across_camera: np.ndarray | None) -> float | None:
    """Palm-span angle in the camera image plane (packet +X right, +Y up).

    Twisting the wrist in front of the camera always rotates this angle, whereas
    the 3-D span projected onto a locked downward approach barely moves — so this
    is the measurement the locked roll should track.
    """
    if across_camera is None:
        return None
    across = np.asarray(across_camera, dtype=float).reshape(-1)
    if across.size < 2 or not np.all(np.isfinite(across[:2])):
        return None
    if float(np.linalg.norm(across[:2])) < 1e-6:
        return None
    return float(np.arctan2(across[1], across[0]))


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
        a = _SNAP_APPROACH_AXES_ROBOT["down"].copy()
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
        deadband_rad: float = float(np.deg2rad(0.25)),
        time_constant_s: float = 0.015,
        max_rate_rad_s: float = float(np.deg2rad(720.0)),
        hand_gain: float = 1.0,
        hand_sign: float = 1.0,
        hand_step_max: float = 1.8,
    ) -> None:
        self.min_projection_ratio = float(min_projection_ratio)
        self.deadband_rad = float(deadband_rad)
        self.time_constant_s = float(time_constant_s)
        self.max_rate_rad_s = float(max_rate_rad_s)
        self.hand_gain = float(hand_gain)
        self.hand_sign = float(hand_sign)
        self.hand_step_max = float(hand_step_max)
        self._axis: np.ndarray | None = None
        self._u = np.array([1.0, 0.0, 0.0])
        self._v = np.array([0.0, 1.0, 0.0])
        self._angle = 0.0
        self._target = 0.0
        self._hand_anchor: float | None = None

    @property
    def angle_rad(self) -> float:
        return float(self._angle)

    @property
    def target_angle_rad(self) -> float:
        """Latest desired tool roll the filtered angle is heading toward."""
        return float(self._target)

    def release(self) -> None:
        """Forget the locked axis and hand anchor so the next lock re-seeds."""
        self._axis = None
        self._hand_anchor = None

    def frame(self) -> np.ndarray:
        """Rebuild the tool frame for the current filtered roll angle."""
        axis = self._axis if self._axis is not None else _SNAP_APPROACH_AXES_ROBOT["down"]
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

    def _read_hand_angle(
        self,
        across_robot: np.ndarray | None,
        screen_angle_rad: float | None,
    ) -> float | None:
        if screen_angle_rad is not None and np.isfinite(screen_angle_rad):
            return float(screen_angle_rad)
        return self._measure(across_robot)

    def update(
        self,
        approach: np.ndarray,
        across_robot: np.ndarray | None,
        dt: float | None,
        *,
        screen_angle_rad: float | None = None,
    ) -> np.ndarray:
        """Advance the filtered roll from relative hand twist."""
        axis = _unit(np.asarray(approach, dtype=float))
        if axis is None:
            axis = _SNAP_APPROACH_AXES_ROBOT["down"].copy()
        if self._axis is None or float(np.dot(axis, self._axis)) < 0.999:
            self._u, self._v, self._axis = orthonormal_basis_for_axis(axis)
            seeded = self._read_hand_angle(across_robot, screen_angle_rad)
            if seeded is None or not np.isfinite(seeded):
                self._angle = 0.0
                self._hand_anchor = None
            else:
                self._angle = float(seeded)
                self._hand_anchor = float(seeded)
            self._target = self._angle
            return self.frame()

        measured = self._read_hand_angle(across_robot, screen_angle_rad)
        if measured is None or not np.isfinite(measured):
            return self.frame()
        if self._hand_anchor is None:
            self._angle = float(measured)
            self._hand_anchor = float(measured)
            self._target = self._angle
            return self.frame()

        nearest = fold_angle_to_nearest(
            float(measured), float(self._hand_anchor), period=2.0 * np.pi
        )
        delta_hand = float(nearest - float(self._hand_anchor))
        if abs(delta_hand) > self.hand_step_max:
            return self.frame()

        desired = float(self._angle) + self.hand_sign * self.hand_gain * delta_hand
        self._target = float(desired)
        error = desired - self._angle
        if abs(error) <= self.deadband_rad:
            return self.frame()
        error -= float(np.sign(error)) * self.deadband_rad
        step_dt = max(float(dt) if dt is not None and np.isfinite(dt) else 0.0, 0.0)
        blend = (
            1.0 - float(np.exp(-step_dt / max(self.time_constant_s, 1e-4)))
            if step_dt > 0.0
            else 1.0
        )
        delta = blend * error
        max_delta = self.max_rate_rad_s * step_dt if step_dt > 0.0 else abs(delta)
        applied = float(np.clip(delta, -max_delta, max_delta))
        self._angle += applied
        denom = self.hand_sign * self.hand_gain
        if abs(denom) > 1e-9:
            self._hand_anchor = float(self._hand_anchor) + applied / denom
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
    else:
        value = raw
    if value in _SNAP_APPROACH_AXES_ROBOT:
        return str(value)
    return None


def _packet_palm_across(control: dict[str, object], hand: str) -> np.ndarray | None:
    """Skeleton-derived index-to-pinky span for wrist roll (independent of flat palm depth)."""
    raw = control.get("palm_across")
    if isinstance(raw, dict):
        value = raw.get(hand)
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
    *,
    base_yaw_rad: float = 0.0,
) -> np.ndarray | None:
    """Snap (or freeze) approach, then roll the wrist from the palm twist.

    Approach cardinals are robot-frame axes rotated into world by ``base_yaw_rad``
    so rotated mounts match LIBERO kitchen palm->tool feel.
    """
    axes = snap_approach_axes_world(base_yaw_rad)
    if cardinal in axes:
        approach = axes[cardinal]
    else:
        forward = _unit(points[9] - points[0])
        if forward is None:
            return None
        approach = _snap_approach_axis(transform @ forward, base_yaw_rad)
    packet_across = _packet_palm_across(control, hand) if control else None
    across_camera = packet_across if packet_across is not None else _palm_across_camera(points)
    across_robot = robot_relative_from_camera(across_camera, transform, base_yaw_rad=base_yaw_rad)
    if roll_tracker is not None:
        return roll_tracker.update(
            approach,
            across_robot,
            dt,
            screen_angle_rad=palm_screen_roll_angle(across_camera),
        )
    return _frame_from_approach_and_palm(approach, across_robot)
