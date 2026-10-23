"""Measured RGB-D 21-landmark retargeting for the Shadow Dexterous Hand."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


SHADOW_FINGER_JOINTS = (
    "FFJ4", "FFJ3", "FFJ2", "FFJ1",
    "MFJ4", "MFJ3", "MFJ2", "MFJ1",
    "RFJ4", "RFJ3", "RFJ2", "RFJ1",
    "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
    "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
)

# The bundled Shadow URDF inserts a fixed +90 degree rotation around palm Z
# between its entity root and forearm (world_joint).  Entity root targets must
# apply the inverse so the model palm axes match the measured human palm axes.
SHADOW_URDF_ROOT_CORRECTION = np.array([
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
])


@dataclass(frozen=True)
class ShadowHandCalibration:
    """Maps shoulder-relative RealSense metres into the Genesis workspace."""

    world_anchor: np.ndarray = field(default_factory=lambda: np.array([0.42, 0.0, 0.48]))
    position_scale: float = 1.0
    camera_to_world: np.ndarray = field(
        default_factory=lambda: np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    )
    # RealSense optical packets need palm normal / finger axis swapped for the
    # floating Shadow root on the PCB scene (palm back vs palm, up vs down).
    flip_palm_root: bool = False
    # Extra 180° about the Shadow root X axis (knuckle line) when up/down is still inverted.
    flip_root_pitch_x: bool = False
    # 180° about world Z: mirror "fingers toward camera/viewer" → "fingers forward into scene".
    flip_root_yaw_z: bool = False
    # Reverse the *direction* of roll about the wrist->middle-finger axis.
    # Only a mirror conjugation can reverse a rotation direction, and it always
    # reverses two axes while preserving the one along the mirror normal.
    # ``mirror_normal_axis`` names the world axis kept intact ("x", "y" or "z").
    reverse_roll_mirror: bool = False
    mirror_normal_axis: str = "x"


@dataclass(frozen=True)
class ShadowHandTarget:
    position: np.ndarray
    rotation_wxyz: np.ndarray
    joints: dict[str, float]


def apply_shadow_vertical_offset(target: ShadowHandTarget | None, vertical_offset_m: float) -> ShadowHandTarget | None:
    """Apply the UI slider directly in Genesis Z after relative hand anchoring."""
    if target is None or not np.isfinite(vertical_offset_m):
        return None
    position = np.asarray(target.position, dtype=float).copy()
    position[2] += float(vertical_offset_m)
    return ShadowHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), dict(target.joints))


def _matrix_from_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=float)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


class RelativeShadowPose:
    """Calibrate translation only while preserving absolute palm orientation."""

    def __init__(self, world_anchor: np.ndarray | None = None, position_gain: float | np.ndarray = np.array([3.0, 2.5, 3.0])) -> None:
        self.world_anchor = np.asarray(world_anchor if world_anchor is not None else [0.42, 0.0, 0.55], dtype=float)
        gain = np.asarray(position_gain, dtype=float)
        self.position_gain = np.full(3, float(gain)) if gain.ndim == 0 else gain.reshape(3)
        self._reference_position: np.ndarray | None = None

    def update(self, target: ShadowHandTarget | None) -> ShadowHandTarget | None:
        if target is None:
            return None
        if self._reference_position is None:
            self._reference_position = target.position.copy()
        position = self.world_anchor + self.position_gain * (target.position - self._reference_position)
        # Orientation is deliberately not zeroed on the first frame.  Doing so
        # makes the coordinate system depend on the arbitrary startup hand pose.
        return ShadowHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.joints)


class StableShadowPose:
    """Low-latency target filter with per-frame physical outlier limits."""

    def __init__(self) -> None:
        self._target: ShadowHandTarget | None = None

    @staticmethod
    def _adaptive_alpha(amount: float, responsive_at: float) -> float:
        return float(np.clip(0.10 + 0.75 * amount / responsive_at, 0.10, 0.85))

    @staticmethod
    def _limited_delta(delta: np.ndarray, limit: float) -> np.ndarray:
        magnitude = float(np.linalg.norm(delta))
        return delta if magnitude <= limit or magnitude < 1e-12 else delta * (limit / magnitude)

    def update(self, target: ShadowHandTarget | None) -> ShadowHandTarget | None:
        if target is None:
            return None
        if self._target is None:
            self._target = ShadowHandTarget(
                np.asarray(target.position, dtype=float).copy(),
                np.asarray(target.rotation_wxyz, dtype=float).copy(),
                dict(target.joints),
            )
            return self._target

        previous = self._target
        raw_position_delta = np.asarray(target.position, dtype=float) - previous.position
        if float(np.linalg.norm(raw_position_delta)) <= 0.012:
            position = previous.position.copy()
        else:
            position_delta = self._limited_delta(raw_position_delta, 0.05)
            position_alpha = self._adaptive_alpha(float(np.linalg.norm(raw_position_delta)), 0.05)
            position = previous.position + position_alpha * position_delta

        previous_q = np.asarray(previous.rotation_wxyz, dtype=float)
        next_q = np.asarray(target.rotation_wxyz, dtype=float)
        next_q /= max(float(np.linalg.norm(next_q)), 1e-12)
        if float(np.dot(previous_q, next_q)) < 0.0:
            next_q = -next_q
        raw_angle = 2.0 * np.arccos(np.clip(float(np.dot(previous_q, next_q)), -1.0, 1.0))
        rotation_fraction = min(1.0, np.deg2rad(14.0) / max(raw_angle, 1e-12))
        rotation_alpha = self._adaptive_alpha(raw_angle, np.deg2rad(18.0))
        rotation = _slerp(previous_q, next_q, rotation_fraction * rotation_alpha)

        joints: dict[str, float] = {}
        for name, raw_value in target.joints.items():
            old_value = float(previous.joints.get(name, raw_value))
            raw_delta = float(raw_value) - old_value
            limited_delta = float(np.clip(raw_delta, -0.22, 0.22))
            alpha = self._adaptive_alpha(abs(raw_delta), 0.30)
            joints[name] = old_value + alpha * limited_delta
        self._target = ShadowHandTarget(position, rotation, joints)
        return self._target


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-7 else None


def _angle(first: np.ndarray, vertex: np.ndarray, last: np.ndarray) -> float:
    a, b = _unit(first - vertex), _unit(last - vertex)
    if a is None or b is None:
        return 0.0
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def _quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.array([0.25 * scale, (matrix[2, 1] - matrix[1, 2]) / scale, (matrix[0, 2] - matrix[2, 0]) / scale, (matrix[1, 0] - matrix[0, 1]) / scale])
    else:
        index = int(np.argmax(np.diag(matrix)))
        next_index, last_index = (index + 1) % 3, (index + 2) % 3
        scale = 2.0 * np.sqrt(1.0 + matrix[index, index] - matrix[next_index, next_index] - matrix[last_index, last_index])
        quaternion = np.zeros(4)
        quaternion[index + 1] = 0.25 * scale
        quaternion[0] = (matrix[last_index, next_index] - matrix[next_index, last_index]) / scale
        quaternion[next_index + 1] = (matrix[next_index, index] + matrix[index, next_index]) / scale
        quaternion[last_index + 1] = (matrix[last_index, index] + matrix[index, last_index]) / scale
    return quaternion / np.linalg.norm(quaternion)


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    """Shortest-path interpolation between unit wxyz quaternions."""
    start = np.asarray(first, dtype=float)
    end = np.asarray(second, dtype=float)
    dot = float(np.clip(np.dot(start, end), -1.0, 1.0))
    if dot < 0.0:
        end, dot = -end, -dot
    if dot > 0.9995:
        result = start + float(fraction) * (end - start)
        return result / np.linalg.norm(result)
    angle = np.arccos(dot)
    result = (np.sin((1.0 - fraction) * angle) * start + np.sin(fraction * angle) * end) / np.sin(angle)
    return result / np.linalg.norm(result)


def _finger_targets(points: np.ndarray, prefix: str, indices: tuple[int, int, int, int], abduction: float = 0.0) -> dict[str, float]:
    mcp, pip, dip, tip = (points[index] for index in indices)
    mcp_flex = np.pi - _angle(points[0], mcp, pip)
    pip_flex = np.pi - _angle(mcp, pip, dip)
    dip_flex = np.pi - _angle(pip, dip, tip)
    return {
        f"{prefix}J4": float(np.clip(abduction, -0.35, 0.35)),
        f"{prefix}J3": float(np.clip(mcp_flex, 0.0, 1.55)),
        f"{prefix}J2": float(np.clip(pip_flex, 0.0, 1.55)),
        f"{prefix}J1": float(np.clip(dip_flex, 0.0, 1.55)),
    }


def retarget_shadow_hand(points: np.ndarray, calibration: ShadowHandCalibration) -> ShadowHandTarget | None:
    """Retarget all observable human joints from a physical RealSense hand frame."""
    frame = np.asarray(points, dtype=float)
    if frame.shape != (21, 3) or not np.all(np.isfinite(frame)):
        return None
    transform = np.asarray(calibration.camera_to_world, dtype=float)
    if transform.shape != (3, 3):
        return None
    palm_x = _unit(frame[5] - frame[17])
    palm_y = _unit(frame[9] - frame[0])
    if palm_x is None or palm_y is None:
        return None
    palm_z = _unit(np.cross(palm_x, palm_y))
    if palm_z is None:
        return None
    palm_y = _unit(np.cross(palm_z, palm_x))
    if palm_y is None:
        return None
    # Shadow URDF local axes: X crosses pinky->index, Z points wrist->fingers,
    # and Y is the opposite palm normal. This ordering is a proper rotation.
    if calibration.flip_palm_root:
        palm_columns = (palm_x, palm_z, -palm_y)
    else:
        palm_columns = (palm_x, -palm_z, palm_y)
    desired_palm_rotation = transform @ np.column_stack(palm_columns)
    rotation = desired_palm_rotation @ SHADOW_URDF_ROOT_CORRECTION
    if calibration.flip_root_pitch_x:
        rotation = rotation @ np.diag([1.0, -1.0, -1.0])
    if calibration.flip_root_yaw_z:
        rotation = np.diag([-1.0, -1.0, 1.0]) @ rotation
    if calibration.reverse_roll_mirror:
        signs = np.ones(3)
        axis = {"x": 0, "y": 1, "z": 2}.get(str(calibration.mirror_normal_axis).lower())
        if axis is None:
            return None
        signs[axis] = -1.0
        mirror = np.diag(signs)
        rotation = mirror @ rotation @ mirror
    position = np.asarray(calibration.world_anchor, dtype=float) + float(calibration.position_scale) * (transform @ frame[0])
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        return None
    joints = _finger_targets(frame, "FF", (5, 6, 7, 8))
    joints.update(_finger_targets(frame, "MF", (9, 10, 11, 12)))
    joints.update(_finger_targets(frame, "RF", (13, 14, 15, 16)))
    little = _finger_targets(frame, "LF", (17, 18, 19, 20))
    joints["LFJ5"] = little["LFJ4"]
    joints.update(little)
    thumb_base = _unit(frame[2] - frame[1])
    if thumb_base is None:
        return None
    thumb_across = float(np.dot(thumb_base, palm_x))
    thumb_forward = float(np.dot(thumb_base, palm_y))
    thumb_normal = float(np.dot(thumb_base, palm_z))
    # Open neutral thumb is roughly 45 degrees from the radial palm axis.
    thumb_sweep = np.arctan2(thumb_forward, -thumb_across) - np.pi / 4.0
    thumb_elevation = abs(np.arctan2(thumb_normal, np.hypot(thumb_across, thumb_forward)))
    thumb_mcp_flex = np.pi - _angle(frame[1], frame[2], frame[3])
    thumb_ip_flex = np.pi - _angle(frame[2], frame[3], frame[4])
    joints.update({
        "THJ5": float(np.clip(thumb_sweep, -1.047, 1.047)),
        "THJ4": float(np.clip(thumb_elevation, 0.0, 1.221)),
        "THJ3": 0.0,
        "THJ2": float(np.clip(thumb_mcp_flex, -0.698, 0.698)),
        "THJ1": float(np.clip(thumb_ip_flex, -0.261, 1.570)),
    })
    # The measured palm orientation drives the floating wrist root. Keep the
    # two internal wrist articulations neutral so all 24 hand DoFs are explicit.
    joints["WRJ1"] = 0.0
    joints["WRJ2"] = 0.0
    return ShadowHandTarget(position, _quat_wxyz(rotation), joints)
