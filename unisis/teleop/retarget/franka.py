"""Measured RealSense RGB-D upper-body/hand retargeting for Franka FR3.

This module is deliberately independent from the Shadow Hand retargeter.  A
Franka has seven arm joints but a six-dimensional TCP task, so a human elbow
is represented as an IK posture preference rather than a direct joint-angle
assignment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._rotation import _matrix_from_quat_wxyz as _matrix_from_quat_wxyz
from ._rotation import _quat_wxyz as _quat_wxyz
from ._rotation import _slerp as _slerp
from .franka_orientation import (  # noqa: F401
    _SNAP_APPROACH_AXES_ROBOT,
    LockedWristRoll,
    _control_cardinal,
    _frame_from_approach,
    _frame_from_approach_and_palm,
    _orientation_locked,
    _packet_palm_across,
    _palm_across_camera,
    _palm_rotation,
    _rotate_xy,
    _snap_approach_axis,
    _unit,
    _yaw_matrix_world,
    fold_angle_to_nearest,
    live_camera_point,
    orthonormal_basis_for_axis,
    palm_screen_roll_angle,
    robot_relative_from_camera,
    snap_approach_axes_world,
)


@dataclass(frozen=True)
class FrankaTeleopCalibration:
    """Camera-to-robot convention and bounded FR3 TCP workspace in metres.

    Live packets: +X screen-right, +Y up, +Z away.  Franka/Genesis: +X forward,
    +Y left, +Z up — same rotation as the G1 teleop path.

    Height / reach policy (important for raised or offset LIBERO mounts):
    - ``franka_base_xy`` is the world XY of the pedestal column (same as IK yaw pivot).
    - ``franka_base_z`` is the world-Z of the Franka body bottom / fixed-base mount.
    - ``franka_base_yaw_rad`` is the fixed-base yaw (0 = robot +X along world +X).
      Depth/lateral workspace offsets are in that robot frame, then rotated into world.
      PCB panda uses euler z=90 deg so forward is world +Y; without this yaw the TCP
      workspace stays on world +X, which is the robot's right side.
    - ``workspace_low`` / ``workspace_high`` are offsets from that base frame:
      robot_rel TCP, then world_xy = base_xy + R_yaw @ rel_xy, world_z = base_z + rel_z.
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
    franka_base_yaw_rad: float = 0.0
    # TCP workspace offsets from the pedestal base (not absolute world coordinates).
    workspace_low: np.ndarray = field(default_factory=lambda: np.array([0.08, -0.50, 0.16]))
    workspace_high: np.ndarray = field(default_factory=lambda: np.array([0.90, 0.50, 0.90]))
    # RGB image-Y maps TCP height to base_z + lerp(reach_z_low_rel, reach_z_high_rel).
    reach_z_low_rel: float = 0.18
    reach_z_high_rel: float = 0.88
    # When set, the lower camera frame reaches the floor before the palm exits the frame.
    ease_lower_frame: bool = False
    min_gripper_width: float = 0.0
    max_gripper_width: float = 0.080
    max_reach_m: float = 0.85
    # Normalized hand-openness endpoints mapped to gripper span (0 closed, 1 open).
    gripper_openness_closed: float = 0.10
    gripper_openness_open: float = 0.75
    # Packet/normalized openness: fully shut at or below this, fully open at or above snap-open.
    gripper_snap_closed_threshold: float = 0.22
    gripper_snap_open_threshold: float = 0.45

    def planar_yaw_matrix(self) -> np.ndarray:
        yaw = float(self.franka_base_yaw_rad)
        cosine = float(np.cos(yaw))
        sine = float(np.sin(yaw))
        return np.array([[cosine, -sine], [sine, cosine]], dtype=float)

    def robot_xy_to_world(self, rel_xy: np.ndarray) -> np.ndarray:
        base_xy = np.asarray(self.franka_base_xy, dtype=float).reshape(2)
        return base_xy + self.planar_yaw_matrix() @ np.asarray(rel_xy, dtype=float).reshape(2)

    def world_xy_to_robot(self, world_xy: np.ndarray) -> np.ndarray:
        base_xy = np.asarray(self.franka_base_xy, dtype=float).reshape(2)
        return self.planar_yaw_matrix().T @ (np.asarray(world_xy, dtype=float).reshape(2) - base_xy)

    def world_workspace_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned world AABB of the robot-frame workspace box (includes yaw)."""
        low = np.asarray(self.workspace_low, dtype=float).copy()
        high = np.asarray(self.workspace_high, dtype=float).copy()
        base_z = float(self.franka_base_z)
        corners = [
            self.robot_xy_to_world([low[0], low[1]]),
            self.robot_xy_to_world([low[0], high[1]]),
            self.robot_xy_to_world([high[0], low[1]]),
            self.robot_xy_to_world([high[0], high[1]]),
        ]
        stacked = np.stack(corners, axis=0)
        world_low = np.array([float(stacked[:, 0].min()), float(stacked[:, 1].min()), low[2] + base_z])
        world_high = np.array([float(stacked[:, 0].max()), float(stacked[:, 1].max()), high[2] + base_z])
        return world_low, world_high


def _camera_to_robot_with_yaw(yaw_rad: float) -> np.ndarray:
    """Rotate the default camera→robot map so +X-forward stays the robot's facing axis."""
    default = FrankaTeleopCalibration().camera_to_robot
    yaw = float(yaw_rad)
    cosine = float(np.cos(yaw))
    sine = float(np.sin(yaw))
    planar = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return planar @ default


def franka_teleop_calibration_for_mount(
    base_xy: np.ndarray | list[float],
    base_z: float,
    base_yaw_rad: float = 0.0,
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
    yaw = float(base_yaw_rad)
    camera_to_robot = _camera_to_robot_with_yaw(yaw)
    if base_z > 0.35:
        return FrankaTeleopCalibration(
            camera_to_robot=camera_to_robot,
            franka_base_xy=base_xy,
            franka_base_z=base_z,
            franka_base_yaw_rad=yaw,
            # Panda horizontal reach is ~1.0 m; keep workspace below that so IK stays feasible
            # after the base sits farther from the board.
            workspace_low=np.array([0.10, -0.70, 0.02]),
            workspace_high=np.array([1.05, 0.70, 0.58]),
            reach_z_low_rel=0.02,
            reach_z_high_rel=0.55,
            max_reach_m=1.05,
            position_scale=np.array([2.2, 1.8, 1.6]),
        )
    return FrankaTeleopCalibration(
        camera_to_robot=camera_to_robot,
        franka_base_xy=base_xy,
        franka_base_z=base_z,
        franka_base_yaw_rad=yaw,
        reach_z_low_rel=0.18,
        reach_z_high_rel=0.88,
    )


def clip_franka_position_to_workspace(position: np.ndarray, calibration: FrankaTeleopCalibration) -> np.ndarray:
    """Clip a world-frame TCP in the robot-base frame (yaw-aware), then return world."""
    position = np.asarray(position, dtype=float).copy()
    rel_xy = calibration.world_xy_to_robot(position[:2])
    low = np.asarray(calibration.workspace_low, dtype=float)
    high = np.asarray(calibration.workspace_high, dtype=float)
    rel_xy = np.clip(rel_xy, low[:2], high[:2])
    position[:2] = calibration.robot_xy_to_world(rel_xy)
    base_z = float(calibration.franka_base_z)
    position[2] = float(np.clip(position[2], low[2] + base_z, high[2] + base_z))
    return position


_FINGERTIP_INDICES = (4, 8, 12, 16, 20)
_PALM_LANDMARKS = (0, 5, 9, 13, 17)


def _four_fingertip_cluster_from_hand(hand: np.ndarray, scale: float) -> tuple[float, float]:
    other_tips = hand[[8, 12, 16, 20]]
    four_span = 0.0
    for i in range(len(other_tips)):
        for j in range(i + 1, len(other_tips)):
            four_span = max(four_span, float(np.linalg.norm(other_tips[i] - other_tips[j])))
    four_cluster = four_span / scale
    centroid = np.mean(other_tips, axis=0)
    tip_radius = float(np.mean(np.linalg.norm(other_tips - centroid, axis=1))) / scale
    return four_cluster, tip_radius


def hand_openness_ratio(points: np.ndarray) -> float | None:
    """Binary 0 = shut / 1 = open — same policy as the RealSense camera bridge.

    Extended-but-adducted fingers (fingers straight and side by side, palm
    parallel to the image) are OPEN: only a fist or a genuine five-tip gather
    closes the jaw. No intermediate value is ever returned.
    """
    hand = np.asarray(points, dtype=float)
    if hand.shape != (21, 3) or not np.all(np.isfinite(hand)):
        return None
    palm_width = float(np.linalg.norm(hand[5] - hand[17]))
    if palm_width < 1e-6:
        return None
    curl_scale = float(np.linalg.norm(hand[0] - hand[9]))
    if curl_scale < 1e-5:
        curl_scale = palm_width
    cluster_scale = max(palm_width, curl_scale)

    def _coord(index: int) -> np.ndarray:
        return hand[index]

    scale = cluster_scale
    pinch = float(np.linalg.norm(_coord(4) - _coord(8))) / scale
    tip_cluster = 0.0
    for i, left in enumerate(_FINGERTIP_INDICES):
        for right in _FINGERTIP_INDICES[i + 1 :]:
            tip_cluster = max(tip_cluster, float(np.linalg.norm(_coord(left) - _coord(right))))
    tip_cluster /= scale
    four_cluster, tip_radius = _four_fingertip_cluster_from_hand(hand, cluster_scale)
    thumb_to_four = float(
        np.mean([float(np.linalg.norm(_coord(4) - _coord(index))) for index in (8, 12, 16, 20)])
    ) / scale
    extensions = [
        float(np.linalg.norm(hand[tip] - hand[mcp]))
        for mcp, tip in ((5, 8), (9, 12), (13, 16), (17, 20))
    ]
    mean_ext = float(np.mean(extensions)) / curl_scale
    thumb_sep = max(pinch, thumb_to_four)
    flexion_bends: list[float] = []
    for mcp, pip, dip in ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
        proximal = hand[pip] - hand[mcp]
        distal = hand[dip] - hand[pip]
        n0 = float(np.linalg.norm(proximal))
        n1 = float(np.linalg.norm(distal))
        if n0 < 1e-6 or n1 < 1e-6:
            continue
        cosine = float(np.clip(np.dot(proximal, distal) / (n0 * n1), -1.0, 1.0))
        flexion_bends.append(1.0 - cosine)
    flexion = float(np.mean(flexion_bends)) if flexion_bends else 0.0
    del thumb_sep
    if mean_ext <= 0.50:
        return 0.0
    if mean_ext <= 0.62 and flexion >= 0.55:
        return 0.0
    if flexion >= 0.85 and mean_ext <= 0.80:
        return 0.0
    # Four tips converging on a point = curled fist or gather. Fingers merely
    # held side by side keep four_cluster near one palm width (~0.8), so the
    # threshold must stay tight or an open hand reads as shut.
    if four_cluster <= 0.35 or tip_radius <= 0.14:
        return 0.0
    if tip_cluster <= 0.62 and min(pinch, thumb_to_four) <= 0.60:
        return 0.0
    return 1.0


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


def ease_palm_image_y_for_lower_frame(image_y: float) -> float:
    """Reach the height floor while the hand is still inside the lower frame."""
    y = float(np.clip(image_y, 0.0, 1.0))
    knee = 0.62
    if y <= knee:
        return y
    t = (y - knee) / (1.0 - knee)
    eased = 1.0 - (1.0 - t) ** 2.2
    return float(knee + (1.0 - knee) * eased)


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
    if calibration.ease_lower_frame:
        image_y = ease_palm_image_y_for_lower_frame(image_y)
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
    *,
    face_to_face: bool = False,
) -> FrankaHandTarget | None:
    """Map RGB wrist X (0 frame-left, 1 frame-right) onto robot ±Y about the base column.

    Robot ±Y is then rotated into world by ``franka_base_yaw_rad`` (0 = world ±Y).
    ``face_to_face`` flips lateral so a robot facing the operator matches the operator's view.
    """
    if target is None or image_x is None or not np.isfinite(image_x):
        return target
    position = np.asarray(target.position, dtype=float).copy()
    lateral_span = float(calibration.workspace_high[1] - calibration.workspace_low[1])
    rel_xy = calibration.world_xy_to_robot(position[:2])
    signed = 0.5 - float(np.clip(image_x, 0.0, 1.0))
    if face_to_face:
        signed = -signed
    rel_xy[1] = signed * lateral_span
    position[:2] = calibration.robot_xy_to_world(rel_xy)
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(position, np.asarray(target.rotation_wxyz, dtype=float).copy(), target.gripper_width, target.elbow_preference)


def apply_palm_depth_forward(
    target: FrankaHandTarget | None,
    depth_m: float | None,
    calibration: FrankaTeleopCalibration,
    *,
    reach_scale: float = 1.0,
    face_to_face: bool = False,
) -> FrankaHandTarget | None:
    """Map measured RealSense palm depth (metres, smaller = closer) onto Franka +X reach.

    Forward reach is along the robot +X axis (pedestal facing), not always world +X.
    ``franka_base_yaw_rad`` rotates that axis into world.  Without the base XY offset
    a LIBERO arm mounted at x=-0.66 would be driven to the floor demo's 0.26–0.90 m
    world-X band; without yaw a 90 deg PCB mount would park the TCP on the robot's right.

    Hand closer to the camera → arm more extended (unless ``face_to_face`` inverts reach).
    ``reach_scale`` (native_demo slider) stretches that mapped forward reach so a fully
    outstretched hand can use the structural workspace instead of saturating early.
    """
    if target is None or depth_m is None or not np.isfinite(depth_m) or depth_m <= 0.0:
        return target
    # Saturate to full extension sooner so a straightened arm (closer depth band)
    # actually drives the TCP near workspace_high instead of stalling mid-reach.
    close_m, far_m = 0.18, 0.70
    forward_near_rel = float(calibration.workspace_high[0])
    forward_far_rel = float(calibration.workspace_low[0])
    # Long-arm Franka: do not retract inside ~0.22 m. Short arms (SO101 ~0.3-0.57 m)
    # must keep their real low bound so near/far depth stays responsive.
    if float(calibration.workspace_high[0]) > 0.70:
        forward_far_rel = max(forward_far_rel, 0.22)
    blend = float(np.clip((depth_m - close_m) / max(far_m - close_m, 1e-6), 0.0, 1.0))
    if face_to_face:
        blend = 1.0 - blend
    position = np.asarray(target.position, dtype=float).copy()
    rel_xy = calibration.world_xy_to_robot(position[:2])
    forward = forward_near_rel + blend * (forward_far_rel - forward_near_rel)
    scale = float(np.clip(reach_scale, 0.25, 3.0))
    forward = float(np.clip(forward * scale, float(calibration.workspace_low[0]), float(calibration.workspace_high[0])))
    rel_xy[0] = forward
    position[:2] = calibration.robot_xy_to_world(rel_xy)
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


def nudge_franka_target_cartesian(
    target: FrankaHandTarget,
    delta_xyz: np.ndarray | list[float] | tuple[float, float, float],
    calibration: FrankaTeleopCalibration,
) -> FrankaHandTarget:
    """Translate TCP in world XYZ (metres), then clip to the teleop workspace."""
    position = np.asarray(target.position, dtype=float).copy()
    position = position + np.asarray(delta_xyz, dtype=float).reshape(3)
    position = clip_franka_position_to_workspace(position, calibration)
    return FrankaHandTarget(
        position,
        np.asarray(target.rotation_wxyz, dtype=float).copy(),
        target.gripper_width,
        target.elbow_preference,
    )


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
    """Fully shut or fully open only — a partial jaw command reads as stuttering.

    Anything short of the open threshold shuts the jaw; there is no blend band.
    """
    unit = float(np.clip(openness, 0.0, 1.0))
    if unit >= float(calibration.gripper_snap_open_threshold):
        return float(calibration.max_gripper_width)
    return float(calibration.min_gripper_width)


def _gripper_width(points: np.ndarray, calibration: FrankaTeleopCalibration) -> float:
    openness = hand_openness_ratio(points)
    if openness is None:
        return calibration.max_gripper_width
    span = float(calibration.gripper_openness_open - calibration.gripper_openness_closed)
    if span < 1e-6:
        return calibration.max_gripper_width
    normalized = float(np.clip((openness - calibration.gripper_openness_closed) / span, 0.0, 1.0))
    return _gripper_width_from_openness(normalized, calibration)


def advance_gripper_width(
    current: float,
    target: float,
    dt: float,
    *,
    response_tau_s: float = 0.045,
    snap_closed: bool = True,
) -> float:
    """First-order smoothing for the physical gripper command (metres, total span).

    ``snap_closed=True`` (Genesis teleop): a shut command jumps to 0 immediately.
    Newton MuJoCo needs ``snap_closed=False`` plus a larger tau — slamming the
    fingers into a prop ejects it (see newton.examples ik_cube_stacking, ~1 s close).
    """
    if not np.isfinite(target):
        return float(current)
    target = float(target)
    if snap_closed and target <= 0.001:
        return 0.0
    if snap_closed and target >= 0.079:
        return 0.080
    tau = max(float(response_tau_s), 1e-4)
    if snap_closed and target > float(current) + 0.005:
        tau = min(tau, 0.012)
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
        base_yaw_rad=float(calibration.franka_base_yaw_rad),
    )
    if rotation is None:
        return None
    vertical_offset = float(control.get("vertical_offset_m", 0.0))
    if not np.isfinite(vertical_offset):
        return None
    palm = np.mean(points[[0, 5, 9, 13, 17]], axis=0)
    base_yaw_rad = float(calibration.franka_base_yaw_rad)
    relative_world = robot_relative_from_camera(palm, transform, base_yaw_rad=base_yaw_rad)
    reach_scale = float(control.get("reach_scale", 1.0))
    if not np.isfinite(reach_scale):
        return None
    local_rel = _rotate_xy(relative_world, -base_yaw_rad)
    local_rel = local_rel * np.asarray(calibration.position_scale, dtype=float)
    local_rel[0] *= float(np.clip(reach_scale, 0.25, 3.0))
    relative = _rotate_xy(local_rel, base_yaw_rad)
    relative[2] += vertical_offset
    tracking_mode = str(control.get("tracking_mode", "shoulder"))
    if tracking_mode != "palm":
        length = float(np.linalg.norm(relative))
        if length > calibration.max_reach_m and length > 1e-9:
            relative = relative * (calibration.max_reach_m / length)
    elbow = _elbow_preference(body, points[0], hand) if isinstance(body, dict) and body else -1.6
    gripper = _gripper_width(points, calibration)
    packet_openness = _packet_hand_openness(control, hand)
    if packet_openness is not None:
        # Camera bridge openness used to fully replace landmark-based width. When the
        # bridge sticks at "open" while the fist is real, the jaw never closes — take
        # the more-closed of the two instead.
        packet_gripper = _gripper_width_from_openness(packet_openness, calibration)
        gripper = float(min(gripper, packet_gripper))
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

    def __init__(
        self,
        initial_target: FrankaHandTarget | None = None,
        *,
        max_step_m: float = 0.035,
    ) -> None:
        self._target: FrankaHandTarget | None = initial_target
        self._max_step_m = float(max_step_m)

    def seed(self, target: FrankaHandTarget | None) -> None:
        """Replace the filtered target (keyboard nudge / scene reset / first lock)."""
        self._target = target

    def update(self, target: FrankaHandTarget | None) -> FrankaHandTarget | None:
        if target is None:
            return None
        if self._target is None:
            self._target = target
            return target
        previous = self._target
        requested = np.asarray(target.position, dtype=float)
        delta = requested - previous.position
        step = float(np.linalg.norm(delta))
        max_step = max(self._max_step_m, 1e-6)
        if step > max_step:
            delta = delta * (max_step / step)
        position = previous.position + delta
        rotation = _slerp(previous.rotation_wxyz, target.rotation_wxyz, 0.82)
        gripper = float(target.gripper_width)
        elbow = float(previous.elbow_preference + 0.35 * (target.elbow_preference - previous.elbow_preference))
        self._target = FrankaHandTarget(position, rotation, gripper, elbow)
        return self._target
