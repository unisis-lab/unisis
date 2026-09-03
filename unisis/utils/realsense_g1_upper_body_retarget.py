"""Map RealSense palms onto G1 wrist targets for arm IK.

Live packets are shoulder-centred.  After the D435 180° mount and selfie path,
+X is screen-right, +Y is up, +Z is away from the lens.  Palm pose is rotated
into G1 axes (+X forward, +Y left, +Z up) relative to that side's shoulder.
Arm joints are solved later by Genesis IK; fingers stay joint-space.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


LEFT_FTP_JOINTS = (
    "left_thumb_1_joint", "left_thumb_2_joint",
    "left_index_1_joint", "left_index_2_joint",
    "left_middle_1_joint", "left_middle_2_joint",
    "left_ring_1_joint", "left_ring_2_joint",
    "left_little_1_joint", "left_little_2_joint",
)
RIGHT_FTP_JOINTS = tuple(name.replace("left_", "right_", 1) for name in LEFT_FTP_JOINTS)

LOCKED_WAIST = np.zeros(3, dtype=float)
HANGING_ARM = np.array([0.0, 0.0, 0.0, 1.40, 0.0, 0.0, 0.0])
MAX_REACH_M = 0.58

LEFT_SHOULDER, RIGHT_SHOULDER = 12, 11
LEFT_WRIST, RIGHT_WRIST = 16, 15
# Packet: +X screen-right, +Y up, +Z away.  G1: +X forward, +Y left, +Z up.
CAMERA_TO_G1 = np.array([
    [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=float)


def camera_point_to_g1_world(point: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return np.asarray(origin, dtype=float) + CAMERA_TO_G1 @ np.asarray(point, dtype=float)


@dataclass(frozen=True)
class G1PalmTarget:
    """Palm position relative to the shoulder midpoint, in G1 axes (metres)."""

    relative_position: np.ndarray
    rotation_wxyz: np.ndarray


@dataclass(frozen=True)
class G1UpperBodyTarget:
    waist: np.ndarray
    left_palm: G1PalmTarget | None
    right_palm: G1PalmTarget | None
    left_hand: dict[str, float]
    right_hand: dict[str, float]


def _vector(value: object) -> np.ndarray | None:
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return vector if vector.shape == (3,) and np.all(np.isfinite(vector)) else None


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-7 else None


def _angle(first: np.ndarray, vertex: np.ndarray, last: np.ndarray) -> float:
    left, right = _unit(first - vertex), _unit(last - vertex)
    if left is None or right is None:
        return 0.0
    return float(np.arccos(np.clip(np.dot(left, right), -1.0, 1.0)))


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
        scale = 2.0 * np.sqrt(
            1.0 + matrix[index, index] - matrix[next_index, next_index] - matrix[last_index, last_index]
        )
        quaternion = np.zeros(4)
        quaternion[index + 1] = 0.25 * scale
        quaternion[0] = (matrix[last_index, next_index] - matrix[next_index, last_index]) / scale
        quaternion[next_index + 1] = (matrix[next_index, index] + matrix[index, next_index]) / scale
        quaternion[last_index + 1] = (matrix[last_index, index] + matrix[index, last_index]) / scale
    return quaternion / max(float(np.linalg.norm(quaternion)), 1e-12)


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


def _empty_hand(side: str) -> dict[str, float]:
    joints = LEFT_FTP_JOINTS if side == "left" else RIGHT_FTP_JOINTS
    return {name: 0.0 for name in joints}


def _finger_values(hand: np.ndarray, side: str) -> dict[str, float]:
    joints = LEFT_FTP_JOINTS if side == "left" else RIGHT_FTP_JOINTS
    result: dict[str, float] = {}
    result[joints[0]] = float(np.clip(np.pi - _angle(hand[0], hand[1], hand[2]), 0.0, 1.16))
    result[joints[1]] = float(np.clip(np.pi - _angle(hand[1], hand[2], hand[3]), 0.0, .586))
    for output, (mcp, pip, dip) in zip(range(2, 10, 2), ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))):
        result[joints[output]] = float(np.clip(np.pi - _angle(hand[0], hand[mcp], hand[pip]), 0.0, 1.57))
        result[joints[output + 1]] = float(np.clip(np.pi - _angle(hand[mcp], hand[pip], hand[dip]), 0.0, 1.57))
    return result


def _clip_reach(relative: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(relative))
    if length <= MAX_REACH_M or length < 1e-9:
        return relative
    return relative * (MAX_REACH_M / length)


def _palm_rotation(hand: np.ndarray) -> np.ndarray | None:
    across = _unit(CAMERA_TO_G1 @ (hand[5] - hand[17]))
    forward = _unit(CAMERA_TO_G1 @ (hand[9] - hand[0]))
    if across is None or forward is None:
        return None
    normal = _unit(np.cross(across, forward))
    if normal is None:
        return None
    forward = _unit(np.cross(normal, across))
    if forward is None:
        return None
    return _quat_wxyz(np.column_stack((across, forward, normal)))


def _palm_target(hand: np.ndarray | None, wrist: np.ndarray | None) -> G1PalmTarget | None:
    # Packet points are already shoulder-midpoint relative; keep that so overlay and IK share one frame.
    if hand is not None:
        palm = np.mean(hand[[0, 5, 9, 13, 17]], axis=0)
        rotation = _palm_rotation(hand)
        if rotation is None:
            rotation = np.array([1.0, 0.0, 0.0, 0.0])
    elif wrist is not None:
        palm = wrist
        rotation = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        return None
    relative = _clip_reach(CAMERA_TO_G1 @ palm)
    return G1PalmTarget(relative_position=relative, rotation_wxyz=rotation)


class G1UpperBodyRetargeter:
    """Emit palm poses for G1 arm IK; torso stays locked on the robot."""

    @staticmethod
    def _body(packet: dict[str, Any], index: int) -> np.ndarray | None:
        body = packet.get("body")
        return _vector(body.get(str(index))) if isinstance(body, dict) else None

    @staticmethod
    def _hand(packet: dict[str, Any], side: str) -> np.ndarray | None:
        hands = packet.get("hands")
        raw = hands.get(side) if isinstance(hands, dict) else None
        try:
            hand = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            return None
        return hand if hand.shape == (21, 3) and np.all(np.isfinite(hand)) else None

    def update(self, packet: dict[str, Any]) -> G1UpperBodyTarget | None:
        if not isinstance(packet, dict) or packet.get("source") != "realsense-depth":
            return None
        left_shoulder = self._body(packet, LEFT_SHOULDER)
        right_shoulder = self._body(packet, RIGHT_SHOULDER)
        if left_shoulder is None or right_shoulder is None:
            return None
        left_hand, right_hand = self._hand(packet, "left"), self._hand(packet, "right")
        left_palm = _palm_target(left_hand, self._body(packet, LEFT_WRIST))
        right_palm = _palm_target(right_hand, self._body(packet, RIGHT_WRIST))
        if left_palm is None and right_palm is None:
            return None
        return G1UpperBodyTarget(
            waist=LOCKED_WAIST.copy(),
            left_palm=left_palm,
            right_palm=right_palm,
            left_hand=_finger_values(left_hand, "left") if left_hand is not None else _empty_hand("left"),
            right_hand=_finger_values(right_hand, "right") if right_hand is not None else _empty_hand("right"),
        )


class StableG1UpperBodyTarget:
    """Blend palm pose updates so MediaPipe jitter does not snap the robot."""

    def __init__(self, alpha: float = 0.85) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self._target: G1UpperBodyTarget | None = None

    def _blend_vector(self, previous: np.ndarray, incoming: np.ndarray) -> np.ndarray:
        return previous * (1.0 - self.alpha) + incoming * self.alpha

    def _blend_palm(self, previous: G1PalmTarget | None, incoming: G1PalmTarget | None) -> G1PalmTarget | None:
        if incoming is None:
            return previous
        if previous is None:
            return G1PalmTarget(
                relative_position=np.asarray(incoming.relative_position, dtype=float).copy(),
                rotation_wxyz=np.asarray(incoming.rotation_wxyz, dtype=float).copy(),
            )
        return G1PalmTarget(
            relative_position=self._blend_vector(previous.relative_position, incoming.relative_position),
            rotation_wxyz=_slerp(previous.rotation_wxyz, incoming.rotation_wxyz, self.alpha),
        )

    def _blend_hand(self, previous: dict[str, float], incoming: dict[str, float]) -> dict[str, float]:
        return {name: previous.get(name, 0.0) * (1.0 - self.alpha) + incoming.get(name, 0.0) * self.alpha for name in incoming}

    def update(self, target: G1UpperBodyTarget | None) -> G1UpperBodyTarget | None:
        if target is None:
            return self._target
        if self._target is None:
            self._target = G1UpperBodyTarget(
                waist=LOCKED_WAIST.copy(),
                left_palm=self._blend_palm(None, target.left_palm),
                right_palm=self._blend_palm(None, target.right_palm),
                left_hand=dict(target.left_hand),
                right_hand=dict(target.right_hand),
            )
            return self._target
        previous = self._target
        self._target = G1UpperBodyTarget(
            waist=LOCKED_WAIST.copy(),
            left_palm=self._blend_palm(previous.left_palm, target.left_palm),
            right_palm=self._blend_palm(previous.right_palm, target.right_palm),
            left_hand=self._blend_hand(previous.left_hand, target.left_hand),
            right_hand=self._blend_hand(previous.right_hand, target.right_hand),
        )
        return self._target
