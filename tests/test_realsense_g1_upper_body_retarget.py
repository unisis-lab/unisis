from __future__ import annotations

import numpy as np

from unisis.utils.realsense_g1_upper_body_retarget import (
    G1UpperBodyRetargeter,
    LOCKED_WAIST,
    camera_point_to_g1_world,
)


def _hand(wrist: np.ndarray, direction: np.ndarray) -> list[list[float]]:
    points = np.zeros((21, 3), dtype=float)
    points[0] = wrist
    points[5] = wrist + np.array([-0.04, 0.0, 0.02])
    points[9] = wrist + direction * 0.08
    points[13] = wrist + np.array([0.02, 0.0, 0.02])
    points[17] = wrist + np.array([0.04, 0.0, 0.02])
    for index in range(1, 21):
        if index not in (5, 9, 13, 17):
            points[index] = wrist + direction * (0.02 * ((index % 4) + 1))
    return points.tolist()


def _packet(*, left_arm: np.ndarray, right_arm: np.ndarray, left_wrist: np.ndarray, right_wrist: np.ndarray) -> dict[str, object]:
    """Live native_demo frame: +X screen-right, +Y up, +Z away from the lens."""
    left_shoulder = np.array([-0.18, 0.0, 0.0])
    right_shoulder = np.array([0.18, 0.0, 0.0])
    body = {
        "0": [0.0, 0.20, 0.02],
        "11": right_shoulder.tolist(),
        "12": left_shoulder.tolist(),
        "13": (right_shoulder + right_arm).tolist(),
        "14": (left_shoulder + left_arm).tolist(),
        "15": (right_shoulder + right_arm + right_wrist).tolist(),
        "16": (left_shoulder + left_arm + left_wrist).tolist(),
        "23": [0.10, -0.45, 0.04],
        "24": [-0.10, -0.45, 0.04],
    }
    return {
        "source": "realsense-depth",
        "body": body,
        "hands": {
            "left": _hand(np.asarray(body["16"], dtype=float), left_wrist),
            "right": _hand(np.asarray(body["15"], dtype=float), right_wrist),
        },
    }


def hanging_packet() -> dict[str, object]:
    down, along = np.array([0.0, -0.28, 0.0]), np.array([0.0, -0.24, 0.0])
    return _packet(left_arm=down, right_arm=down, left_wrist=along, right_wrist=along)


def forward_packet() -> dict[str, object]:
    toward_camera, along = np.array([0.0, 0.04, -0.28]), np.array([0.0, 0.0, -0.24])
    return _packet(left_arm=toward_camera, right_arm=toward_camera, left_wrist=along, right_wrist=along)


def both_arms_to_person_right_packet() -> dict[str, object]:
    to_right, along = np.array([0.28, 0.04, 0.0]), np.array([0.24, 0.0, 0.0])
    return _packet(left_arm=to_right, right_arm=to_right, left_wrist=along, right_wrist=along)


def tpose_packet() -> dict[str, object]:
    return _packet(
        left_arm=np.array([-0.28, 0.02, 0.0]),
        right_arm=np.array([0.28, 0.02, 0.0]),
        left_wrist=np.array([-0.24, 0.0, 0.0]),
        right_wrist=np.array([0.24, 0.0, 0.0]),
    )


def asymmetric_packet() -> dict[str, object]:
    down, along_down = np.array([0.0, -0.28, 0.0]), np.array([0.0, -0.24, 0.0])
    toward_camera, along_fwd = np.array([0.0, 0.04, -0.28]), np.array([0.0, 0.0, -0.24])
    return _packet(left_arm=toward_camera, right_arm=down, left_wrist=along_fwd, right_wrist=along_down)


def test_hanging_palms_point_down_in_g1() -> None:
    target = G1UpperBodyRetargeter().update(hanging_packet())

    assert target is not None
    np.testing.assert_allclose(target.waist, LOCKED_WAIST)
    assert target.left_palm is not None and target.right_palm is not None
    assert target.left_palm.relative_position[2] < -0.3
    assert target.right_palm.relative_position[2] < -0.3
    assert abs(target.left_palm.relative_position[0]) < 0.15
    assert abs(target.right_palm.relative_position[0]) < 0.15


def test_reach_toward_camera_puts_palm_in_front_of_shoulder() -> None:
    target = G1UpperBodyRetargeter().update(forward_packet())

    assert target is not None
    assert target.left_palm is not None and target.right_palm is not None
    assert target.left_palm.relative_position[0] > 0.3
    assert target.right_palm.relative_position[0] > 0.3


def test_both_arms_to_person_right_move_negative_g1_y() -> None:
    target = G1UpperBodyRetargeter().update(both_arms_to_person_right_packet())

    assert target is not None
    assert target.left_palm is not None and target.right_palm is not None
    assert target.left_palm.relative_position[1] < -0.3
    assert target.right_palm.relative_position[1] < -0.3


def test_tpose_puts_left_palm_on_g1_left_and_right_on_g1_right() -> None:
    target = G1UpperBodyRetargeter().update(tpose_packet())

    assert target is not None
    assert target.left_palm is not None and target.right_palm is not None
    assert target.left_palm.relative_position[1] > 0.3
    assert target.right_palm.relative_position[1] < -0.3


def test_left_forward_right_down_only_moves_left_palm_forward() -> None:
    target = G1UpperBodyRetargeter().update(asymmetric_packet())

    assert target is not None
    assert target.left_palm is not None and target.right_palm is not None
    assert target.left_palm.relative_position[0] > 0.3
    assert target.right_palm.relative_position[2] < -0.3
    assert abs(target.right_palm.relative_position[0]) < 0.15


def test_non_depth_packet_cannot_control_g1() -> None:
    packet = hanging_packet()
    packet["source"] = "mediapipe-world"

    assert G1UpperBodyRetargeter().update(packet) is None


def test_reach_toward_camera_lands_in_front_of_g1() -> None:
    origin = np.zeros(3)
    world = camera_point_to_g1_world(np.array([0.0, 0.0, -0.30]), origin)

    assert world[0] > 0.2
    assert abs(world[1]) < 1e-9
    assert abs(world[2]) < 1e-9


def test_anatomical_left_lands_on_g1_left() -> None:
    origin = np.zeros(3)
    left = camera_point_to_g1_world(np.array([-0.18, 0.0, 0.0]), origin)
    right = camera_point_to_g1_world(np.array([0.18, 0.0, 0.0]), origin)

    assert left[1] > right[1]


def test_packet_up_lands_above_g1_origin() -> None:
    world = camera_point_to_g1_world(np.array([0.0, 0.20, 0.0]), np.zeros(3))

    assert world[2] > 0.1
