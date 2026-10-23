from __future__ import annotations

import numpy as np

from unisis.teleop.retarget.franka import (
    FrankaHandTarget,
    FrankaTeleopCalibration,
    RelativeFrankaPose,
    StableFrankaTarget,
    _matrix_from_quat_wxyz,
    advance_gripper_width,
    apply_franka_vertical_offset,
    camera_point_to_franka_world,
    hand_openness_ratio,
    retarget_franka,
)


def measured_hand() -> np.ndarray:
    points = np.zeros((21, 3), dtype=float)
    # Mid-relative: hand toward the camera (live packet −Z).
    points[0] = [0.00, 0.00, -0.30]
    points[1:5] = [[-0.02, 0.01, -0.30], [-0.04, 0.03, -0.30], [-0.06, 0.05, -0.30], [-0.07, 0.07, -0.30]]
    for mcp, pip, dip, tip, x in ((5, 6, 7, 8, 0.04), (9, 10, 11, 12, 0.0), (13, 14, 15, 16, -0.03), (17, 18, 19, 20, -0.06)):
        points[mcp] = [x, 0.04, -0.30]
        points[pip] = [x, 0.075, -0.30]
        points[dip] = [x, 0.105, -0.30]
        points[tip] = [x, 0.130, -0.30]
    return points


def measured_body() -> dict[str, list[float]]:
    return {
        "11": [-0.18, 0.00, 0.0],
        "12": [0.18, 0.00, 0.0],
        "13": [-0.10, -0.10, -0.15],
        "14": [0.10, -0.10, -0.15],
    }


def flat_hand(*, palm_down: bool, hand: str = "left") -> np.ndarray:
    """Canonical metric hand in native camera coordinates, fingers toward camera."""
    points = np.zeros((21, 3), dtype=float)
    points[:] = [0.0, 0.0, -0.30]
    across_sign = 1.0 if hand == "left" else -1.0
    if not palm_down:
        across_sign *= -1.0
    points[5] = [0.05 * across_sign, 0.0, -0.35]
    points[17] = [-0.05 * across_sign, 0.0, -0.35]
    points[9] = [0.0, 0.0, -0.40]
    points[4] = [-0.03, 0.0, -0.36]
    points[8] = [0.03, 0.0, -0.42]
    return points


def pointing_hand(direction: str) -> np.ndarray:
    """RGB-aligned hand: +X screen-right, +Y up, +Z away. Fingers along one axis."""
    points = np.zeros((21, 3), dtype=float)
    points[:] = [0.0, 0.0, -0.30]
    offset = {
        "down": np.array([0.0, -0.10, 0.0]),
        "up": np.array([0.0, 0.10, 0.0]),
        "left": np.array([-0.10, 0.0, 0.0]),
        "right": np.array([0.10, 0.0, 0.0]),
    }[direction]
    points[5] = points[0] + offset + np.array([0.03, 0.0, 0.0])
    points[17] = points[0] + offset + np.array([-0.03, 0.0, 0.0])
    points[9] = points[0] + offset
    return points


def tool_approach_axis(quaternion: np.ndarray) -> np.ndarray:
    return _matrix_from_quat_wxyz(quaternion)[:, 2]


def closed_hand() -> np.ndarray:
    hand = measured_hand().copy()
    palm = np.mean(hand[[0, 5, 9, 13, 17]], axis=0)
    for index in (4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20):
        delta = hand[index] - palm
        hand[index] = palm + 0.18 * delta
    hand[4] = palm + np.array([0.012, 0.010, 0.0])
    hand[8] = palm + np.array([-0.012, 0.008, 0.0])
    return hand


def test_hand_openness_increases_when_fingers_extend() -> None:
    closed = hand_openness_ratio(closed_hand())
    open_hand = hand_openness_ratio(measured_hand())
    assert closed is not None and open_hand is not None
    assert open_hand > closed + 0.20


def knuckles_to_camera_fist() -> np.ndarray:
    """Back-of-hand fist: tips near MCPs, hallucinated thumb far aside."""
    hand = measured_hand().copy()
    for mcp, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
        hand[tip] = hand[mcp] + 0.15 * (hand[tip] - hand[mcp])
        pip = tip - 2
        dip = tip - 1
        hand[pip] = hand[mcp] + 0.40 * (hand[tip] - hand[mcp])
        hand[dip] = hand[mcp] + 0.70 * (hand[tip] - hand[mcp])
    hand[4] = hand[0] + np.array([-0.10, 0.03, 0.05])
    return hand


def hidden_thumb_four_finger_pinch() -> np.ndarray:
    """Four fingertips bunched; thumb far aside; fingers curled (fist, not release)."""
    hand = knuckles_to_camera_fist()
    bunch = np.mean(hand[[8, 12, 16, 20]], axis=0)
    for index in (8, 12, 16, 20):
        hand[index] = bunch
    hand[4] = hand[0] + np.array([-0.09, 0.02, 0.04])
    return hand


def thumb_spread_four_fingers_extended() -> np.ndarray:
    """Four fingers extended together; thumb clearly abducted away = release."""
    hand = measured_hand().copy()
    hand[4] = hand[0] + np.array([0.0, -0.14, 0.02])
    return hand


def palmar_five_finger_pinch() -> np.ndarray:
    """Palm facing camera: five tips gather, fingers still long (not a fist)."""
    hand = measured_hand().copy()
    tips = hand[[8, 12, 16, 20]]
    bunch = np.mean(tips, axis=0)
    for index in (8, 12, 16, 20):
        hand[index] = hand[index] + 0.55 * (bunch - hand[index])
    bunch = np.mean(hand[[8, 12, 16, 20]], axis=0)
    hand[4] = bunch + np.array([-0.012, -0.008, 0.0])
    return hand


def test_palmar_five_finger_pinch_counts_as_closed() -> None:
    pinched = hand_openness_ratio(palmar_five_finger_pinch())
    opened = hand_openness_ratio(measured_hand())
    assert pinched is not None and opened is not None
    assert pinched < 0.20
    assert opened > 0.65


def test_four_finger_bunch_with_hidden_thumb_counts_as_closed() -> None:
    bunched = hand_openness_ratio(hidden_thumb_four_finger_pinch())
    opened = hand_openness_ratio(measured_hand())
    assert bunched is not None and opened is not None
    assert bunched < 0.15
    assert opened > bunched + 0.40


def adducted_extended_fingers_facing_camera() -> np.ndarray:
    """Palm parallel to the image, fingers straight but held side by side.

    This is the pose that used to be misread as a pinch: the four fingertips
    sit close together even though the hand is fully open.
    """
    hand = measured_hand().copy()
    for column, (mcp, pip, dip, tip) in enumerate(
        ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
    ):
        x = 0.018 - 0.012 * column  # Fingers touching: ~1.2 cm apart, not splayed.
        for index, y in ((mcp, 0.04), (pip, 0.075), (dip, 0.105), (tip, 0.130)):
            hand[index] = [x, y, -0.30]
    # Thumb folded along the palm edge (not abducted) — still an open hand.
    hand[4] = [0.030, 0.055, -0.30]
    return hand


def test_adducted_extended_fingers_count_as_open() -> None:
    openness = hand_openness_ratio(adducted_extended_fingers_facing_camera())
    assert openness is not None
    assert openness == 1.0


def test_thumb_spread_with_extended_four_fingers_counts_as_open() -> None:
    release = hand_openness_ratio(thumb_spread_four_fingers_extended())
    closed = hand_openness_ratio(hidden_thumb_four_finger_pinch())
    assert release is not None and closed is not None
    assert release > 0.65
    assert closed < 0.15


def test_knuckles_to_camera_fist_with_hidden_thumb_counts_as_closed() -> None:
    fist = hand_openness_ratio(knuckles_to_camera_fist())
    opened = hand_openness_ratio(measured_hand())
    assert fist is not None and opened is not None
    assert fist < 0.10
    assert opened > 0.50


def test_gripper_width_tracks_full_hand_open_close() -> None:
    calibration = FrankaTeleopCalibration()
    closed = retarget_franka(closed_hand(), measured_body(), {}, "right", calibration)
    open_target = retarget_franka(measured_hand(), measured_body(), {}, "right", calibration)
    assert closed is not None and open_target is not None
    assert closed.gripper_width < 0.020
    assert open_target.gripper_width > 0.045
    assert open_target.gripper_width > closed.gripper_width + 0.025


def test_packet_hand_openness_drives_gripper() -> None:
    """Jaw command is binary: anything short of fully open shuts it."""
    calibration = FrankaTeleopCalibration()
    opened = retarget_franka(measured_hand(), measured_body(), {}, "right", calibration)
    forced_shut = retarget_franka(
        measured_hand(), measured_body(), {"hand_openness": {"right": 0.0}}, "right", calibration
    )
    snapped_pinch = retarget_franka(
        measured_hand(), measured_body(), {"hand_openness": {"right": 0.18}}, "right", calibration
    )
    partial = retarget_franka(
        measured_hand(), measured_body(), {"hand_openness": {"right": 0.35}}, "right", calibration
    )
    packet_says_open = retarget_franka(
        closed_hand(), measured_body(), {"hand_openness": {"right": 1.0}}, "right", calibration
    )

    assert opened is not None and forced_shut is not None and snapped_pinch is not None
    assert partial is not None and packet_says_open is not None
    assert np.isclose(forced_shut.gripper_width, calibration.min_gripper_width)
    assert np.isclose(snapped_pinch.gripper_width, calibration.min_gripper_width)
    # No intermediate jaw state: a partial openness reads as shut, not half open.
    assert np.isclose(partial.gripper_width, calibration.min_gripper_width)
    # Packet "open" must not override a clear local fist — take the more-closed of the two.
    assert np.isclose(packet_says_open.gripper_width, calibration.min_gripper_width)
    assert np.isclose(opened.gripper_width, calibration.max_gripper_width)


def test_advance_gripper_width_moves_toward_target_without_overshoot() -> None:
    current = 0.080
    target = 0.010
    for _ in range(80):
        current = advance_gripper_width(current, target, 0.004)
    assert 0.010 <= current <= 0.020


def test_retarget_maps_depth_motion_and_thumb_index_span() -> None:
    hand = measured_hand()
    target = retarget_franka(hand, measured_body(), {"vertical_offset_m": 0.03}, "left", FrankaTeleopCalibration())
    toward_camera = hand.copy()
    toward_camera[:, 2] -= 0.10
    near_target = retarget_franka(toward_camera, measured_body(), {"vertical_offset_m": 0.03}, "left", FrankaTeleopCalibration())

    assert target is not None and near_target is not None
    assert np.isclose(np.linalg.norm(target.rotation_wxyz), 1.0)
    assert 0.004 <= target.gripper_width <= 0.080
    # Toward camera (−Z) becomes Franka +X forward.
    assert near_target.position[0] > target.position[0]


def test_runtime_human_right_palm_down_maps_to_downward_franka_tool_after_label_swap() -> None:
    calibration = FrankaTeleopCalibration()
    runtime_right_points = pointing_hand("down")

    target = retarget_franka(runtime_right_points, measured_body(), {}, "right", calibration)

    assert target is not None
    np.testing.assert_allclose(tool_approach_axis(target.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)


def test_relative_pose_rotation_is_absolute_not_defined_by_first_visible_hand_pose() -> None:
    calibration = FrankaTeleopCalibration()
    palm_up = retarget_franka(pointing_hand("up"), measured_body(), {}, "left", calibration)
    palm_down = retarget_franka(pointing_hand("down"), measured_body(), {}, "left", calibration)
    pose = RelativeFrankaPose(calibration=calibration)

    pose.update(palm_up)
    result = pose.update(palm_down)

    assert result is not None
    np.testing.assert_allclose(tool_approach_axis(result.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)


def test_finger_direction_snaps_to_down_up_left_right() -> None:
    calibration = FrankaTeleopCalibration()
    expected = {
        "down": [0.0, 0.0, -1.0],
        "up": [0.0, 0.0, 1.0],
        "left": [0.0, 1.0, 0.0],
        "right": [0.0, -1.0, 0.0],
        "forward": [1.0, 0.0, 0.0],
    }
    for direction, axis in expected.items():
        control = {"finger_cardinal": {"right": direction}}
        if direction == "forward":
            hand = pointing_hand("down")
            hand[:, 2] -= 0.12
            target = retarget_franka(hand, measured_body(), control, "right", calibration)
        else:
            target = retarget_franka(pointing_hand(direction), measured_body(), control, "right", calibration)
        assert target is not None
        np.testing.assert_allclose(tool_approach_axis(target.rotation_wxyz), axis, atol=1e-6)


def pointing_hand_with_wrist_roll(direction: str, roll_deg: float) -> np.ndarray:
    """Same cardinal pose as ``pointing_hand`` but with extra twist about the wrist."""
    hand = pointing_hand(direction)
    wrist = hand[0].copy()
    angle = float(np.deg2rad(roll_deg))
    # Camera +Y is up; twisting about the approach axis is a roll in the XZ plane for "down".
    axis = {
        "down": np.array([0.0, 1.0, 0.0]),
        "up": np.array([0.0, 1.0, 0.0]),
        "left": np.array([0.0, 0.0, 1.0]),
        "right": np.array([0.0, 0.0, 1.0]),
    }[direction]
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    skew = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    rotation = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
    for index in range(hand.shape[0]):
        offset = hand[index] - wrist
        hand[index] = wrist + rotation @ offset
    return hand


def gripper_roll_angle(quaternion: np.ndarray) -> float:
    """Signed roll about tool +Z in robot frame (radians)."""
    x_axis = _matrix_from_quat_wxyz(quaternion)[:, 0]
    return float(np.arctan2(x_axis[1], x_axis[0]))


def test_unlocked_wrist_twist_keeps_down_and_does_not_roll() -> None:
    calibration = FrankaTeleopCalibration()
    control = {"finger_cardinal": {"right": "down"}, "orientation_locked": False}
    neutral = retarget_franka(pointing_hand_with_wrist_roll("down", 0.0), measured_body(), control, "right", calibration)
    rolled = retarget_franka(pointing_hand_with_wrist_roll("down", 40.0), measured_body(), control, "right", calibration)

    assert neutral is not None and rolled is not None
    np.testing.assert_allclose(tool_approach_axis(neutral.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(tool_approach_axis(rolled.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)
    assert abs(gripper_roll_angle(rolled.rotation_wxyz) - gripper_roll_angle(neutral.rotation_wxyz)) < np.deg2rad(5.0)


def test_cardinal_down_keeps_approach_but_wrist_roll_changes_tool_orientation() -> None:
    calibration = FrankaTeleopCalibration()
    control = {"finger_cardinal": {"right": "down"}, "orientation_locked": True}
    neutral = retarget_franka(pointing_hand_with_wrist_roll("down", 0.0), measured_body(), control, "right", calibration)
    rolled = retarget_franka(pointing_hand_with_wrist_roll("down", 35.0), measured_body(), control, "right", calibration)

    assert neutral is not None and rolled is not None
    np.testing.assert_allclose(tool_approach_axis(neutral.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(tool_approach_axis(rolled.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)
    assert abs(gripper_roll_angle(rolled.rotation_wxyz) - gripper_roll_angle(neutral.rotation_wxyz)) > np.deg2rad(20.0)


def test_packet_palm_across_drives_roll_without_changing_locked_cardinal() -> None:
    calibration = FrankaTeleopCalibration()
    hand = pointing_hand("down")
    neutral_across = (hand[5] - hand[17]).tolist()
    rolled_hand = pointing_hand_with_wrist_roll("down", 40.0)
    rolled_across = (rolled_hand[5] - rolled_hand[17]).tolist()
    neutral = retarget_franka(
        hand,
        measured_body(),
        {"finger_cardinal": {"right": "down"}, "orientation_locked": True, "palm_across": {"right": neutral_across}},
        "right",
        calibration,
    )
    rolled = retarget_franka(
        hand,
        measured_body(),
        {"finger_cardinal": {"right": "down"}, "orientation_locked": True, "palm_across": {"right": rolled_across}},
        "right",
        calibration,
    )

    assert neutral is not None and rolled is not None
    np.testing.assert_allclose(tool_approach_axis(neutral.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(tool_approach_axis(rolled.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)
    assert abs(gripper_roll_angle(rolled.rotation_wxyz) - gripper_roll_angle(neutral.rotation_wxyz)) > np.deg2rad(20.0)


def test_rgb_finger_cardinal_overrides_3d_bones_that_point_left() -> None:
    calibration = FrankaTeleopCalibration()
    control = {"finger_cardinal": {"right": "down"}}

    target = retarget_franka(pointing_hand("left"), measured_body(), control, "right", calibration)

    assert target is not None
    np.testing.assert_allclose(tool_approach_axis(target.rotation_wxyz), [0.0, 0.0, -1.0], atol=1e-6)


def test_relative_pose_places_mid_relative_palm_on_robot_origin() -> None:
    first_raw = retarget_franka(measured_hand(), measured_body(), {"vertical_offset_m": 0.0}, "left", FrankaTeleopCalibration())
    pose = RelativeFrankaPose(world_anchor=np.array([0.45, 0.0, 0.40]))

    first = pose.update(first_raw)

    assert first is not None
    assert first.position[0] > 0.45
    assert abs(first.position[1] - 0.40) < 0.15 or abs(first.position[2] - 0.40) < 0.2


def test_hand_up_in_camera_raises_franka_endpoint() -> None:
    calibration = FrankaTeleopCalibration()
    pose = RelativeFrankaPose(world_anchor=np.array([0.45, 0.0, 0.40]), calibration=calibration)
    low = FrankaHandTarget(np.array([0.30, 0.0, -0.10]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    high = FrankaHandTarget(np.array([0.30, 0.0, 0.20]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)

    first = pose.update(low)
    raised = pose.update(high)

    assert first is not None and raised is not None
    assert raised.position[2] > first.position[2] + 0.20


def test_palm_at_bottom_of_rgb_maps_near_table_height() -> None:
    calibration = FrankaTeleopCalibration()
    target = FrankaHandTarget(np.array([0.50, 0.0, 0.42]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)

    from unisis.teleop.retarget.franka import apply_palm_image_height

    low = apply_palm_image_height(target, 0.95, calibration)

    high = apply_palm_image_height(target, 0.05, calibration)

    assert low is not None and high is not None
    assert low.position[2] < 0.25
    assert high.position[2] > 0.80


def test_palm_image_height_is_relative_to_franka_base_z() -> None:
    """Raised LIBERO mounts must shift image-Y height by pedestal base_z, not world ground."""
    from unisis.teleop.retarget.franka import apply_palm_image_height

    base_z = 0.82
    calibration = FrankaTeleopCalibration(franka_base_z=base_z)
    target = FrankaHandTarget(np.array([0.50, 0.0, base_z + 0.42]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    low = apply_palm_image_height(target, 0.95, calibration)
    high = apply_palm_image_height(target, 0.05, calibration)

    assert low is not None and high is not None
    assert low.position[2] < base_z + 0.25
    assert high.position[2] > base_z + 0.80
    assert high.position[2] - low.position[2] > 0.50

def test_palm_image_height_uses_table_mount_reach_on_libero_pedestal() -> None:
    from unisis.teleop.retarget.franka import apply_palm_image_height, franka_teleop_calibration_for_mount

    calibration = franka_teleop_calibration_for_mount([-0.66, 0.0], 0.82)
    target = FrankaHandTarget(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    low = apply_palm_image_height(target, 0.95, calibration)
    high = apply_palm_image_height(target, 0.05, calibration)

    assert low is not None and high is not None
    assert low.position[2] < 0.82 + 0.10
    assert high.position[2] > 0.82 + 0.45


def test_table_mount_calibration_widens_lateral_workspace() -> None:
    from unisis.teleop.retarget.franka import apply_palm_image_lateral, franka_teleop_calibration_for_mount

    floor = FrankaTeleopCalibration()
    kitchen = franka_teleop_calibration_for_mount([-0.66, 0.0], 0.82)
    target = FrankaHandTarget(np.array([0.0, 0.0, 0.4]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    floor_left = apply_palm_image_lateral(target, 0.0, floor)
    kitchen_left = apply_palm_image_lateral(target, 0.0, kitchen)

    assert floor_left is not None and kitchen_left is not None
    assert kitchen_left.position[1] > floor_left.position[1] + 0.10


def test_yaw_90_maps_left_to_world_minus_x_and_reach_to_world_plus_y() -> None:
    from unisis.teleop.retarget.franka import (
        apply_palm_depth_forward,
        apply_palm_image_lateral,
        franka_teleop_calibration_for_mount,
    )

    calibration = franka_teleop_calibration_for_mount([0.0, -0.2], 0.80, float(np.deg2rad(90.0)))
    target = FrankaHandTarget(np.array([0.0, 0.3, 1.1]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    left = apply_palm_image_lateral(target, 0.0, calibration)
    right = apply_palm_image_lateral(target, 1.0, calibration)
    close = apply_palm_depth_forward(target, 0.15, calibration)
    far = apply_palm_depth_forward(target, 0.55, calibration)

    assert left is not None and right is not None and close is not None and far is not None
    assert left.position[0] < right.position[0]
    assert close.position[1] > far.position[1]


def test_yaw_90_cardinal_forward_points_world_plus_y_like_pcb_mount() -> None:
    """PCB panda faces +Y; 'forward' must follow robot facing, not world +X (LIBERO feel)."""
    from unisis.teleop.retarget.franka import franka_teleop_calibration_for_mount

    calibration = franka_teleop_calibration_for_mount(
        [0.0, -0.40], 0.80, float(np.deg2rad(90.0))
    )
    expected = {
        "down": [0.0, 0.0, -1.0],
        "up": [0.0, 0.0, 1.0],
        # yaw 90°: robot +Y left → world −X; robot +X forward → world +Y
        "left": [-1.0, 0.0, 0.0],
        "right": [1.0, 0.0, 0.0],
        "forward": [0.0, 1.0, 0.0],
    }
    for direction, axis in expected.items():
        control = {"finger_cardinal": {"right": direction}}
        target = retarget_franka(
            pointing_hand("down" if direction == "forward" else direction),
            measured_body(),
            control,
            "right",
            calibration,
        )
        assert target is not None
        np.testing.assert_allclose(
            tool_approach_axis(target.rotation_wxyz), axis, atol=1e-6
        )


def test_palm_image_x_maps_left_and_right_symmetrically() -> None:
    from unisis.teleop.retarget.franka import apply_palm_image_lateral

    calibration = FrankaTeleopCalibration()
    target = FrankaHandTarget(np.array([0.50, 0.0, 0.42]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    left = apply_palm_image_lateral(target, 0.0, calibration)
    right = apply_palm_image_lateral(target, 1.0, calibration)
    center = apply_palm_image_lateral(target, 0.5, calibration)

    assert left is not None and right is not None and center is not None
    assert left.position[1] > 0.40
    assert right.position[1] < -0.40
    assert abs(center.position[1]) < 0.02
    assert abs(left.position[1] + right.position[1]) < 0.04


def test_hand_forward_moves_franka_forward() -> None:
    calibration = FrankaTeleopCalibration()
    pose = RelativeFrankaPose(world_anchor=np.array([0.45, 0.0, 0.40]), calibration=calibration)
    near = FrankaHandTarget(np.array([0.20, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    farther = FrankaHandTarget(np.array([0.40, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)

    first = pose.update(near)
    result = pose.update(farther)

    assert first is not None and result is not None
    assert result.position[0] >= first.position[0] + 0.14


def test_franka_vertical_slider_is_direct_robot_offset_not_camera_scaled_offset() -> None:
    calibration = FrankaTeleopCalibration()
    target = FrankaHandTarget(np.array([0.45, 0.0, 0.45]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)

    adjusted = apply_franka_vertical_offset(target, -0.20, calibration)

    assert adjusted is not None
    assert np.isclose(adjusted.position[2], 0.25)


def test_screen_right_maps_to_robot_right_after_upright_camera() -> None:
    calibration = FrankaTeleopCalibration()
    pose = RelativeFrankaPose(world_anchor=np.array([0.45, 0.0, 0.40]), calibration=calibration)
    center_hand = measured_hand()
    right_hand = center_hand.copy()
    # camera_aligned packets: screen-right decreases packet +X.
    right_hand[:, 0] -= 0.12
    center = retarget_franka(center_hand, measured_body(), {}, "right", calibration)
    right = retarget_franka(right_hand, measured_body(), {}, "right", calibration)

    first = pose.update(center)
    moved = pose.update(right)

    assert first is not None and moved is not None
    assert moved.position[1] < first.position[1] - 0.10


def test_toward_camera_lands_in_front_of_franka_origin() -> None:
    world = camera_point_to_franka_world(np.array([0.0, 0.0, -0.30]), np.array([0.45, 0.0, 0.40]))

    assert world[0] > 0.60
    assert abs(world[1] - 0.0) < 1e-9
    assert abs(world[2] - 0.40) < 1e-9


def test_elbow_preference_changes_when_human_elbow_bends() -> None:
    straight_body = measured_body()
    bent_body = measured_body()
    bent_body["13"] = [-0.10, 0.04, -0.15]

    straight = retarget_franka(measured_hand(), straight_body, {}, "left", FrankaTeleopCalibration())
    bent = retarget_franka(measured_hand(), bent_body, {}, "left", FrankaTeleopCalibration())

    assert straight is not None and bent is not None
    assert abs(straight.elbow_preference - bent.elbow_preference) > 0.15


def test_stabilizer_limits_single_frame_outlier_without_hiding_real_motion() -> None:
    base = retarget_franka(measured_hand(), measured_body(), {}, "left", FrankaTeleopCalibration())
    assert base is not None
    filter_ = StableFrankaTarget()
    first = filter_.update(base)
    spike = type(base)(base.position + np.array([0.0, 0.0, 1.0]), base.rotation_wxyz, 0.08, base.elbow_preference)
    filtered = filter_.update(spike)

    assert first is not None and filtered is not None
    assert np.linalg.norm(filtered.position - first.position) <= 0.081


def test_close_palm_depth_maps_far_forward_on_table() -> None:
    from unisis.teleop.retarget.franka import apply_palm_depth_forward

    calibration = FrankaTeleopCalibration()
    target = FrankaHandTarget(np.array([0.30, 0.0, 0.40]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    close = apply_palm_depth_forward(target, 0.15, calibration)
    far = apply_palm_depth_forward(target, 0.55, calibration)

    assert close is not None and far is not None
    assert close.position[0] > far.position[0] + 0.35


def test_palm_depth_forward_is_relative_to_franka_base_x() -> None:
    from unisis.teleop.retarget.franka import apply_palm_depth_forward

    base_x = -0.66
    calibration = FrankaTeleopCalibration(franka_base_z=0.82, franka_base_xy=np.array([base_x, 0.0]))
    target = FrankaHandTarget(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    close = apply_palm_depth_forward(target, 0.15, calibration)
    far = apply_palm_depth_forward(target, 0.55, calibration)

    assert close is not None and far is not None
    assert close.position[0] > far.position[0]
    assert close.position[0] > base_x + 0.20
    assert far.position[0] < close.position[0] - 0.15
    assert far.position[0] < base_x + 0.55


def test_workspace_clip_shifts_all_axes_with_pedestal_base() -> None:
    calibration = FrankaTeleopCalibration(franka_base_z=0.82, franka_base_xy=np.array([-0.66, 0.1]))
    low, high = calibration.world_workspace_bounds()

    np.testing.assert_allclose(low, [-0.58, -0.40, 0.98])
    np.testing.assert_allclose(high, [0.24, 0.60, 1.72])


def test_keyboard_planar_nudge_keeps_radius_about_base_column() -> None:
    from unisis.teleop.retarget.franka import nudge_franka_target_planar, nudge_franka_target_vertical

    calibration = FrankaTeleopCalibration()
    base = np.array([0.0, 0.0])
    target = FrankaHandTarget(np.array([0.55, 0.12, 0.42]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
    radius_before = float(np.linalg.norm(target.position[:2] - base))
    turned = nudge_franka_target_planar(target, base, float(np.deg2rad(15.0)), calibration)
    lifted = nudge_franka_target_vertical(target, 0.03, calibration)

    assert turned is not None and lifted is not None
    radius_after = float(np.linalg.norm(turned.position[:2] - base))
    assert abs(radius_after - radius_before) < 1e-6
    assert lifted.position[2] > target.position[2] + 0.025


def test_stabilizer_holds_millimetre_scale_position_noise_exactly_still() -> None:
    base = retarget_franka(measured_hand(), measured_body(), {}, "left", FrankaTeleopCalibration())
    assert base is not None
    filter_ = StableFrankaTarget()
    first = filter_.update(base)
    noise = type(base)(base.position + np.array([0.006, -0.004, 0.005]), base.rotation_wxyz, base.gripper_width, base.elbow_preference)

    result = filter_.update(noise)

    assert first is not None and result is not None
    assert abs(result.position[0] - noise.position[0]) < 1e-9
    assert abs(result.position[1] - noise.position[1]) < 1e-9
    assert abs(result.position[2] - noise.position[2]) < 1e-9


def locked_roll_control(across: list[float]) -> dict[str, object]:
    return {
        "orientation_locked": True,
        "finger_cardinal": {"right": "down"},
        "palm_across": {"right": across},
        "vertical_offset_m": 0.0,
    }


def image_plane_across(angle_deg: float) -> list[float]:
    """Palm span lying in the camera image plane (packet +X right, +Y up)."""
    angle = float(np.deg2rad(angle_deg))
    return [float(np.cos(angle)), float(np.sin(angle)), 0.0]


def test_locked_roll_tracks_palm_twist_parallel_to_the_image_plane() -> None:
    """Palm facing the camera with a downward lock: twist must rotate the tool.

    The 3-D palm span maps almost entirely to world Y/Z here, and world Z is the
    locked approach axis, so the projected measurement is blind to this twist.
    """
    from unisis.teleop.retarget.franka import LockedWristRoll

    calibration = FrankaTeleopCalibration()
    tracker = LockedWristRoll()
    hand = pointing_hand("down")
    seeded = retarget_franka(
        hand,
        measured_body(),
        locked_roll_control(image_plane_across(0.0)),
        "right",
        calibration,
        roll_tracker=tracker,
        dt=1.0 / 30.0,
    )
    assert seeded is not None
    start = tracker.angle_rad
    for step in range(1, 61):
        retarget_franka(
            hand,
            measured_body(),
            locked_roll_control(image_plane_across(float(step))),
            "right",
            calibration,
            roll_tracker=tracker,
            dt=1.0 / 30.0,
        )

    assert abs(tracker.angle_rad - start) > np.deg2rad(50.0)
    np.testing.assert_allclose(tracker.frame()[:, 2], [0.0, 0.0, -1.0], atol=1e-9)


def test_fold_angle_picks_representative_nearest_the_command() -> None:
    from unisis.teleop.retarget.franka import fold_angle_to_nearest

    assert abs(fold_angle_to_nearest(np.pi, 0.0, period=np.pi)) < 1e-9
    assert abs(fold_angle_to_nearest(np.deg2rad(179.0), 0.0, period=np.pi) - np.deg2rad(-1.0)) < 1e-9
    assert abs(fold_angle_to_nearest(np.deg2rad(10.0), np.deg2rad(170.0), period=np.pi) - np.deg2rad(190.0)) < 1e-9


def test_locked_roll_frame_is_orthonormal_and_keeps_the_locked_axis() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    axis = np.array([0.0, 0.0, -1.0])
    tracker = LockedWristRoll()
    tracker.update(axis, np.array([1.0, 0.0, 0.0]), None)
    for degrees in (0.0, 17.0, 63.0, 128.0):
        tracker.update(axis, np.array([np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees)), 0.0]), 0.5)
        frame = tracker.frame()
        np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-9)
        assert float(np.linalg.det(frame)) > 0.0
        np.testing.assert_allclose(frame[:, 2], axis, atol=1e-9)


def jaw_alignment(frame: np.ndarray, across: np.ndarray) -> float:
    """Jaw-axis agreement with the palm span, ignoring the half-turn symmetry."""
    span = np.asarray(across, dtype=float)
    span = span / float(np.linalg.norm(span))
    return abs(float(np.dot(frame[:, 0], span)))


def test_locked_roll_follows_a_continuous_hand_rotation() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    axis = np.array([0.0, 0.0, -1.0])
    tracker = LockedWristRoll()
    tracker.update(axis, np.array([1.0, 0.0, 0.0]), None)
    start = tracker.angle_rad
    final_across = np.array([np.cos(np.deg2rad(60.0)), np.sin(np.deg2rad(60.0)), 0.0])
    for step in range(1, 61):
        angle = np.deg2rad(step)
        tracker.update(axis, np.array([np.cos(angle), np.sin(angle), 0.0]), 1.0 / 30.0)

    # The jaw axis ends up on the rotated palm span, with only a small tracking lag.
    assert abs(tracker.angle_rad - start) > np.deg2rad(50.0)
    assert jaw_alignment(tracker.frame(), final_across) > np.cos(np.deg2rad(6.0))


def test_locked_roll_ignores_the_half_turn_jaw_symmetry_flip() -> None:
    """Index/pinky span sign flips must not rotate a parallel-jaw gripper by 180 degrees."""
    from unisis.teleop.retarget.franka import LockedWristRoll

    axis = np.array([0.0, 0.0, -1.0])
    tracker = LockedWristRoll()
    tracker.update(axis, np.array([1.0, 0.0, 0.0]), None)
    before = tracker.frame()
    for _ in range(20):
        tracker.update(axis, np.array([-1.0, 0.0, 0.0]), 1.0 / 30.0)

    np.testing.assert_allclose(tracker.frame(), before, atol=1e-6)


def test_locked_roll_holds_when_the_palm_span_is_degenerate() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    axis = np.array([0.0, 0.0, -1.0])
    tracker = LockedWristRoll()
    tracker.update(axis, np.array([1.0, 0.0, 0.0]), None)
    for angle in (30.0, 45.0):
        tracker.update(axis, np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0.0]), 0.5)
    held = tracker.frame()

    tracker.update(axis, np.array([0.0, 0.0, 1.0]), 1.0 / 30.0)
    tracker.update(axis, np.array([0.0, 0.0, -1.0]), 1.0 / 30.0)

    np.testing.assert_allclose(tracker.frame(), held, atol=1e-12)


def test_locked_roll_limits_commanded_wrist_speed() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    axis = np.array([0.0, 0.0, -1.0])
    tracker = LockedWristRoll(max_rate_rad_s=float(np.deg2rad(200.0)))
    tracker.update(axis, np.array([1.0, 0.0, 0.0]), None)
    before = tracker.angle_rad
    dt = 0.02
    jump = np.deg2rad(80.0)
    tracker.update(axis, np.array([np.cos(jump), np.sin(jump), 0.0]), dt)

    assert abs(tracker.angle_rad - before) <= np.deg2rad(200.0) * dt + 1e-9


def test_locked_roll_deadband_rejects_landmark_tremor() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    axis = np.array([0.0, 0.0, -1.0])
    tracker = LockedWristRoll()
    tracker.update(axis, np.array([1.0, 0.0, 0.0]), None)
    still = tracker.angle_rad
    tremor = np.deg2rad(0.6)
    tracker.update(axis, np.array([np.cos(tremor), np.sin(tremor), 0.0]), 1.0 / 30.0)

    assert abs(tracker.angle_rad - still) < 1e-12


def test_locked_roll_reseeds_after_release_so_relocking_never_snaps() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    axis = np.array([0.0, 0.0, -1.0])
    tracker = LockedWristRoll()
    tracker.update(axis, np.array([1.0, 0.0, 0.0]), None)
    tracker.release()
    rolled = np.deg2rad(70.0)
    across = np.array([np.cos(rolled), np.sin(rolled), 0.0])
    tracker.update(axis, across, 1.0 / 30.0)

    # Re-locking snaps straight onto the live palm span instead of ramping to it.
    assert jaw_alignment(tracker.frame(), across) > 1.0 - 1e-9


def test_retarget_locked_roll_is_stable_against_palm_span_sign_flips() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    calibration = FrankaTeleopCalibration()
    tracker = LockedWristRoll()
    hand = measured_hand()
    first = retarget_franka(
        hand, measured_body(), locked_roll_control([0.05, 0.0, 0.0]), "right", calibration,
        roll_tracker=tracker, dt=1.0 / 30.0,
    )
    flipped = None
    for _ in range(10):
        flipped = retarget_franka(
            hand, measured_body(), locked_roll_control([-0.05, 0.0, 0.0]), "right", calibration,
            roll_tracker=tracker, dt=1.0 / 30.0,
        )

    assert first is not None and flipped is not None
    np.testing.assert_allclose(
        _matrix_from_quat_wxyz(flipped.rotation_wxyz),
        _matrix_from_quat_wxyz(first.rotation_wxyz),
        atol=1e-6,
    )


def test_unlocking_releases_the_locked_roll_basis() -> None:
    from unisis.teleop.retarget.franka import LockedWristRoll

    calibration = FrankaTeleopCalibration()
    tracker = LockedWristRoll()
    retarget_franka(
        measured_hand(), measured_body(), locked_roll_control([0.05, 0.0, 0.0]), "right", calibration,
        roll_tracker=tracker, dt=1.0 / 30.0,
    )
    unlocked_control = dict(locked_roll_control([0.05, 0.0, 0.0]))
    unlocked_control["orientation_locked"] = False
    retarget_franka(
        measured_hand(), measured_body(), unlocked_control, "right", calibration,
        roll_tracker=tracker, dt=1.0 / 30.0,
    )

    assert tracker._axis is None


def test_palm_mode_works_without_body_shoulders() -> None:
    hand = measured_hand()
    # Absolute-ish camera palm (not mid-relative zeros).
    hand = hand + np.array([0.05, 0.02, 0.55])
    target = retarget_franka(hand, {}, {"tracking_mode": "palm", "reach_scale": 1.0, "vertical_offset_m": 0.0}, "right", FrankaTeleopCalibration())
    pose = RelativeFrankaPose(world_anchor=np.array([0.0, 0.0, 0.40]), absolute=False)

    first = pose.update(target)
    moved = hand.copy()
    moved[:, 2] -= 0.10
    second_raw = retarget_franka(moved, {}, {"tracking_mode": "palm", "reach_scale": 1.0, "vertical_offset_m": 0.0}, "right", FrankaTeleopCalibration())
    second = pose.update(second_raw)

    assert target is not None and first is not None and second is not None
    assert second.position[0] > first.position[0]
