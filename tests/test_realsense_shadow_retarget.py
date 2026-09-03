from __future__ import annotations

import numpy as np

from unisis.utils.realsense_shadow_retarget import RelativeShadowPose, ShadowHandCalibration, StableShadowPose, _matrix_from_quat_wxyz, apply_shadow_vertical_offset, retarget_shadow_hand


def measured_hand() -> np.ndarray:
    points = np.zeros((21, 3), dtype=float)
    points[0] = [0.00, 0.00, 0.00]
    points[1:5] = [[-0.03, 0.01, 0.0], [-0.05, 0.03, 0.0], [-0.06, 0.05, 0.0], [-0.07, 0.07, 0.0]]
    for mcp, pip, dip, tip, x in ((5, 6, 7, 8, 0.035), (9, 10, 11, 12, 0.0), (13, 14, 15, 16, -0.03), (17, 18, 19, 20, -0.055)):
        points[mcp] = [x, 0.04, 0.0]
        points[pip] = [x, 0.075, 0.0]
        points[dip] = [x, 0.105, 0.0]
        points[tip] = [x, 0.130, 0.0]
    return points


def test_retarget_preserves_metric_wrist_translation_and_returns_all_shadow_joints() -> None:
    points = measured_hand()
    points[0] = [0.10, -0.05, 0.20]
    calibration = ShadowHandCalibration(world_anchor=np.array([0.4, 0.1, 0.6]), position_scale=2.0)

    target = retarget_shadow_hand(points, calibration)

    assert target is not None
    np.testing.assert_allclose(target.position, [0.6, -0.3, 0.5])
    assert len(target.joints) == 24
    assert {"FFJ1", "MFJ4", "LFJ5", "THJ1"} <= set(target.joints)


def test_retarget_palm_rotation_is_a_unit_quaternion() -> None:
    target = retarget_shadow_hand(measured_hand(), ShadowHandCalibration())

    assert target is not None
    assert np.isclose(np.linalg.norm(target.rotation_wxyz), 1.0)


def test_neutral_camera_hand_compensates_shadow_urdf_quarter_turn() -> None:
    target = retarget_shadow_hand(measured_hand(), ShadowHandCalibration())

    assert target is not None
    expected = [np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)]
    np.testing.assert_allclose(target.rotation_wxyz, expected, atol=1e-6)


def test_hand_toward_camera_moves_forward_in_genesis() -> None:
    neutral = measured_hand()
    forward = measured_hand()
    forward[:, 2] -= 0.12

    neutral_target = retarget_shadow_hand(neutral, ShadowHandCalibration())
    forward_target = retarget_shadow_hand(forward, ShadowHandCalibration())

    assert neutral_target is not None and forward_target is not None
    assert forward_target.position[1] > neutral_target.position[1]


def test_bending_index_finger_increases_its_pip_target() -> None:
    straight = measured_hand()
    bent = measured_hand()
    bent[7] = bent[6] + np.array([0.03, 0.0, 0.0])
    bent[8] = bent[7] + np.array([0.02, -0.02, 0.0])

    straight_target = retarget_shadow_hand(straight, ShadowHandCalibration())
    bent_target = retarget_shadow_hand(bent, ShadowHandCalibration())

    assert straight_target is not None and bent_target is not None
    assert bent_target.joints["FFJ2"] > straight_target.joints["FFJ2"]


def test_retarget_rejects_invalid_or_nonmetric_hand_frame() -> None:
    assert retarget_shadow_hand(np.zeros((20, 3)), ShadowHandCalibration()) is None
    invalid = measured_hand()
    invalid[9] = np.nan
    assert retarget_shadow_hand(invalid, ShadowHandCalibration()) is None


def test_relative_pose_starts_at_floating_neutral_anchor() -> None:
    raw = retarget_shadow_hand(measured_hand(), ShadowHandCalibration())
    calibrator = RelativeShadowPose(world_anchor=np.array([0.42, 0.0, 0.55]))

    target = calibrator.update(raw)

    assert target is not None
    np.testing.assert_allclose(target.position, [0.42, 0.0, 0.55])
    np.testing.assert_allclose(target.rotation_wxyz, raw.rotation_wxyz, atol=1e-7)


def test_relative_pose_amplifies_large_hand_translation_per_axis() -> None:
    base = retarget_shadow_hand(measured_hand(), ShadowHandCalibration())
    moved_points = measured_hand()
    moved_points[:, 0] += 0.10
    moved_points[:, 1] += 0.10
    moved = retarget_shadow_hand(moved_points, ShadowHandCalibration())
    calibrator = RelativeShadowPose(world_anchor=np.array([0.42, 0.0, 0.55]))

    first = calibrator.update(base)
    result = calibrator.update(moved)

    assert first is not None and result is not None
    assert result.position[0] - first.position[0] >= 0.28
    assert result.position[2] - first.position[2] >= 0.28


def test_shadow_vertical_slider_is_applied_after_relative_hand_anchoring() -> None:
    raw = retarget_shadow_hand(measured_hand(), ShadowHandCalibration())
    anchored = RelativeShadowPose().update(raw)

    adjusted = apply_shadow_vertical_offset(anchored, -0.35)

    assert anchored is not None and adjusted is not None
    assert np.isclose(adjusted.position[2] - anchored.position[2], -0.35)


def test_position_calibration_never_erases_absolute_hand_orientation() -> None:
    angle = np.deg2rad(37.0)
    camera_roll = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    rotated = measured_hand() @ camera_roll.T
    raw = retarget_shadow_hand(rotated, ShadowHandCalibration())
    calibrator = RelativeShadowPose()

    calibrated = calibrator.update(raw)

    assert raw is not None and calibrated is not None
    np.testing.assert_allclose(calibrated.rotation_wxyz, raw.rotation_wxyz, atol=1e-7)


def test_screen_plane_left_right_sway_rotates_about_genesis_view_axis() -> None:
    neutral_points = measured_hand()
    angle = np.deg2rad(30.0)
    camera_roll = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    swayed_points = neutral_points @ camera_roll.T
    calibrator = RelativeShadowPose()
    calibrator.update(retarget_shadow_hand(neutral_points, ShadowHandCalibration()))

    neutral = calibrator.update(retarget_shadow_hand(neutral_points, ShadowHandCalibration()))
    target = calibrator.update(retarget_shadow_hand(swayed_points, ShadowHandCalibration()))

    assert neutral is not None and target is not None
    relative = _matrix_from_quat_wxyz(target.rotation_wxyz) @ _matrix_from_quat_wxyz(neutral.rotation_wxyz).T
    relative_quaternion = np.array([
        np.sqrt(max(0.0, 1.0 + np.trace(relative))) / 2.0,
        (relative[2, 1] - relative[1, 2]) / (4.0 * np.sqrt(max(1e-12, 1.0 + np.trace(relative))) / 2.0),
        (relative[0, 2] - relative[2, 0]) / (4.0 * np.sqrt(max(1e-12, 1.0 + np.trace(relative))) / 2.0),
        (relative[1, 0] - relative[0, 1]) / (4.0 * np.sqrt(max(1e-12, 1.0 + np.trace(relative))) / 2.0),
    ])
    # wxyz: camera-depth rotation maps to Genesis -Y, not X (front/back flap).
    assert abs(relative_quaternion[2]) > 0.20
    assert abs(relative_quaternion[1]) < 1e-7
    assert abs(relative_quaternion[3]) < 1e-7


def test_thumb_sweep_and_thumb_curl_drive_distinct_shadow_joints() -> None:
    neutral = measured_hand()
    swept = measured_hand()
    swept[2:5, 1] += 0.035
    curled = measured_hand()
    curled[3] = curled[2] + np.array([0.025, 0.0, 0.0])
    curled[4] = curled[3] + np.array([0.0, -0.025, 0.0])

    neutral_target = retarget_shadow_hand(neutral, ShadowHandCalibration())
    swept_target = retarget_shadow_hand(swept, ShadowHandCalibration())
    curled_target = retarget_shadow_hand(curled, ShadowHandCalibration())

    assert neutral_target is not None and swept_target is not None and curled_target is not None
    assert abs(swept_target.joints["THJ5"] - neutral_target.joints["THJ5"]) > 0.1
    assert curled_target.joints["THJ2"] > neutral_target.joints["THJ2"]
    assert curled_target.joints["THJ1"] > neutral_target.joints["THJ1"]


def test_stable_pose_rejects_single_frame_position_and_rotation_spikes() -> None:
    base = retarget_shadow_hand(measured_hand(), ShadowHandCalibration())
    assert base is not None
    stable = StableShadowPose()
    first = stable.update(base)
    spike = type(base)(
        position=base.position + np.array([0.8, 0.0, 0.0]),
        rotation_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        joints={name: value + 1.5 for name, value in base.joints.items()},
    )

    filtered = stable.update(spike)

    assert first is not None and filtered is not None
    assert np.linalg.norm(filtered.position - first.position) <= 0.051
    assert abs(float(np.dot(filtered.rotation_wxyz, first.rotation_wxyz))) > np.cos(np.deg2rad(7.0))
    assert max(abs(filtered.joints[name] - first.joints[name]) for name in first.joints) <= 0.20


def test_stable_pose_rejects_static_translation_noise_but_keeps_large_motion_responsive() -> None:
    base = retarget_shadow_hand(measured_hand(), ShadowHandCalibration())
    assert base is not None
    stable = StableShadowPose()
    first = stable.update(base)
    tiny = type(base)(base.position + np.array([0.003, 0.0, 0.0]), base.rotation_wxyz, dict(base.joints))
    tiny_filtered = stable.update(tiny)
    motion = type(base)(base.position + np.array([0.050, 0.0, 0.0]), base.rotation_wxyz, dict(base.joints))
    motion_filtered = stable.update(motion)

    assert first is not None and tiny_filtered is not None and motion_filtered is not None
    np.testing.assert_allclose(tiny_filtered.position, first.position, atol=1e-12)
    assert motion_filtered.position[0] - tiny_filtered.position[0] > 0.025
