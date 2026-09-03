from __future__ import annotations

import numpy as np
import trimesh

from unisis.synthesis.utils.engines.grasp.geometry import quat_to_rotmat_wxyz
from unisis.utils.franka_bbox_grasp import plan_bbox_grasp


def yaw_quaternion(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees) * 0.5
    return np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)])


def pitch_quaternion(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees) * 0.5
    return np.array([np.cos(angle), 0.0, np.sin(angle), 0.0])


def test_bbox_plan_keeps_top_down_approach_and_aligns_closing_axis_to_rotated_short_side() -> None:
    mesh = trimesh.creation.box(extents=[0.08, 0.03, 0.09])
    object_quat = yaw_quaternion(35.0)

    plan = plan_bbox_grasp(
        identifier="cube",
        mesh=mesh,
        object_position=np.array([0.50, 0.02, 0.22]),
        object_quaternion_wxyz=object_quat,
        current_link_quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        controlled_link_to_grasp_center_m=0.2104,
    )

    assert plan is not None
    rotation = quat_to_rotmat_wxyz(plan.rotation_wxyz)
    expected_short_axis = quat_to_rotmat_wxyz(object_quat) @ np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, -1.0], atol=1e-6)
    assert abs(float(np.dot(rotation[:, 1], expected_short_axis))) > 0.999
    assert plan.approach_position[2] > plan.grasp_position[2]
    assert plan.lift_position[2] > plan.grasp_position[2]
    assert 0.03 < plan.open_width <= 0.078
    assert plan.lift_position[2] - plan.grasp_position[2] >= 0.23
    np.testing.assert_allclose(plan.grasp_center_position[:2], [0.50, 0.02], atol=1e-6)


def test_bbox_plan_rejects_object_wider_than_franka_gripper() -> None:
    mesh = trimesh.creation.box(extents=[0.12, 0.10, 0.09])

    plan = plan_bbox_grasp(
        identifier="too-wide",
        mesh=mesh,
        object_position=np.array([0.50, 0.0, 0.22]),
        object_quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        current_link_quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        controlled_link_to_grasp_center_m=0.2104,
    )

    assert plan is None


def test_bbox_plan_converts_grasp_center_to_controlled_link_with_full_rotation() -> None:
    mesh = trimesh.creation.box(extents=[0.08, 0.03, 0.09])

    plan = plan_bbox_grasp(
        identifier="cube",
        mesh=mesh,
        object_position=np.array([0.50, 0.0, 0.22]),
        object_quaternion_wxyz=yaw_quaternion(70.0),
        current_link_quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        controlled_link_to_grasp_center_m=0.2104,
    )

    assert plan is not None
    rotation = quat_to_rotmat_wxyz(plan.rotation_wxyz)
    recovered_center = plan.grasp_position + rotation @ np.array([0.0, 0.0, 0.2104])
    np.testing.assert_allclose(recovered_center, plan.grasp_center_position, atol=1e-6)


def test_bbox_plan_accounts_for_link7_to_gripper_fixed_yaw_mount() -> None:
    mesh = trimesh.creation.box(extents=[0.08, 0.03, 0.09])
    object_quat = yaw_quaternion(35.0)
    link7_to_grasp = yaw_quaternion(-45.0)

    plan = plan_bbox_grasp(
        identifier="cube",
        mesh=mesh,
        object_position=np.array([0.50, 0.02, 0.22]),
        object_quaternion_wxyz=object_quat,
        current_link_quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        controlled_link_to_grasp_center_m=0.2104,
        controlled_link_to_grasp_rotation_wxyz=link7_to_grasp,
    )

    assert plan is not None
    physical_gripper_rotation = (
        quat_to_rotmat_wxyz(plan.rotation_wxyz)
        @ quat_to_rotmat_wxyz(link7_to_grasp)
    )
    expected_short_axis = quat_to_rotmat_wxyz(object_quat) @ np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(physical_gripper_rotation[:, 2], [0.0, 0.0, -1.0], atol=1e-6)
    assert abs(float(np.dot(physical_gripper_rotation[:, 1], expected_short_axis))) > 0.999


def test_bbox_plan_falls_back_to_a_horizontal_object_axis_when_block_is_tipped() -> None:
    mesh = trimesh.creation.box(extents=[0.045, 0.045, 0.09])

    plan = plan_bbox_grasp(
        identifier="tipped-cube",
        mesh=mesh,
        object_position=np.array([0.50, 0.02, 0.22]),
        object_quaternion_wxyz=pitch_quaternion(90.0),
        current_link_quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        controlled_link_to_grasp_center_m=0.2104,
    )

    assert plan is not None
    rotation = quat_to_rotmat_wxyz(plan.rotation_wxyz)
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, -1.0], atol=1e-6)
    assert abs(rotation[2, 1]) < 1e-6
