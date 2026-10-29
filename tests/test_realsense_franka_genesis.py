from __future__ import annotations

from pathlib import Path

import numpy as np

import examples.teleop.realsense.realsense_franka_genesis as franka_demo
from examples.teleop.realsense.realsense_franka_genesis import (
    DEFAULT_CONTROL_HAND,
    FR3_LINK7_TO_TOOL_QUAT_WXYZ,
    FRANKA_ARM_JOINTS,
    FRANKA_FINGER_JOINTS,
    GRASP_SELECTION_RADIUS_M,
    GRASP_TCP_QUAT_WXYZ,
    READY_ARM,
    apply_ready_pose,
    autonomous_target,
    can_start_grasp,
    controlled_link_target,
    execute_unisis_grasp_plan,
    franka_joint_indices,
    held_gripper_target,
    libero_table_object_configs,
    make_simulation,
    packet_to_target,
    post_grasp_tracking_state,
    reset_physics_scene,
    runtime_control_target,
    select_continuous_solution,
    split_control,
    tabletop_config,
)
from unisis.synthesis.utils.engines.grasp.geometry import quat_to_rotmat_wxyz
from unisis.teleop.retarget.franka import FrankaHandTarget, FrankaTeleopCalibration
from unisis.utils.franka_bbox_grasp import BBoxGraspPlan
from unisis.utils.franka_grasp_primitive import (
    GraspableObject,
    GraspPhase,
    GraspPrimitive,
    PrimitiveCommand,
)


def measured_packet(source: str = "realsense-depth") -> dict:
    points = np.zeros((21, 3), dtype=float)
    points[0] = [0.0, 0.0, 0.30]
    points[1:5] = [
        [-0.02, 0.01, 0.30],
        [-0.04, 0.03, 0.30],
        [-0.06, 0.05, 0.30],
        [-0.07, 0.07, 0.30],
    ]
    for mcp, pip, dip, tip, x in (
        (5, 6, 7, 8, 0.04),
        (9, 10, 11, 12, 0.0),
        (13, 14, 15, 16, -0.03),
        (17, 18, 19, 20, -0.06),
    ):
        points[mcp] = [x, 0.04, 0.30]
        points[pip] = [x, 0.075, 0.30]
        points[dip] = [x, 0.105, 0.30]
        points[tip] = [x, 0.130, 0.30]
    return {
        "source": source,
        "hands": {"left": points.tolist()},
        "body": {"11": [-0.18, 0.0, 0.30], "13": [-0.10, -0.10, 0.30]},
        "control": {"vertical_offset_m": 0.0},
    }


def test_demo_accepts_only_measured_depth_packets() -> None:
    assert packet_to_target(measured_packet(), "left") is not None
    assert packet_to_target(measured_packet("mediapipe-world"), "left") is None


def test_live_demo_is_strictly_configured_for_the_human_right_hand() -> None:
    assert DEFAULT_CONTROL_HAND == "right"


def test_control_split_routes_arm_and_symmetric_gripper_targets() -> None:
    arm, fingers = split_control(np.arange(9, dtype=float), list(range(9)))

    assert len(FRANKA_ARM_JOINTS) == 7
    assert len(FRANKA_FINGER_JOINTS) == 2
    assert arm == list(range(7))
    assert fingers == [7, 8]


def test_continuity_selector_uses_elbow_preference_without_direct_joint_command() -> (
    None
):
    current = np.array([0.0, -0.6, 0.0, -1.7, 0.0, 1.2, 0.5])
    near_preference = current.copy()
    near_preference[3] = -2.25
    far_preference = current.copy()
    far_preference[3] = -0.4

    selected = select_continuous_solution(
        [far_preference, near_preference], current, elbow_preference=-2.3
    )

    np.testing.assert_allclose(selected, near_preference)


def test_libero_table_objects_are_mjcf_bowl_and_basket() -> None:
    objects = libero_table_object_configs()
    files = " ".join(item["file"] for item in objects)
    names = {item["name"] for item in objects}

    assert all(item["type"] == "mjcf" for item in objects)
    assert {
        "basket",
        "white_bowl",
        "black_bowl",
        "microwave",
        "flat_stove",
        "moka_pot_1",
        "alphabet_soup",
    }.issubset(names)
    assert "wooden_shelf" not in names
    assert "moka_pot_2" not in names
    assert "microwave.xml" in files
    assert "flat_stove.xml" in files
    assert "wooden_two_layer_shelf.xml" not in files
    assert "moka_pot.xml" in files
    assert all(Path(item["file"]).is_file() for item in objects)
    assert (
        next(item for item in objects if item["name"] == "basket").get("fixed") is True
    )
    assert (
        next(item for item in objects if item["name"] == "microwave").get("fixed")
        is True
    )
    assert (
        next(item for item in objects if item["name"] == "microwave")["initial_joints"][
            "microjoint"
        ]
        < 0
    )


def test_libero_table_objects_do_not_share_xy() -> None:
    objects = libero_table_object_configs()
    same_layer = [
        (
            (a["position"][0] - b["position"][0]) ** 2
            + (a["position"][1] - b["position"][1]) ** 2
        )
        ** 0.5
        for i, a in enumerate(objects)
        for b in objects[i + 1 :]
        if abs(a["position"][2] - b["position"][2]) < 0.08
    ]
    assert same_layer
    assert min(same_layer) >= 0.099
    bowls = [
        item
        for item in objects
        if item["name"] in {"white_bowl", "black_bowl", "moka_pot_1"}
    ]
    bowl_dist = min(
        (
            (a["position"][0] - b["position"][0]) ** 2
            + (a["position"][1] - b["position"][1]) ** 2
        )
        ** 0.5
        for i, a in enumerate(bowls)
        for b in bowls[i + 1 :]
    )
    assert bowl_dist >= 0.24


def test_tabletop_is_fixed_and_libero_objects_spawn_above_its_surface() -> None:
    table = tabletop_config()
    objects = libero_table_object_configs()

    assert table["fixed"] is True
    table_top = table["position"][2] + table["size"][2] / 2
    assert all(item["position"][2] > table_top for item in objects)


def test_make_simulation_enables_unity_sync_by_default() -> None:
    received = {}

    def factory(**kwargs):
        received.update(kwargs)
        return object()

    make_simulation(factory)

    assert received["backend"] == "genesis"
    assert "service" not in received


def test_make_simulation_selects_backend() -> None:
    received = {}

    def factory(**kwargs):
        received.update(kwargs)
        return object()

    make_simulation(factory, backend="newton")

    assert received["backend"] == "newton"
    assert "service" not in received


def test_franka_control_uses_entity_local_genesis_dof_indices() -> None:
    class Joint:
        def __init__(self, local: int):
            self.dofs_idx_local = [local]

    class Backend:
        def get_joint(self, name: str):
            return Joint(
                {"fr3_joint1": 0, "fr3_joint7": 6, "fr3_finger_joint2": 8}[name]
            )

    class Entity:
        _backend_entity = Backend()

    assert franka_joint_indices(
        Entity(), ("fr3_joint1", "fr3_joint7", "fr3_finger_joint2")
    ) == [0, 6, 8]


def test_autonomous_grasp_command_overrides_manual_tcp_but_preserves_manual_elbow_preference() -> (
    None
):
    manual = FrankaHandTarget(
        np.array([0.50, 0.10, 0.40]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -2.1
    )
    command = PrimitiveCommand(
        GraspPhase.DESCEND, np.array([0.46, -0.03, 0.285]), 0.004
    )

    target = autonomous_target(manual, command)

    np.testing.assert_allclose(target.position, command.position)
    np.testing.assert_allclose(target.rotation_wxyz, GRASP_TCP_QUAT_WXYZ)
    assert target.gripper_width == 0.004
    assert target.elbow_preference == -2.1


def test_autonomous_grasp_uses_bbox_planned_orientation_when_present() -> None:
    manual = FrankaHandTarget(
        np.array([0.50, 0.10, 0.40]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -2.1
    )
    planned_rotation = np.array([0.0, 0.9238795, 0.3826834, 0.0])
    command = PrimitiveCommand(
        GraspPhase.APPROACH,
        np.array([0.46, -0.03, 0.50]),
        0.05,
        planned_rotation,
    )

    target = autonomous_target(manual, command)

    np.testing.assert_allclose(target.rotation_wxyz, planned_rotation)
    assert target.gripper_width == 0.05


def test_manual_tool_orientation_is_converted_through_link7_fixed_mount() -> None:
    desired_tool = FrankaHandTarget(
        np.array([0.50, 0.10, 0.40]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        0.08,
        -2.1,
    )

    controlled = controlled_link_target(desired_tool, "fr3_link7")

    mount_angle = np.deg2rad(-45.0)
    link7_to_tool = np.array(
        [
            [np.cos(mount_angle), -np.sin(mount_angle), 0.0],
            [np.sin(mount_angle), np.cos(mount_angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    recovered_tool_rotation = (
        quat_to_rotmat_wxyz(controlled.rotation_wxyz) @ link7_to_tool
    )
    np.testing.assert_allclose(
        recovered_tool_rotation,
        quat_to_rotmat_wxyz(desired_tool.rotation_wxyz),
        atol=1e-6,
    )


def test_link7_pose_is_converted_to_the_physical_tcp_used_for_object_selection() -> (
    None
):
    position, rotation = franka_demo.controlled_link_tcp_pose(
        np.array([0.40, -0.10, 0.30]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        "fr3_link7",
    )

    np.testing.assert_allclose(position, [0.40, -0.10, 0.5104], atol=1e-6)
    expected_rotation = quat_to_rotmat_wxyz(
        np.array([1.0, 0.0, 0.0, 0.0])
    ) @ quat_to_rotmat_wxyz(FR3_LINK7_TO_TOOL_QUAT_WXYZ)
    np.testing.assert_allclose(
        quat_to_rotmat_wxyz(rotation), expected_rotation, atol=1e-6
    )


def test_successful_grasp_keeps_gripper_closed_while_manual_arm_control_resumes() -> (
    None
):
    manual = FrankaHandTarget(
        np.array([0.50, 0.10, 0.40]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -2.1
    )

    target = held_gripper_target(manual)

    np.testing.assert_allclose(target.position, manual.position)
    np.testing.assert_allclose(target.rotation_wxyz, manual.rotation_wxyz)
    assert target.gripper_width == 0.0
    assert target.elbow_preference == manual.elbow_preference


def test_gesture_grasp_selection_radius_supports_coarse_human_positioning() -> None:
    assert GRASP_SELECTION_RADIUS_M >= 0.42


def test_ready_pose_enters_position_control_immediately_instead_of_falling_under_gravity() -> (
    None
):
    class Entity:
        def __init__(self):
            self.position = None
            self.control = None
            self.gains = None

        def set_dofs_position(self, values, indices):
            self.position = (values, indices)

        def set_joint_gains(self, kp, kd, indices):
            self.gains = (kp, kd, indices)

        def control_joint_positions(self, values, joint_indices):
            self.control = (values, joint_indices)

    entity = Entity()
    indices = list(range(9))

    apply_ready_pose(entity, indices)

    expected = READY_ARM.tolist() + [0.04, 0.04]
    assert entity.position == (expected, indices)
    assert entity.control == (expected, indices)
    assert entity.gains is not None


def test_scene_reset_restores_physics_then_reapplies_franka_position_hold() -> None:
    class Sim:
        reset_count = 0

        def reset_scene(self):
            self.reset_count += 1

    class Entity:
        def set_dofs_position(self, values, indices):
            self.position = (values, indices)

        def set_joint_gains(self, kp, kd, indices):
            pass

        def control_joint_positions(self, values, joint_indices):
            self.control = (values, joint_indices)

    sim, entity = Sim(), Entity()
    reset_physics_scene(sim, entity, list(range(9)))

    assert sim.reset_count == 1
    assert entity.control[0] == READY_ARM.tolist() + [0.04, 0.04]


def test_autonomous_descend_and_gripper_close_are_rate_limited() -> None:
    manual = FrankaHandTarget(
        np.array([0.50, 0.10, 0.40]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -2.1
    )
    command = PrimitiveCommand(
        GraspPhase.DESCEND,
        np.array([0.50, 0.10, 0.20]),
        0.0,
        np.array([0.0, 1.0, 0.0, 0.0]),
    )
    current_position = np.array([0.50, 0.10, 0.40])

    target = autonomous_target(
        manual,
        command,
        current_position=current_position,
        current_gripper_width=0.050,
    )

    assert np.isclose(
        np.linalg.norm(target.position - current_position), 0.010, atol=1e-6
    )
    assert target.gripper_width == 0.047


def test_autonomous_approach_sends_the_complete_bbox_target_to_ik() -> None:
    manual = FrankaHandTarget(
        np.array([0.50, 0.10, 0.40]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -2.1
    )
    command = PrimitiveCommand(
        GraspPhase.APPROACH,
        np.array([0.38, 0.12, 0.575]),
        0.053,
        np.array([0.0, 0.9238795, 0.3826834, 0.0]),
    )

    target = autonomous_target(
        manual,
        command,
        current_position=np.array([0.62, -0.25, 0.32]),
        current_gripper_width=0.080,
    )

    # Incrementing position while jumping directly to the final orientation
    # sends redundant FR3 IK into a wrong branch.  The approach phase must ask
    # IK for the coherent full 6-D bbox pose in one solve.
    np.testing.assert_allclose(target.position, command.position)


def test_active_or_holding_primitive_rejects_new_gesture_and_keyboard_requests() -> (
    None
):
    primitive = GraspPrimitive()
    assert can_start_grasp(primitive)
    primitive.start(GraspableObject("cube", np.array([0.45, 0.0, 0.22])))
    assert not can_start_grasp(primitive)


def test_keyboard_controls_avoid_genesis_recording_key_and_use_letter_open_key() -> (
    None
):
    assert franka_demo.RESET_KEY_NAME == "Z"
    assert franka_demo.RELEASE_KEY_NAME == "U"
    assert franka_demo.RESET_KEY_NAME != "R"


def test_manual_release_cancels_active_grasp_and_opens_gripper_immediately() -> None:
    calls = []

    class Env:
        sustain_grasp_force = True

    class Adapter:
        def open_gripper(self):
            calls.append("open")

    primitive = GraspPrimitive()
    primitive.start(GraspableObject("cube", np.array([0.45, 0.0, 0.22])))
    env = Env()

    franka_demo.cancel_grasp_control(primitive, env, Adapter())

    assert not primitive.active
    assert not primitive.holding
    assert env.sustain_grasp_force is False
    assert calls == ["open"]
    primitive.phase = GraspPhase.IDLE
    primitive.holding = True
    assert not can_start_grasp(primitive)


def test_autonomous_grasp_uses_unisis_planner_cartesian_descent_force_close_and_lift(
    monkeypatch,
) -> None:
    calls = []

    class Adapter:
        def open_gripper(self, width):
            calls.append(("open", width))

        def plan_to_pose(self, **kwargs):
            calls.append(("plan", kwargs["target_pos"].copy()))
            return [np.arange(9, dtype=float)]

        def cartesian_push_to_pose(self, **kwargs):
            calls.append(("cartesian", kwargs["target_pos"].copy()))
            return [np.arange(9, dtype=float)]

    class Env:
        robot_adapter = Adapter()
        sustain_grasp_force = False
        config_path_num_waypoints = 70
        config_joint_path_final_hold_ms = 50.0

        def require_robot_adapter(self):
            return self.robot_adapter

        def step(self, _duration=None):
            calls.append(("settle", _duration))

    monkeypatch.setattr(
        franka_demo,
        "execute_joint_path",
        lambda _env, path, **kwargs: calls.append(
            ("execute", kwargs.get("control_mode", "position"), len(path))
        ),
    )
    monkeypatch.setattr(
        franka_demo,
        "close_gripper",
        lambda _env, **kwargs: calls.append(
            ("force_close", kwargs.get("bound_object"))
        ),
    )
    plan = BBoxGraspPlan(
        identifier="arbitrary-object",
        approach_position=np.array([0.45, 0.02, 0.55]),
        grasp_position=np.array([0.45, 0.02, 0.43]),
        lift_position=np.array([0.45, 0.02, 0.67]),
        grasp_center_position=np.array([0.45, 0.02, 0.22]),
        rotation_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        open_width=0.052,
    )
    env = Env()

    execute_unisis_grasp_plan(env, plan)

    assert [
        call[0] for call in calls if call[0] in {"plan", "cartesian", "force_close"}
    ] == ["plan", "cartesian", "force_close", "cartesian"]
    assert env.sustain_grasp_force is True
    assert all(call != ("force_close", "arbitrary-object") for call in calls)


def test_holding_object_follows_live_right_hand_position_while_gripper_stays_closed() -> (
    None
):
    manual = FrankaHandTarget(
        np.array([0.57, -0.08, 0.61]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        0.08,
        -1.8,
    )
    primitive = GraspPrimitive()
    primitive.holding = True

    target = runtime_control_target(
        manual,
        primitive=primitive,
        primitive_command=None,
        current_position=np.array([0.45, 0.02, 0.64]),
        current_gripper_width=0.0,
        force_open=False,
    )

    np.testing.assert_allclose(target.position, manual.position)
    np.testing.assert_allclose(target.rotation_wxyz, manual.rotation_wxyz)
    assert target.gripper_width == 0.0


def test_completed_gesture_grasp_preserves_pinch_latch_and_rebases_motion_at_lift_pose() -> (
    None
):
    trigger = franka_demo.PinchTrigger(
        required_frames=2,
        close_ratio=0.75,
        open_ratio=1.20,
        required_open_frames=4,
    )
    closed_hand = np.zeros((21, 3), dtype=float)
    closed_hand[5] = [0.05, 0.0, 0.0]
    closed_hand[17] = [-0.05, 0.0, 0.0]
    closed_hand[8] = [0.04, 0.0, 0.0]
    open_hand = closed_hand.copy()
    open_hand[8] = [0.15, 0.0, 0.0]
    for _ in range(4):
        assert not trigger.update(open_hand)
    assert not trigger.update(closed_hand)
    assert trigger.update(closed_hand)

    plan = BBoxGraspPlan(
        identifier="cube",
        approach_position=np.array([0.45, 0.02, 0.55]),
        grasp_position=np.array([0.45, 0.02, 0.43]),
        lift_position=np.array([0.45, 0.02, 0.67]),
        grasp_center_position=np.array([0.45, 0.02, 0.22]),
        rotation_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        open_width=0.052,
    )
    previous = FrankaHandTarget(
        np.array([0.4, 0.0, 0.4]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        0.0,
        -1.8,
    )

    pose, stabilizer, seeded_target, preserved_trigger = post_grasp_tracking_state(
        plan,
        previous,
        FrankaTeleopCalibration(),
        trigger,
    )

    assert preserved_trigger is trigger
    np.testing.assert_allclose(seeded_target.position, plan.lift_position)
    raw_reference = FrankaHandTarget(
        np.array([0.0, 0.0, 0.0]), previous.rotation_wxyz, 0.08, -1.8
    )
    raw_moved = FrankaHandTarget(
        np.array([0.06, 0.0, 0.0]), previous.rotation_wxyz, 0.08, -1.8
    )
    first = stabilizer.update(pose.update(raw_reference))
    moved = stabilizer.update(pose.update(raw_moved))
    assert moved.position[0] > first.position[0]

    for _ in range(4):
        assert not preserved_trigger.update(open_hand)
    assert preserved_trigger.consume_open_event()
