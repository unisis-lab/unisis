from __future__ import annotations

import numpy as np

from unisis.utils.franka_grasp_primitive import (
    GraspPhase,
    GraspPrimitive,
    GraspableObject,
    HoldingReleaseGate,
    PinchTrigger,
    pinch_ratio,
    select_nearest_graspable,
)
from unisis.utils.franka_bbox_grasp import BBoxGraspPlan


def hand(pinch_ratio: float, *, index_bent: bool = True) -> np.ndarray:
    points = np.zeros((21, 3), dtype=float)
    points[5] = [0.05, 0.0, 0.0]
    points[17] = [-0.05, 0.0, 0.0]
    points[4] = [0.0, 0.0, 0.0]
    points[8] = [pinch_ratio * 0.10, 0.0, 0.0]
    if index_bent:
        points[6] = [0.05, 0.04, 0.0]
        points[7] = [0.03, 0.02, 0.0]
    else:
        points[6] = points[5] + 0.45 * (points[8] - points[5])
        points[7] = points[5] + 0.75 * (points[8] - points[5])
    return points


def prime_open(trigger: PinchTrigger) -> None:
    for _ in range(trigger.required_open_frames):
        assert not trigger.update(hand(trigger.open_ratio + 0.30))


def test_pinch_emits_once_after_stable_closed_frames_and_rearms_after_opening() -> None:
    trigger = PinchTrigger(required_frames=3, close_ratio=0.42, open_ratio=0.62, required_open_frames=1)
    prime_open(trigger)

    assert not trigger.update(hand(0.30))
    assert not trigger.update(hand(0.30))
    assert trigger.update(hand(0.30))
    assert not trigger.update(hand(0.30))
    assert not trigger.update(hand(0.80))
    assert not trigger.update(hand(0.30))
    assert not trigger.update(hand(0.30))
    assert trigger.update(hand(0.30))


def test_pinch_ratio_is_metric_invariant_after_normalizing_by_palm_width() -> None:
    assert np.isclose(pinch_ratio(hand(0.37)), 0.37)


def test_default_trigger_requires_four_clear_pinch_frames_without_retriggering() -> None:
    trigger = PinchTrigger()
    prime_open(trigger)

    assert not trigger.update(hand(0.58))
    assert not trigger.update(hand(0.58))
    assert not trigger.update(hand(0.58))
    assert trigger.update(hand(0.58))
    assert not trigger.update(hand(0.52))


def test_bent_but_not_closed_index_at_recorded_false_positive_ratio_does_not_trigger() -> None:
    trigger = PinchTrigger()

    for _ in range(12):
        assert not trigger.update(hand(0.715))


def test_straight_resting_index_cannot_trigger_grasp_even_when_tip_distance_is_small() -> None:
    trigger = PinchTrigger()
    prime_open(trigger)

    for _ in range(12):
        assert not trigger.update(hand(0.45, index_bent=False))


def test_pinch_trigger_emits_one_open_event_after_a_latched_pinch_opens() -> None:
    trigger = PinchTrigger(required_frames=1, close_ratio=0.80, open_ratio=1.00, required_open_frames=2)
    prime_open(trigger)

    assert trigger.update(hand(0.40))
    assert not trigger.consume_open_event()
    assert not trigger.update(hand(1.20))
    assert not trigger.consume_open_event()
    assert not trigger.update(hand(1.20))
    assert trigger.consume_open_event()
    assert not trigger.consume_open_event()


def test_single_noisy_open_frame_does_not_release_a_latched_grasp() -> None:
    trigger = PinchTrigger(required_frames=1, close_ratio=0.75, open_ratio=1.20, required_open_frames=4)
    prime_open(trigger)
    assert trigger.update(hand(0.40))

    assert not trigger.update(hand(1.30))
    assert not trigger.consume_open_event()


def test_default_trigger_never_fires_when_stream_starts_with_a_closed_looking_hand() -> None:
    trigger = PinchTrigger()

    for _ in range(30):
        assert not trigger.update(hand(0.23))
    assert not trigger.update(hand(0.90))
    assert not trigger.consume_open_event()


def test_holding_release_gate_cannot_release_until_closed_hand_is_reconfirmed() -> None:
    gate = HoldingReleaseGate(
        required_closed_frames=3,
        required_open_frames=6,
        close_ratio=0.75,
        open_ratio=1.35,
    )

    # These are the exact kind of post-planner spikes observed in the live log.
    for ratio in (2.99, 1.10, 1.60, 1.90, 2.10, 1.50, 1.80):
        assert not gate.update(hand(ratio))
    assert not gate.armed

    for _ in range(3):
        assert not gate.update(hand(0.40))
    assert gate.armed

    for _ in range(5):
        assert not gate.update(hand(1.60))
    assert gate.update(hand(1.60))


def test_holding_release_gate_resets_open_evidence_when_user_keeps_pinching() -> None:
    gate = HoldingReleaseGate(required_closed_frames=2, required_open_frames=4)
    assert not gate.update(hand(0.40))
    assert not gate.update(hand(0.40))
    assert gate.armed
    assert not gate.update(hand(1.60))
    assert not gate.update(hand(1.60))
    assert not gate.update(hand(0.45))
    assert not gate.update(hand(1.60))
    assert not gate.update(hand(1.60))
    assert not gate.update(hand(1.60))


def test_default_holding_gate_arms_on_recorded_live_pinched_ratios() -> None:
    gate = HoldingReleaseGate()

    for ratio in (0.77, 0.86, 0.82):
        assert not gate.update(hand(ratio))

    assert gate.armed


def test_nearest_graspable_filters_far_objects() -> None:
    objects = [
        GraspableObject("near", np.array([0.45, 0.02, 0.22])),
        GraspableObject("far", np.array([0.10, 0.50, 0.22])),
    ]

    selected = select_nearest_graspable(np.array([0.45, 0.0, 0.35]), objects, max_distance=0.20)

    assert selected is not None
    assert selected.identifier == "near"
    assert select_nearest_graspable(np.array([0.9, 0.0, 0.35]), objects, max_distance=0.10) is None


def test_nearest_graspable_rejects_closer_object_outside_franka_workspace() -> None:
    objects = [
        GraspableObject("unreachable", np.array([0.796, 0.074, 0.22])),
        GraspableObject("reachable", np.array([0.62, 0.12, 0.22])),
    ]

    selected = select_nearest_graspable(
        np.array([0.72, 0.05, 0.35]),
        objects,
        max_distance=0.45,
    )

    assert selected is not None
    assert selected.identifier == "reachable"


def test_nearest_graspable_rejects_object_in_unreachable_workspace_corner() -> None:
    objects = [
        GraspableObject("corner", np.array([0.695, 0.287, 0.197])),
        GraspableObject("robust", np.array([0.55, 0.04, 0.22])),
    ]

    selected = select_nearest_graspable(
        np.array([0.70, 0.28, 0.50]),
        objects,
        max_distance=float("inf"),
    )

    assert selected is not None
    assert selected.identifier == "robust"


def test_primitive_runs_approach_descend_close_lift_then_returns_manual_control() -> None:
    primitive = GraspPrimitive()
    primitive.start(GraspableObject("cube", np.array([0.45, 0.0, 0.22])))

    approach = primitive.command(now=0.0, tcp_position=np.array([0.45, 0.0, 0.40]))
    descend = primitive.command(now=0.1, tcp_position=approach.position)
    close = primitive.command(now=0.2, tcp_position=descend.position)
    lift = primitive.command(now=1.8, tcp_position=close.position)
    done = primitive.command(now=2.0, tcp_position=lift.position)

    assert approach.phase is GraspPhase.APPROACH and approach.gripper_width == 0.080
    assert descend.phase is GraspPhase.DESCEND and descend.position[2] < approach.position[2]
    assert close.phase is GraspPhase.CLOSE and close.gripper_width == 0.0
    assert lift.phase is GraspPhase.LIFT and lift.position[2] > close.position[2]
    assert done is None
    assert primitive.phase is GraspPhase.IDLE
    assert primitive.holding

    primitive.release()
    assert not primitive.holding


def test_primitive_converts_tcp_grasp_targets_to_genesis_link7_targets() -> None:
    primitive = GraspPrimitive(controlled_link_to_tcp_m=0.2104)
    object_position = np.array([0.55, 0.04, 0.22])
    primitive.start(GraspableObject("cube", object_position))

    approach = primitive.command(now=0.0, tcp_position=np.array([0.0, 0.0, 0.0]))
    assert approach is not None
    np.testing.assert_allclose(approach.position, [0.55, 0.04, 0.5704], atol=1e-6)

    descend = primitive.command(now=0.1, tcp_position=approach.position)
    assert descend is not None
    np.testing.assert_allclose(descend.position, [0.55, 0.04, 0.4454], atol=1e-6)


def test_primitive_executes_bbox_positions_orientation_and_object_width() -> None:
    rotation = np.array([0.0, 0.9238795, 0.3826834, 0.0])
    plan = BBoxGraspPlan(
        identifier="rotated-cube",
        approach_position=np.array([0.50, 0.10, 0.58]),
        grasp_position=np.array([0.50, 0.10, 0.46]),
        lift_position=np.array([0.50, 0.10, 0.68]),
        grasp_center_position=np.array([0.50, 0.10, 0.25]),
        rotation_wxyz=rotation,
        open_width=0.046,
    )
    primitive = GraspPrimitive()
    primitive.start_plan(plan)

    approach = primitive.command(now=0.0, tcp_position=np.zeros(3))
    descend = primitive.command(now=0.1, tcp_position=plan.approach_position)

    assert approach is not None and descend is not None
    np.testing.assert_allclose(approach.position, plan.approach_position)
    np.testing.assert_allclose(descend.position, plan.grasp_position)
    np.testing.assert_allclose(approach.rotation_wxyz, rotation)
    assert approach.gripper_width == plan.open_width


def test_holding_command_keeps_the_closed_gripper_at_the_completed_lift_pose() -> None:
    rotation = np.array([0.0, 1.0, 0.0, 0.0])
    plan = BBoxGraspPlan(
        identifier="cube",
        approach_position=np.array([0.50, 0.10, 0.58]),
        grasp_position=np.array([0.50, 0.10, 0.46]),
        lift_position=np.array([0.50, 0.10, 0.70]),
        grasp_center_position=np.array([0.50, 0.10, 0.25]),
        rotation_wxyz=rotation,
        open_width=0.053,
    )
    primitive = GraspPrimitive()
    primitive.start_plan(plan)
    primitive.command(0.0, plan.approach_position)
    primitive.command(0.1, plan.grasp_position)
    primitive.command(2.0, plan.grasp_position)
    assert primitive.command(2.1, plan.lift_position) is None

    hold = primitive.holding_command()

    assert hold is not None
    np.testing.assert_allclose(hold.position, plan.lift_position)
    np.testing.assert_allclose(hold.rotation_wxyz, rotation)
    assert hold.gripper_width == 0.0


def test_descend_does_not_close_while_tcp_is_laterally_off_the_cube() -> None:
    plan = BBoxGraspPlan(
        identifier="cube",
        approach_position=np.array([0.50, 0.10, 0.58]),
        grasp_position=np.array([0.50, 0.10, 0.46]),
        lift_position=np.array([0.50, 0.10, 0.70]),
        grasp_center_position=np.array([0.50, 0.10, 0.25]),
        rotation_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        open_width=0.053,
    )
    primitive = GraspPrimitive()
    primitive.start_plan(plan)
    primitive.command(0.0, plan.approach_position)

    still_descending = primitive.command(0.1, plan.grasp_position + np.array([0.020, 0.0, 0.0]))
    close = primitive.command(0.2, plan.grasp_position + np.array([0.005, 0.0, 0.005]))

    assert still_descending is not None and still_descending.phase is GraspPhase.DESCEND
    assert close is not None and close.phase is GraspPhase.CLOSE


def test_primitive_aborts_when_approach_target_cannot_be_reached() -> None:
    primitive = GraspPrimitive()
    primitive.start(GraspableObject("cube", np.array([0.45, 0.0, 0.22])))
    stationary_tcp = np.array([0.20, 0.0, 0.50])

    assert primitive.command(now=10.0, tcp_position=stationary_tcp) is not None
    assert primitive.command(now=13.1, tcp_position=stationary_tcp) is not None
    assert primitive.command(now=22.1, tcp_position=stationary_tcp) is None

    assert primitive.phase is GraspPhase.IDLE
    assert primitive.last_abort_reason == "approach_timeout"


def test_primitive_aborts_when_descend_target_cannot_be_reached() -> None:
    primitive = GraspPrimitive()
    object_position = np.array([0.45, 0.0, 0.22])
    primitive.start(GraspableObject("cube", object_position))

    approach_target = object_position + np.array([0.0, 0.0, primitive.approach_height])
    descend = primitive.command(now=20.0, tcp_position=approach_target)
    assert descend is not None and descend.phase is GraspPhase.DESCEND
    assert primitive.command(now=23.1, tcp_position=approach_target) is not None
    assert primitive.command(now=32.1, tcp_position=approach_target) is None

    assert primitive.phase is GraspPhase.IDLE
    assert primitive.last_abort_reason == "descend_timeout"
