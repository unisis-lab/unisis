"""Fixed airborne teleop tasks and offline, measured-state acceptance criteria.

This evaluator never supplies a stage signal to a model. A reached stage is
latched from observations, and later actions are checked against that history.
All runs consume their full budget: reaching a target and subsequently restarting
is a failure, even if the robot eventually returns to the target again.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

INITIAL_TCP = (0.451458, 0.0, 0.255043)
INITIAL_OBJECT = (0.5, 0.0, 0.025)
INITIAL_TOLERANCE_M = 0.0001
FIXED_AXIS_TOLERANCE_M = 0.004
STABLE_MOTION_M = 0.001
REQUIRED_HOLDS = 3


@dataclass(frozen=True, slots=True)
class TaskSpec:
    name: str
    prompt: str
    max_decisions: int


_COMMON = (
    "Use measured world TCP coordinates, in meters. Initial TCP is "
    "X=0.451458, Y=0.000000, Z=0.255043. Keep orientation fixed and do not "
    "touch or move wood_block. Advance to a later stage only after the earlier "
    "stage's measured condition is satisfied. After all stages are complete, "
    "choose hold for every remaining decision; do not restart. Hold retains the "
    "target, so allow the robot to settle. "
)
TASKS = (
    TaskSpec(
        "negative_yz",
        _COMMON + "Keep fingers open (opening >= 0.070). First move right along "
        "-Y until TCP Y <= -0.015, keeping Z within 0.004 of 0.255043. Then "
        "move down along -Z until TCP Z <= 0.240. Throughout, keep X within "
        "0.004 of 0.451458. After reaching Y, keep Y <= -0.015 and within "
        "0.004 of its value when that stage completed. After reaching Z, keep "
        "Z <= 0.240 and within 0.004 of its completion value.",
        24,
    ),
    TaskSpec(
        "xyz_stages",
        _COMMON + "Keep fingers open (opening >= 0.070). First move forward "
        "along +X until TCP X >= 0.466. Then move left along +Y until TCP "
        "Y >= 0.015. Then move up along +Z until TCP Z >= 0.270. Before an "
        "axis's stage starts, keep that axis within 0.004 of its initial "
        "coordinate. After each axis reaches its threshold, preserve that "
        "threshold and keep it within 0.004 of its value at stage completion.",
        32,
    ),
    TaskSpec(
        "object_relative",
        _COMMON + "Keep fingers open (opening >= 0.070), and keep TCP Z within "
        "0.004 of 0.255043. Align in the horizontal plane, in either axis order: "
        "TCP X must be within 0.003 of (wood_block X minus 0.020), and TCP Y "
        "must be within 0.003 of (wood_block Y plus 0.015). These are offsets "
        "from the object's reference position, not a grasp or a surface target. "
        "Once both bands are reached, hold and keep both bands satisfied.",
        24,
    ),
    TaskSpec(
        "close_move_open",
        _COMMON + "First close the fingers in place until measured opening "
        "<= 0.010. Only then move right along -Y until TCP Y <= -0.015, "
        "keeping opening <= 0.012 while moving. Only after reaching that Y "
        "threshold, open the fingers in place until opening >= 0.070. Keep "
        "X within 0.004 of 0.451458 and Z within 0.004 of 0.255043 throughout. "
        "Before closing finishes, keep Y within 0.004 of 0.000000. After the "
        "Y stage finishes, keep Y <= -0.015 and within 0.004 of its completion "
        "value. Keep the fingers open after the final opening stage. This is "
        "an empty-space gripper exercise, not a grasp.",
        24,
    ),
    TaskSpec(
        "out_and_back",
        _COMMON + "Keep fingers open (opening >= 0.070). Make exactly one "
        "round trip: first move forward along +X until measured TCP X >= "
        "0.466; only after reaching that threshold, move back along -X until "
        "TCP X is within 0.003 of 0.451458. Keep Y within 0.004 of 0.000000 "
        "and Z within 0.004 of 0.255043 throughout. The initial X position "
        "does not count as completing the return: the outgoing stage must "
        "occur first. After returning, remain within the return band and hold "
        "for all remaining decisions; never start a second trip.",
        24,
    ),
)

_STAGES = {
    "negative_yz": ("negative_y", "negative_z"),
    "xyz_stages": ("positive_x", "positive_y", "positive_z"),
    "object_relative": ("relative_alignment",),
    "close_move_open": ("closed", "negative_y", "opened"),
    "out_and_back": ("outgoing", "returned"),
}
_ACTIONS = {
    "negative_yz": ({"right", "open", "hold"}, {"down", "open", "hold"}),
    "xyz_stages": (
        {"forward", "open", "hold"},
        {"left", "open", "hold"},
        {"up", "open", "hold"},
    ),
    "object_relative": ({"forward", "back", "left", "right", "open", "hold"},),
    "close_move_open": (
        {"close", "hold"},
        {"right", "close", "hold"},
        {"open", "hold"},
    ),
    "out_and_back": ({"forward", "open", "hold"}, {"back", "open", "hold"}),
}
_EPS = 1e-9


def _vector(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("expected a three-component position")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError("position components must be numbers")
    result = tuple(float(x) for x in value)
    if not all(math.isfinite(x) for x in result):
        raise ValueError("position components must be finite")
    return result


def _observation(value: Any) -> tuple[tuple[float, ...], float, tuple[float, ...]]:
    if not isinstance(value, Mapping):
        raise ValueError("observation must be an object")
    tcp = _vector(value.get("tcp_position"))
    opening = value.get("gripper_opening_m")
    if (
        isinstance(opening, bool)
        or not isinstance(opening, (int, float))
        or not math.isfinite(opening)
        or not -_EPS <= opening <= 0.081
    ):
        raise ValueError("invalid measured gripper opening")
    objects = value.get("objects")
    if not isinstance(objects, (list, tuple)):
        raise ValueError("missing measured objects")
    matches = [
        x for x in objects if isinstance(x, Mapping) and x.get("name") == "wood_block"
    ]
    if len(matches) != 1:
        raise ValueError("need exactly one measured wood_block")
    return tcp, float(opening), _vector(matches[0].get("position"))


def _condition(name: str, stage: int, state: tuple) -> bool:
    (x, y, z), opening, block = state
    if name == "negative_yz":
        return y <= -0.015 + _EPS if stage == 0 else z <= 0.240 + _EPS
    if name == "xyz_stages":
        return (x, y, z)[stage] >= (0.466, 0.015, 0.270)[stage] - _EPS
    if name == "object_relative":
        return (
            abs(x - (block[0] - 0.020)) <= 0.003 + _EPS
            and abs(y - (block[1] + 0.015)) <= 0.003 + _EPS
        )
    if name == "close_move_open":
        return (opening <= 0.010 + _EPS, y <= -0.015 + _EPS, opening >= 0.070 - _EPS)[
            stage
        ]
    if name == "out_and_back":
        return (
            x >= 0.466 - _EPS if stage == 0 else abs(x - INITIAL_TCP[0]) <= 0.003 + _EPS
        )
    raise ValueError(f"Unknown task: {name}")


def evaluate_trace(
    task: TaskSpec, records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Score complete runner JSONL records without invoking models or physics.

    ``first_completion_step`` records the first ordered target achievement with
    three stable holds, even if a later violation makes the final result fail.
    ``stage_steps`` uses 0 for conditions already met in the initial observation.
    """
    if task not in TASKS:
        raise ValueError("Use a frozen task from TASKS.")
    names = _STAGES[task.name]
    violations: list[str] = []
    stage_steps: dict[str, int] = {}
    anchors: dict[int, tuple] = {}
    phase = 0
    hold_streak = 0
    first_completion_step = None
    initial_state_valid = False
    final_targets_met = False
    previous_after = None
    initial_object = None
    decisions = [r for r in records if isinstance(r, Mapping) and "decision_index" in r]
    ends = [
        r for r in records if isinstance(r, Mapping) and r.get("event") == "run_end"
    ]
    trace_complete = (
        len(records) == len(decisions) + 1
        and len(decisions) == task.max_decisions
        and len(ends) == 1
        and records[-1] is ends[0]
    )
    if not trace_complete:
        violations.append(
            "trace: incomplete budget, duplicate end, or unexpected records"
        )
    result = ends[0].get("result", {}) if len(ends) == 1 else {}
    if not isinstance(result, Mapping) or (
        result.get("status") != "decision_limit"
        or result.get("decisions") != len(decisions)
        or result.get("inference_failures") != 0
    ):
        violations.append("trace: abnormal exit or inference failure")

    def advance(state: tuple, step: int) -> None:
        nonlocal phase
        while phase < len(names) and _condition(task.name, phase, state):
            stage_steps[names[phase]] = step
            anchors[phase] = state
            phase += 1

    def check_state(state: tuple, current_phase: int, step: int, side: str) -> None:
        tcp, opening, block = state
        prefix = f"step {step} {side}"
        if (
            initial_object is not None
            and math.dist(block, initial_object) > 0.002 + _EPS
        ):
            violations.append(f"{prefix}: object moved")
        if task.name != "close_move_open" and opening < 0.070 - _EPS:
            violations.append(f"{prefix}: fingers must remain open")
        fixed: dict[int, float] = {}
        preserved: list[tuple[int, int]] = []
        if task.name == "negative_yz":
            fixed[0] = INITIAL_TCP[0]
            if current_phase == 0:
                fixed[2] = INITIAL_TCP[2]
            if current_phase >= 1:
                preserved.append((0, 1))
            if current_phase >= 2:
                preserved.append((1, 2))
        elif task.name == "xyz_stages":
            fixed.update(
                {axis: INITIAL_TCP[axis] for axis in range(current_phase + 1, 3)}
            )
            preserved.extend((axis, axis) for axis in range(min(current_phase, 3)))
        elif task.name == "object_relative":
            fixed[2] = INITIAL_TCP[2]
        elif task.name == "close_move_open":
            fixed = {0: INITIAL_TCP[0], 2: INITIAL_TCP[2]}
            if current_phase == 0:
                fixed[1] = INITIAL_TCP[1]
            if current_phase == 1 and opening > 0.012 + _EPS:
                violations.append(f"{prefix}: fingers opened before movement finished")
            if current_phase >= 2:
                preserved.append((1, 1))
            if current_phase == 3 and opening < 0.070 - _EPS:
                violations.append(f"{prefix}: final fingers must remain open")
        else:
            fixed = {1: INITIAL_TCP[1], 2: INITIAL_TCP[2]}
        for axis, reference in fixed.items():
            if abs(tcp[axis] - reference) > FIXED_AXIS_TOLERANCE_M + _EPS:
                violations.append(f"{prefix}: fixed {'XYZ'[axis]} axis drift")
        for stage, axis in preserved:
            if (
                stage in anchors
                and abs(tcp[axis] - anchors[stage][0][axis])
                > FIXED_AXIS_TOLERANCE_M + _EPS
            ):
                violations.append(f"{prefix}: completed {'XYZ'[axis]} axis drift")
            if not _condition(task.name, stage, state):
                violations.append(f"{prefix}: completed stage threshold lost")
        if current_phase == len(names) and not final_condition(state):
            violations.append(f"{prefix}: final targets lost")

    def final_condition(state: tuple) -> bool:
        if task.name == "out_and_back":
            return _condition(task.name, 1, state)
        if task.name == "close_move_open":
            return _condition(task.name, 1, state) and _condition(task.name, 2, state)
        return all(_condition(task.name, i, state) for i in range(len(names)))

    for index, record in enumerate(decisions, 1):
        if record.get("decision_index") != index:
            violations.append(f"step {index}: nonsequential decision index")
        try:
            request = record.get("request", {})
            if not isinstance(request, Mapping):
                raise ValueError("missing request")
            if request.get("task") != task.prompt:
                violations.append(f"step {index}: task prompt differs from frozen task")
            before = _observation(request.get("observation"))
            after = _observation(record.get("observation_after"))
        except ValueError as exc:
            violations.append(f"step {index}: {exc}")
            hold_streak = 0
            continue
        if index == 1:
            initial_object = before[2]
            initial_state_valid = (
                max(abs(a - b) for a, b in zip(before[0], INITIAL_TCP))
                <= INITIAL_TOLERANCE_M
                and 0.079 <= before[1] <= 0.081
                and math.dist(before[2], INITIAL_OBJECT) <= 0.001
            )
            if not initial_state_valid:
                violations.append(
                    "initial: scene state differs from frozen initial state"
                )
        elif previous_after is not None and (
            math.dist(before[0], previous_after[0]) > _EPS
            or abs(before[1] - previous_after[1]) > _EPS
            or math.dist(before[2], previous_after[2]) > _EPS
        ):
            violations.append(f"step {index}: observation discontinuity")
        advance(before, index - 1)
        check_state(before, phase, index, "before")
        action_phase = phase
        decision = record.get("decision")
        feedback = record.get("feedback")
        accepted = (
            isinstance(decision, Mapping)
            and isinstance(feedback, Mapping)
            and feedback.get("accepted") is True
            and feedback.get("reason") is None
            and decision.get("action_id") == feedback.get("action_id")
        )
        action = decision.get("action_id") if isinstance(decision, Mapping) else None
        if not accepted:
            violations.append(f"step {index}: model or execution error")
        allowed = {"hold"} if phase == len(names) else _ACTIONS[task.name][phase]
        if not isinstance(action, str) or action not in allowed:
            violations.append(
                f"step {index}: action violates stage order or restarts completed task"
            )
        # Check the whole physical transition under the phase active before the
        # action, then latch newly measured completion for the next decision.
        check_state(after, action_phase, index, "after")
        advance(after, index)
        final_targets_met = final_condition(after)
        stable = (
            accepted
            and action == "hold"
            and phase == len(names)
            and final_targets_met
            and math.dist(before[0], after[0]) <= STABLE_MOTION_M + _EPS
        )
        hold_streak = hold_streak + 1 if stable else 0
        if hold_streak >= REQUIRED_HOLDS and first_completion_step is None:
            first_completion_step = index
        previous_after = after
    return {
        "pass": bool(
            not violations
            and initial_state_valid
            and trace_complete
            and phase == len(names)
            and final_targets_met
            and hold_streak >= REQUIRED_HOLDS
        ),
        "stages_reached": list(stage_steps),
        "stage_steps": stage_steps,
        "violations": violations,
        "first_completion_step": first_completion_step,
        "final_targets_met": final_targets_met,
        "hold_streak": hold_streak,
        "initial_state_valid": initial_state_valid,
        "trace_complete": trace_complete,
    }
