"""Pure trace tests for frozen task order, physical completion, and failures."""

import copy
import unittest

from examples.teleop.agentic.task_suite import INITIAL_TCP, TASKS, evaluate_trace


def _observation(tcp=INITIAL_TCP, opening=0.08, block=(0.5, 0.0, 0.025)):
    return {
        "tcp_position": list(tcp),
        "gripper_opening_m": opening,
        "objects": [{"name": "wood_block", "position": list(block)}],
    }


_SUCCESS_ACTIONS = {
    "negative_yz": ["right"] * 3 + ["down"] * 4,
    "xyz_stages": ["forward"] * 3 + ["left"] * 3 + ["up"] * 3,
    "object_relative": ["forward"] * 6 + ["left"] * 3,
    "close_move_open": ["close"] + ["right"] * 3 + ["open"],
    "out_and_back": ["forward"] * 3 + ["back"] * 3,
}
_DIRECTIONS = {
    "forward": (0, 0.005),
    "back": (0, -0.005),
    "left": (1, 0.005),
    "right": (1, -0.005),
    "up": (2, 0.005),
    "down": (2, -0.005),
}


def _trace(task, actions=None, *, initial=None, updates=None):
    actions = list(_SUCCESS_ACTIONS[task.name] if actions is None else actions)
    actions += ["hold"] * (task.max_decisions - len(actions))
    state = copy.deepcopy(initial or _observation())
    records = []
    for step, action in enumerate(actions, 1):
        before = copy.deepcopy(state)
        if action in _DIRECTIONS:
            axis, delta = _DIRECTIONS[action]
            state["tcp_position"][axis] += delta
        elif action in {"open", "close"}:
            state["gripper_opening_m"] = 0.08 if action == "open" else 0.0
        if updates and step in updates:
            updates[step](state)
        records.append(
            {
                "decision_index": step,
                "request": {"task": task.prompt, "observation": before},
                "decision": {"action_id": action},
                "feedback": {"action_id": action, "accepted": True, "reason": None},
                "observation_after": copy.deepcopy(state),
            }
        )
    records.append(
        {
            "event": "run_end",
            "result": {
                "status": "decision_limit",
                "decisions": len(actions),
                "inference_failures": 0,
            },
        }
    )
    return records


class TaskSuiteTests(unittest.TestCase):
    def test_frozen_catalogue_and_all_five_successes(self):
        self.assertEqual([x.max_decisions for x in TASKS], [24, 32, 24, 24, 24])
        for task in TASKS:
            with self.subTest(task=task.name):
                result = evaluate_trace(task, _trace(task))
                self.assertTrue(result["pass"], result)
                self.assertTrue(result["final_targets_met"])
                self.assertEqual(
                    result["first_completion_step"],
                    len(_SUCCESS_ACTIONS[task.name]) + 3,
                )
                self.assertGreaterEqual(result["hold_streak"], 3)
                self.assertFalse(result["violations"])

    def test_future_stage_action_cannot_use_its_own_after_state_as_permission(self):
        task = TASKS[1]
        actions = ["left"] + _SUCCESS_ACTIONS[task.name]
        result = evaluate_trace(task, _trace(task, actions))
        self.assertFalse(result["pass"])
        self.assertTrue(
            any(
                "step 1: action violates stage order" in x for x in result["violations"]
            )
        )
        self.assertTrue(any("fixed Y axis drift" in x for x in result["violations"]))

    def test_measured_threshold_allows_next_stage_on_following_decision(self):
        task = TASKS[1]
        result = evaluate_trace(task, _trace(task))
        self.assertEqual(
            result["stage_steps"], {"positive_x": 3, "positive_y": 6, "positive_z": 9}
        )
        self.assertTrue(result["pass"])

    def test_already_met_initial_stage_is_latched_without_required_command(self):
        task = TASKS[0]
        initial = _observation((INITIAL_TCP[0], -0.015, INITIAL_TCP[2]))
        result = evaluate_trace(task, _trace(task, ["down"] * 4, initial=initial))
        self.assertEqual(result["stage_steps"]["negative_y"], 0)
        self.assertFalse(
            any("action violates stage order" in x for x in result["violations"])
        )
        # Different initial conditions still fail this frozen comparison matrix.
        self.assertFalse(result["initial_state_valid"])
        self.assertFalse(result["pass"])

    def test_return_initial_position_is_not_a_completed_round_trip(self):
        task = TASKS[4]
        result = evaluate_trace(task, _trace(task, []))
        self.assertTrue(result["final_targets_met"])
        self.assertEqual(result["stages_reached"], [])
        self.assertEqual(result["hold_streak"], 0)
        self.assertIsNone(result["first_completion_step"])
        self.assertFalse(result["pass"])

    def test_restart_after_success_cannot_be_hidden_by_returning_again(self):
        task = TASKS[4]
        actions = _SUCCESS_ACTIONS[task.name] + ["hold"] * 3 + ["forward", "back"]
        result = evaluate_trace(task, _trace(task, actions))
        self.assertEqual(result["first_completion_step"], 9)
        self.assertTrue(result["final_targets_met"])
        self.assertGreaterEqual(result["hold_streak"], 3)
        self.assertFalse(result["pass"])
        self.assertTrue(
            any("step 10: action violates" in x for x in result["violations"])
        )

    def test_three_stable_holds_required_and_lagging_hold_does_not_count(self):
        task = TASKS[0]
        moves = _SUCCESS_ACTIONS[task.name]
        result = evaluate_trace(
            task,
            _trace(
                task,
                updates={
                    len(moves) + 1: lambda state: state["tcp_position"].__setitem__(
                        2, state["tcp_position"][2] - 0.002
                    ),
                },
            ),
        )
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["first_completion_step"], len(moves) + 4)
        delayed = ["hold"] * (task.max_decisions - len(moves) - 2) + moves
        result = evaluate_trace(task, _trace(task, delayed))
        self.assertEqual(result["hold_streak"], 2)
        self.assertFalse(result["pass"])

    def test_gripper_stages_require_measured_opening_not_accepted_command(self):
        task = TASKS[3]
        result = evaluate_trace(
            task,
            _trace(
                task,
                updates={
                    1: lambda state: state.__setitem__("gripper_opening_m", 0.03),
                },
            ),
        )
        self.assertFalse(result["pass"])
        self.assertNotIn("closed", result["stages_reached"])
        self.assertTrue(
            any("step 2: action violates" in x for x in result["violations"])
        )
        result = evaluate_trace(
            task, _trace(task, ["close", "right", "open", "right", "right"])
        )
        self.assertFalse(result["pass"])
        self.assertTrue(
            any(
                "fingers opened before movement finished" in x
                for x in result["violations"]
            )
        )

    def test_whole_trajectory_constraints_survive_recovery(self):
        task = TASKS[2]
        variants = {
            "fixed axis": {
                1: lambda s: s["tcp_position"].__setitem__(2, INITIAL_TCP[2] + 0.005),
                2: lambda s: s["tcp_position"].__setitem__(2, INITIAL_TCP[2]),
            },
            "fingers": {
                1: lambda s: s.__setitem__("gripper_opening_m", 0.06),
                2: lambda s: s.__setitem__("gripper_opening_m", 0.08),
            },
            "object": {
                1: lambda s: s["objects"][0]["position"].__setitem__(0, 0.503),
                2: lambda s: s["objects"][0]["position"].__setitem__(0, 0.5),
            },
        }
        for label, updates in variants.items():
            with self.subTest(label=label):
                result = evaluate_trace(task, _trace(task, updates=updates))
                self.assertFalse(result["pass"])
                self.assertTrue(result["final_targets_met"])

    def test_empty_truncated_malformed_and_abnormal_traces_fail_without_crashing(self):
        task = TASKS[0]
        baseline = _trace(task)
        cases = [
            [],
            baseline[:-1],
            baseline[:-2] + [baseline[-1]],
            baseline + [baseline[-1]],
            [{}],
        ]
        for path, value in (
            ((0, "request", "observation"), None),
            ((0, "observation_after"), {}),
            ((0, "observation_after", "tcp_position"), [float("nan"), 0, 0]),
            ((0, "decision"), None),
            ((0, "feedback", "accepted"), False),
            ((0, "feedback", "reason"), "IK rejected"),
            ((0, "request", "task"), "different task"),
            ((1, "request", "observation", "tcp_position"), [0.9, 0, 0.2]),
            ((-1, "result", "status"), "stopped"),
            ((-1, "result", "inference_failures"), 1),
        ):
            records = copy.deepcopy(baseline)
            target = records
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            cases.append(records)
        for index, records in enumerate(cases):
            with self.subTest(case=index):
                self.assertFalse(evaluate_trace(task, records)["pass"])

    def test_final_drift_and_completed_threshold_loss_fail(self):
        task = TASKS[1]
        records = _trace(
            task, updates={32: lambda s: s["tcp_position"].__setitem__(0, 0.465)}
        )
        result = evaluate_trace(task, records)
        self.assertFalse(result["pass"])
        self.assertFalse(result["final_targets_met"])
        self.assertTrue(
            any("completed stage threshold lost" in x for x in result["violations"])
        )


if __name__ == "__main__":
    unittest.main()
