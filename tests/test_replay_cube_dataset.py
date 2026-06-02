from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.synthesis.recorder.replay_cube_dataset import CubeReplayEnv


class FakeGripperAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float | None]] = []

    def close_gripper(self, width: float | None = None) -> None:
        self.calls.append(("close_gripper", width))

    def apply_grasp_force(self) -> None:
        self.calls.append(("apply_grasp_force", None))

    def open_gripper(self, width: float) -> None:
        self.calls.append(("open_gripper", width))


def _make_replay_env(*, hold_grasp_force: bool = True) -> CubeReplayEnv:
    env = object.__new__(CubeReplayEnv)
    env.gripper_force_threshold = 0.012
    env.hold_grasp_force = hold_grasp_force
    return env


def test_replay_gripper_negative_action_closes_and_applies_force() -> None:
    env = _make_replay_env()
    adapter = FakeGripperAdapter()

    env._control_gripper(adapter, target_opening=0.0, gripper_action=-1.0)

    assert adapter.calls == [
        ("close_gripper", None),
        ("apply_grasp_force", None),
    ]


def test_replay_gripper_positive_action_opens_to_target_width() -> None:
    env = _make_replay_env()
    adapter = FakeGripperAdapter()

    env._control_gripper(adapter, target_opening=0.03, gripper_action=1.0)

    assert adapter.calls == [("open_gripper", 0.03)]


def test_replay_gripper_threshold_still_closes_without_negative_action() -> None:
    env = _make_replay_env()
    adapter = FakeGripperAdapter()

    env._control_gripper(adapter, target_opening=0.005, gripper_action=1.0)

    assert adapter.calls == [
        ("close_gripper", None),
        ("apply_grasp_force", None),
    ]


def test_replay_gripper_can_close_without_continuous_force() -> None:
    env = _make_replay_env(hold_grasp_force=False)
    adapter = FakeGripperAdapter()

    env._control_gripper(adapter, target_opening=0.0, gripper_action=-1.0)

    assert adapter.calls == [("close_gripper", None)]
