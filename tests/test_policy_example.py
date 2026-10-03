"""The archived examples use Python APIs and the registered LeRobot recorder."""

from types import SimpleNamespace

import pytest

from examples.deprecated import _policy_example


@pytest.mark.parametrize("record", [False, True])
def test_example_runs_policy_and_finalizes_recording(monkeypatch, record):
    events = []
    registered = {}

    class Sim:
        def __init__(self, **kwargs):
            pass

        def initialize(self):
            pass

        def create_scene(self, **kwargs):
            assert kwargs == {"show_viewer": True, "auto_build": False}

        def register_recorder(self, **kwargs):
            registered.update(kwargs)

        def build_scene(self, **kwargs):
            events.append("build")

        def start_recording_episode(self):
            events.append("start")

        def set_recorder_action(self, action):
            events.append(("action", action))

        def step(self):
            events.append("step")

        def finalize_recorder(self):
            events.append("finalize")
            return "outputs/local/test"

        def close_scene(self):
            events.append("close")

        def get_entity_manager(self):
            return SimpleNamespace(get_all_entities=lambda: [])

    monkeypatch.setattr(_policy_example, "Unisis", Sim)
    monkeypatch.setattr(_policy_example.time, "sleep", lambda _: None)

    def policy(sim, observation):
        return [float(observation["_frame_index"])]

    _policy_example.run_policy_example(
        setup=lambda _: events.append("setup"),
        policy=policy,
        reset=lambda _: events.append("reset"),
        repo_id="local/test" if record else None,
        cameras=[{"key": "front"}],
        task="move",
        frames=2,
        fps=30,
    )
    expected = ["setup", "build", "reset"]
    if record:
        expected += [
            "start",
            ("action", [0.0]),
            "step",
            ("action", [1.0]),
            "step",
            "finalize",
        ]
        assert registered["backend_config"] == {"use_videos": True}
        assert registered["camera_configs"] == [{"key": "front"}]
        assert registered["record_timing"] == "before"
        assert registered["task"] == "move"
        assert registered["fps"] == 30
    else:
        expected += ["step", "step"]
        assert not registered
    assert events == expected + ["close"]
