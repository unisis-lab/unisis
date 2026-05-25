#!/usr/bin/env python3
"""
Focused tests for recorder collector/controller behavior.
"""

import os
import sys
import unittest
from unittest.mock import patch

# Add project root directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unisis.engine.data.recording.collectors import DefaultObservationCollector
from unisis.engine.data.recording.controller import RecorderController
from unisis.engine.unisis import Unisis


class FakeEntity:
    def __init__(self, entity_id, position, rotation, velocity):
        self.id = entity_id
        self.position = position
        self.rotation = rotation
        self.velocity = velocity

    def update_from_backend(self):
        return None


class FakeEntityManager:
    def __init__(self, entities):
        self._entities = entities

    def get_all_entities(self):
        return self._entities


class FakeSim:
    def __init__(self, dt=0.1):
        self._entity_manager = FakeEntityManager(
            [
                FakeEntity("robot", [1, 2, 3], [0, 0, 0, 1], [0.1, 0.2, 0.3]),
                FakeEntity("cube", [4, 5, 6], [0, 0, 1, 0], [0.0, 0.0, 0.0]),
            ]
        )
        self._sensor_outputs = {
            "cam_front": {"rgb": [[[1, 2, 3]]]},
            "cam_wrist": {"rgb": [[[4, 5, 6]]]},
        }
        self._dt = dt

    def get_entity_manager(self):
        return self._entity_manager

    def get_sensor_output(self, handle_id):
        return self._sensor_outputs[handle_id]

    def get_sim_dt_seconds(self):
        if self._dt is None:
            raise RuntimeError("dt unknown")
        return self._dt


class FakeRecordingBackend:
    def __init__(self):
        self.started = []
        self.steps = []
        self.finished = 0
        self.timing = []
        self.exported = None
        self.cleaned = False

    def start_episode(self, episode):
        self.started.append(episode)

    def record_step(self, observation, action, language_instruction=None):
        self.steps.append((observation, action, language_instruction))

    def finish_episode(self):
        self.finished += 1
        return len(self.steps)

    def record_episode_timing(self, num_frames, elapsed_seconds):
        self.timing.append((num_frames, elapsed_seconds))

    def export_recordings(
        self, starting_episode, total_episodes, video_keys, camera_configs=None
    ):
        self.exported = (
            starting_episode,
            total_episodes,
            list(video_keys),
            dict(camera_configs or {}),
        )
        return "outputs/user/dataset"

    def cleanup(self):
        self.cleaned = True


class FakeLeRobotBackend(FakeRecordingBackend):
    created_kwargs = None

    def __init__(self, **kwargs):
        super().__init__()
        self.created_kwargs = kwargs
        FakeLeRobotBackend.created_kwargs = kwargs


class RecorderControllerTests(unittest.TestCase):
    def test_default_collector_collects_state_and_images(self):
        sim = FakeSim()
        collector = DefaultObservationCollector(
            sim=sim,
            camera_handles={"front": "cam_front", "wrist": "cam_wrist"},
        )

        obs = collector.collect()

        self.assertIn("entity_robot", obs)
        self.assertIn("entity_cube", obs)
        self.assertIn("observation", obs)
        self.assertIn("state", obs["observation"])
        self.assertIn("images", obs["observation"])
        self.assertIn("front", obs["observation"]["images"])
        self.assertIn("wrist", obs["observation"]["images"])
        self.assertEqual(obs["observation"]["images"]["wrist"], [[[4, 5, 6]]])
        self.assertGreater(len(obs["observation"]["state"]), 0)

    def test_controller_records_steps_and_finalizes(self):
        sim = FakeSim()
        backend = FakeRecordingBackend()
        collector = DefaultObservationCollector(
            sim=sim,
            camera_handles={"front": "cam_front"},
        )
        controller = RecorderController(
            sim=sim,
            backend=backend,
            collector=collector,
            record_timing="after",
            camera_configs={"front": {"width": 64, "height": 64, "channels": 3}},
        )

        controller.start_episode(episode=2, task="stack block")
        controller.set_pending_action([0.5, 0.2])
        controller.on_step(sim, 7)
        num_frames = controller.stop_episode()
        output_path = controller.finalize()

        self.assertEqual(backend.started, [2])
        self.assertEqual(num_frames, 1)
        self.assertEqual(len(backend.steps), 1)
        self.assertEqual(backend.steps[0][1], [0.5, 0.2])
        self.assertEqual(backend.steps[0][2], "stack block")
        self.assertEqual(backend.exported[0], 2)
        self.assertEqual(backend.exported[1], 1)
        self.assertEqual(backend.exported[2], ["front"])
        self.assertEqual(output_path, "outputs/user/dataset")
        self.assertTrue(backend.cleaned)

    def test_controller_records_at_configured_hz(self):
        sim = FakeSim()
        backend = FakeRecordingBackend()
        collector = DefaultObservationCollector(sim=sim)
        actions = []

        def action_provider(_sim, step_index):
            actions.append(step_index)
            return [float(step_index)]

        controller = RecorderController(
            sim=sim,
            backend=backend,
            collector=collector,
            record_timing="after",
            record_hz=2.5,
            action_provider=action_provider,
        )

        controller.start_episode(episode=0)
        for step_index in range(1, 8):
            controller.on_step(sim, step_index)

        self.assertEqual(len(backend.steps), 2)
        self.assertEqual(actions, [1, 5])
        self.assertEqual(backend.steps[0][1], [1.0])
        self.assertEqual(backend.steps[1][1], [5.0])

    def test_controller_resets_hz_sampling_each_episode(self):
        sim = FakeSim()
        backend = FakeRecordingBackend()
        collector = DefaultObservationCollector(sim=sim)
        controller = RecorderController(
            sim=sim,
            backend=backend,
            collector=collector,
            record_timing="after",
            record_hz=2.5,
        )

        controller.start_episode(episode=0)
        controller.on_step(sim, 1)
        controller.on_step(sim, 2)
        controller.stop_episode()
        controller.start_episode(episode=1)
        controller.set_pending_action([9.0])
        controller.on_step(sim, 10)

        self.assertEqual(len(backend.steps), 2)
        self.assertEqual(backend.steps[-1][1], [9.0])

    def test_controller_surfaces_missing_dt_for_record_hz(self):
        sim = FakeSim(dt=None)
        backend = FakeRecordingBackend()
        collector = DefaultObservationCollector(sim=sim)
        controller = RecorderController(
            sim=sim,
            backend=backend,
            collector=collector,
            record_timing="after",
            record_hz=2.5,
        )

        with self.assertRaisesRegex(RuntimeError, "dt unknown"):
            controller.start_episode(episode=0)

    def test_unisis_register_recorder_preserves_existing_camera_metadata(self):
        sim = object.__new__(Unisis)
        sim._recorder_controller = None
        sim._before_step_callbacks = []
        sim._after_step_callbacks = []

        with patch(
            "unisis.engine.unisis.LeRobotDatasetBackend",
            FakeLeRobotBackend,
        ):
            controller = sim.register_recorder(
                backend="lerobot",
                output_dir="outputs",
                repo_id="user/dataset",
                task="observe",
                fps=30,
                camera_handles={"wrist": "sensor_1"},
                camera_metadata={"wrist": {"width": 320, "height": 240, "channels": 3}},
                include_entity_states=False,
                include_flat_state=False,
            )

        self.assertEqual(controller.collector.camera_handles, {"wrist": "sensor_1"})
        self.assertEqual(
            controller.camera_configs,
            {"wrist": {"width": 320, "height": 240, "channels": 3}},
        )
        self.assertEqual(FakeLeRobotBackend.created_kwargs["image_keys"], ["wrist"])


if __name__ == "__main__":
    unittest.main()
