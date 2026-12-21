"""Recorded actions must have the dimensions and timebase replay expects."""

import unittest

import numpy as np

from examples.datasets.lerobot_franka import validate_frame


class LeRobotExampleTests(unittest.TestCase):
    def test_valid_state_action_and_frame_time(self):
        frame = {
            "observation.state": np.zeros(9),
            "action": np.ones(9),
            "episode_index": 0,
            "frame_index": 2,
            "timestamp": 0.1,
        }
        state, action = validate_frame(frame, 2)
        np.testing.assert_array_equal(state, np.zeros(9))
        np.testing.assert_array_equal(action, np.ones(9))

    def test_rejects_invalid_shape_values_time_or_episode(self):
        valid = {
            "observation.state": np.zeros(9),
            "action": np.ones(9),
            "episode_index": 0,
            "frame_index": 2,
            "timestamp": 0.1,
        }
        for key, value in [
            ("action", np.ones(7)),
            ("observation.state", np.full(9, np.nan)),
            ("timestamp", 0.2),
            ("episode_index", 1),
            ("frame_index", 3),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_frame({**valid, key: value}, 2)


if __name__ == "__main__":
    unittest.main()
