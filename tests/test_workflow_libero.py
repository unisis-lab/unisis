"""Exercise native LIBERO observation conversion without rendering a scene."""

import importlib.util
import math
import unittest
from types import SimpleNamespace

import numpy as np

from unisis.workflows.tasks.libero import LiberoTask, _prepare_native_config


@unittest.skipUnless(importlib.util.find_spec("libero"), "requires profiles/libero")
class LiberoObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _prepare_native_config()

    def setUp(self):
        self.task = object.__new__(LiberoTask)
        self.task.env = SimpleNamespace(task_description="put the object in the basket")
        self.task.contract = SimpleNamespace(
            cameras={
                "observation.images.image": (2, 3, 3),
                "observation.images.image2": (2, 3, 3),
            }
        )
        self.pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        self.raw = {
            "pixels": {"image": self.pixels, "image2": self.pixels + 20},
            "robot_state": {
                "eef": {
                    "pos": np.array([0.1, 0.2, 0.3]),
                    "quat": np.array([0, 0, math.sqrt(0.5), math.sqrt(0.5)]),
                },
                "gripper": {"qpos": np.array([0.03, -0.04])},
            },
            "environment_state": np.array([99]),
        }

    def test_upstream_canonical_observation_preserves_state_and_rotates_rgb_once(self):
        observation = self.task._format(self.raw)

        np.testing.assert_allclose(
            observation["observation.state"],
            [0.1, 0.2, 0.3, 0, 0, math.pi / 2, 0.03, -0.04],
            atol=1e-6,
        )
        self.assertEqual(observation["observation.state"].dtype, np.float32)
        self.assertEqual(observation["task"], self.task.env.task_description)
        self.assertNotIn("observation.environment_state", observation)
        for name in ("image", "image2"):
            image = observation[f"observation.images.{name}"]
            np.testing.assert_array_equal(image, self.raw["pixels"][name][::-1, ::-1])
            self.assertEqual(image.dtype, np.uint8)
            self.assertTrue(image.flags.c_contiguous)
            self.assertFalse(np.shares_memory(image, self.raw["pixels"][name]))

    def test_upstream_rejects_non_rgb_camera_data(self):
        self.raw["pixels"]["image"] = self.pixels.astype(np.float32)
        with self.assertRaisesRegex(ValueError, "HWC uint8"):
            self.task._format(self.raw)


if __name__ == "__main__":
    unittest.main()
