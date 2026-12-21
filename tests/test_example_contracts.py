"""Example boundaries: policy units/images and explicit download behavior."""

import contextlib
import io
import math
import unittest
from unittest.mock import patch

import numpy as np

from examples.policies import prepare_pi05
from examples.policies.pi05_genesis import (
    GRASP_CENTER_IN_HAND,
    format_observation,
    normalized_to_delta,
    placement_streak,
    policy_to_hand_delta,
)


class PolicyExampleTests(unittest.TestCase):
    def test_region_hit_while_holding_is_not_completed_placement(self):
        self.assertEqual(
            placement_streak(
                19, goal_met=True, gripper_command=0, opening_m=0.08, motion_m=0
            ),
            0,  # Native zero holds the existing target; it is not a release command.
        )
        self.assertEqual(
            placement_streak(
                0, goal_met=True, gripper_command=1, opening_m=0.05, motion_m=0
            ),
            0,
        )
        self.assertEqual(
            placement_streak(
                19, goal_met=True, gripper_command=-1, opening_m=0.08, motion_m=0.02
            ),
            0,
        )
        self.assertEqual(
            placement_streak(
                19, goal_met=False, gripper_command=-1, opening_m=0.08, motion_m=0
            ),
            0,
        )
        self.assertEqual(
            placement_streak(
                19, goal_met=True, gripper_command=-1, opening_m=0.08, motion_m=0.0001
            ),
            20,
        )

    def test_libero_units_clip_at_controller_input_boundary(self):
        # robosuite OSC_POSE max translation is 5 cm and max rotation 0.5 rad.
        actual = normalized_to_delta([2, -2, 0.5, 1, -1, 0.2, -1])
        np.testing.assert_allclose(actual, [0.05, -0.05, 0.025, 0.5, -0.5, 0.1, -1])

    def test_invalid_actions_fail_before_simulation(self):
        for action in ([0] * 6, [0] * 8, [float("nan")] * 7, [float("inf")] * 7):
            with self.subTest(action=action), self.assertRaises(ValueError):
                normalized_to_delta(action)

    def test_grasp_state_and_libero_image_convention(self):
        pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        raw = {
            "robot_state": {
                "eef": {
                    "pos": [[0.1, 0.2, 0.3]],
                    "quat": [[0, 0, math.sqrt(0.5), math.sqrt(0.5)]],
                },
                "gripper": {"qpos": [[0.03, 0.04]]},
            },
            "pixels": {"image": pixels, "image2": pixels[::-1].copy()},
        }
        result = format_observation(raw, "pick up the box")
        np.testing.assert_allclose(
            result["observation.state"],
            [0.1, 0.2, 0.403, 0, 0, math.pi / 2, 0.03, -0.04],
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            result["observation.images.image"], pixels[:, ::-1]
        )
        np.testing.assert_array_equal(
            result["observation.images.image2"], pixels[::-1, ::-1]
        )

    def test_rotation_preserves_commanded_grasp_point_motion(self):
        from scipy.spatial.transform import Rotation

        hand = np.array([0.2, -0.1, 0.4])
        orientation = Rotation.from_euler("xyz", [0.4, -0.2, 0.7])
        command = [0.3, -0.4, 0.1, 0.8, -0.7, 0.5, -1]
        delta = policy_to_hand_delta(command, orientation.as_quat())
        target_orientation = (
            Rotation.from_rotvec(np.array(command[3:6]) * 0.5) * orientation
        )
        before = hand + orientation.apply(GRASP_CENTER_IN_HAND)
        after = hand + delta[:3] + target_orientation.apply(GRASP_CENTER_IN_HAND)
        np.testing.assert_allclose(
            after - before, np.array(command[:3]) * 0.05, atol=1e-12
        )
        self.assertEqual(delta[6], -1)

    def test_prepare_is_offline_by_default(self):
        with (
            patch("sys.argv", ["prepare_pi05"]),
            patch("huggingface_hub.hf_hub_download") as download,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            prepare_pi05.main()
        self.assertTrue(download.call_args_list)
        for call in download.call_args_list:
            self.assertTrue(call.kwargs["local_files_only"])
            self.assertEqual(len(call.kwargs["revision"]), 40)

    def test_denied_tokenizer_stops_before_model_download(self):
        with (
            patch("sys.argv", ["prepare_pi05", "--download"]),
            patch(
                "huggingface_hub.hf_hub_download", side_effect=PermissionError("gated")
            ) as download,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(PermissionError):
                prepare_pi05.main()
        download.assert_called_once()
        self.assertEqual(download.call_args.args[0], "google/paligemma-3b-pt-224")

    def test_download_network_failure_is_not_reported_as_offline(self):
        from huggingface_hub.errors import LocalEntryNotFoundError

        output = io.StringIO()
        with (
            patch("sys.argv", ["prepare_pi05", "--download"]),
            patch(
                "huggingface_hub.hf_hub_download",
                side_effect=[
                    "cached-tokenizer",
                    LocalEntryNotFoundError("network unavailable"),
                ],
            ) as download,
            contextlib.redirect_stdout(output),
        ):
            with self.assertRaisesRegex(LocalEntryNotFoundError, "network unavailable"):
                prepare_pi05.main()
        self.assertEqual(download.call_count, 2)
        self.assertNotIn("No files downloaded", output.getvalue())


if __name__ == "__main__":
    unittest.main()
