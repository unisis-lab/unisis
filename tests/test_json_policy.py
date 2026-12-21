"""JSON policy transport and strict checkpoint observation boundaries."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import grpc
import numpy as np
import torch

from examples.policies.smolvla_policy_server import _make_smolvla_obs_to_batch
from unisis.policies.json_rpc.client import RemotePolicyClient
from unisis.policies.json_rpc.server import run_async_inference_server


class JsonPolicyTransportTests(unittest.TestCase):
    def setUp(self):
        self.policy = Mock()
        self.policy.select_action.return_value = torch.zeros(6)
        real_server = grpc.server
        ports = []
        def make_server(*args, **kwargs):
            server = real_server(*args, **kwargs)
            bind = server.add_insecure_port
            def capture_port(address):
                ports.append(bind(address))
                return ports[-1]
            server.add_insecure_port = capture_port
            return server
        with patch("unisis.policies.json_rpc.server.grpc.server", side_effect=make_server):
            self.server = run_async_inference_server(
                self.policy, lambda obs: obs, host="127.0.0.1", port=0,
                postprocess_action=lambda action: action + 2,
            )
        self.addCleanup(lambda: self.server.stop(0).wait())
        self.port = ports[0]
        self.client = RemotePolicyClient("127.0.0.1", self.port)
        self.addCleanup(self.client.close)

    def test_full_size_json_camera_reaches_policy_and_action_is_postprocessed(self):
        image = np.full((480, 640, 3), 255, dtype=np.uint8)
        result = self.client.get_action({"observation.images.camera1": image})
        self.assertEqual(result, [2.] * 6)
        received = self.policy.select_action.call_args.args[0]
        np.testing.assert_array_equal(received["observation.images.camera1"], image)

    def test_json_and_official_protobuf_modules_can_coexist(self):
        from lerobot.transport import services_pb2 as official

        from unisis.policies.json_rpc import services_pb2 as private
        self.assertEqual(official.Empty.DESCRIPTOR.full_name, "transport.Empty")
        self.assertEqual(private.Empty.DESCRIPTOR.full_name, "unisis.json_policy.Empty")

    def test_wrong_async_client_is_rejected_at_handshake(self):
        from unisis.policies.lerobot_async.client import (
            AsyncPolicyClient,
            AsyncPolicyClientConfig,
        )
        from unisis.policies.lerobot_async.runtime import legacy_runtime_available

        if not legacy_runtime_available():
            with self.assertRaisesRegex(RuntimeError, "profiles/lerobot-async"):
                AsyncPolicyClient(AsyncPolicyClientConfig(
                    server_address=f"127.0.0.1:{self.port}", pretrained_name_or_path="unused",
                ))
            self.policy.select_action.assert_not_called()
            return
        client = AsyncPolicyClient(AsyncPolicyClientConfig(
            server_address=f"127.0.0.1:{self.port}", pretrained_name_or_path="unused",
        ))
        try:
            self.assertFalse(client.start())
        finally:
            client.stop()
        self.policy.select_action.assert_not_called()


class SmolVLAObservationTests(unittest.TestCase):
    def setUp(self):
        config = SimpleNamespace(
            input_features={"observation.state": SimpleNamespace(shape=(6,))},
            image_features={"observation.images.front": SimpleNamespace(shape=(3, 2, 2))},
            empty_cameras=0,
        )
        self.preprocess = Mock(side_effect=lambda batch: batch)
        self.convert = _make_smolvla_obs_to_batch(SimpleNamespace(config=config), self.preprocess)
        self.observation = {
            "observation.state": [0] * 6,
            "observation.images.front": np.full((2, 2, 3), 255, dtype=np.uint8).tolist(),
            "task": "pick the cube",
        }

    def test_missing_observations_are_not_fabricated(self):
        for key in self.observation:
            observation = dict(self.observation)
            observation.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.convert(observation)
        self.preprocess.assert_not_called()

    def test_wrong_state_and_camera_values_fail_before_preprocessing(self):
        for key, value in (
            ("observation.state", [0] * 7),
            ("observation.state", [float("nan")] * 6),
            ("observation.images.front", np.zeros((3, 3, 3), dtype=np.uint8)),
            ("observation.images.front", np.full((2, 2, 3), 256)),
            ("task", ""),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.convert({**self.observation, key: value})
        self.preprocess.assert_not_called()

    def test_saved_preprocessor_receives_real_state_rgb_and_task(self):
        batch = self.convert(self.observation)
        self.preprocess.assert_called_once()
        self.assertEqual(tuple(batch["observation.state"].shape), (6,))
        self.assertTrue(torch.equal(batch["observation.images.front"], torch.ones(3, 2, 2)))
        self.assertEqual(batch["task"], "pick the cube")
        self.assertNotIn("observation.language.tokens", batch)


if __name__ == "__main__":
    unittest.main()
