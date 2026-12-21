"""Legacy async users get an actionable error instead of a missing-module failure."""

import unittest
from unittest.mock import patch

from unisis.policies.lerobot_async.client import (
    AsyncPolicyClient,
    AsyncPolicyClientConfig,
)


class LegacyAsyncRuntimeTests(unittest.TestCase):
    def test_new_remote_version_is_rejected_before_connecting(self):
        with (
            patch("unisis.policies.lerobot_async.runtime.version", return_value="0.7.0"),
            patch("grpc.insecure_channel") as channel,
            self.assertRaisesRegex(RuntimeError, "profiles/lerobot-async"),
        ):
            AsyncPolicyClient(AsyncPolicyClientConfig(
                server_address="localhost:1", pretrained_name_or_path="unused",
            ))
        channel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
