"""Refresh changing policy metadata through the real loopback gRPC transport."""

import threading
import unittest
from concurrent import futures

import grpc
import numpy as np

from unisis.workflows.errors import WorkflowError
from unisis.workflows.policies.config import PolicySpec
from unisis.workflows.policies.rpc.client import RemotePolicy
from unisis.workflows.policies.rpc.codec import PROTOCOL, _options, _rpc
from unisis.workflows.policies.rpc.server import PolicyService
from unisis.workflows.tasks.base import TaskContract


class ChangingPolicy:
    def __init__(self):
        self.seed = None
        self.steps = 0

    def metadata(self):
        return {
            "noise": {"seed": self.seed, "chunks": self.steps},
            "rpc": {"protocol": "server-value"},
            "worker": {"runtime": "server-value"},
        }

    def reset(self, seed):
        self.seed, self.steps = seed, 0

    def act(self, observation):
        self.steps += 1
        return np.zeros(1, dtype=np.float32)

    def close(self):
        pass


class MetadataService(PolicyService):
    def __init__(self, policy):
        super().__init__(factory=lambda spec, contract: policy)
        self.metadata_requests = []
        self.stale_reply = False
        self.invalid_json = False
        self.block_metadata = False
        self.metadata_entered = threading.Event()
        self.metadata_release = threading.Event()

    def Metadata(self, request, context):
        self.metadata_requests.append(request.session_id)
        if self.block_metadata:
            self.metadata_entered.set()
            self.metadata_release.wait(timeout=5)
        reply = super().Metadata(request, context)
        if self.stale_reply:
            reply.session_id = "another-session"
        if self.invalid_json:
            reply.metadata_json = "[]"
        return reply


class WorkflowRpcMetadataTests(unittest.TestCase):
    def setUp(self):
        self.stopping = threading.Event()
        self.policy = ChangingPolicy()
        self.service = MetadataService(self.policy)
        _, _, bindings = _rpc()
        self.server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=2), options=_options()
        )
        bindings.add_PolicyServiceServicer_to_server(self.service, self.server)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.assertGreater(port, 0)
        self.server.start()
        self.addCleanup(lambda: self.server.stop(0).wait())
        self.addCleanup(self.service.close)
        self.addCleanup(self.service.metadata_release.set)
        contract = TaskContract(
            robot="test",
            control_mode="position",
            action_names=("joint",),
            action_units=("radians",),
            action_low=(-1.0,),
            action_high=(1.0,),
            control_hz=20,
            state_names=("joint",),
            cameras={},
            language_required=False,
        )
        self.client = RemotePolicy(
            PolicySpec(
                path="unused", contract=contract, endpoint=f"127.0.0.1:{port}"
            ),
            contract,
            stopping=self.stopping.is_set,
            _init_timeout=5,
        )
        self.addCleanup(self.client.close)
        # SubprocessPolicy adds this client-owned field after RPC setup.
        self.worker = {"runtime": "pi05", "profile_lock_sha256": "local-lock"}
        self.client._metadata["worker"] = self.worker.copy()

    def test_reset_and_act_refresh_metadata_and_keep_transport_provenance(self):
        self.assertEqual(self.client.metadata()["noise"], {"seed": None, "chunks": 0})
        self.client.reset(seed=7)
        self.assertEqual(self.client.metadata()["noise"], {"seed": 7, "chunks": 0})
        self.client.act({"observation.state": np.zeros(1, dtype=np.float32)})
        metadata = self.client.metadata()
        self.assertEqual(metadata["noise"], {"seed": 7, "chunks": 1})
        self.assertEqual(metadata["worker"], self.worker)
        self.assertEqual(
            metadata["rpc"],
            {"protocol": PROTOCOL, "transport": "tcp", "action_sequence_length": 1},
        )
        self.assertEqual(
            self.service.metadata_requests, [self.client.session_id] * 3
        )
        self.assertIn("service_versions", metadata)

    def test_cancelled_and_closed_clients_return_last_cache_without_rpc(self):
        self.client.reset(seed=8)
        cached = self.client.metadata()
        self.stopping.set()
        self.policy.steps = 99
        self.assertEqual(self.client.metadata(), cached)
        self.client.close()
        self.assertIsNone(self.client.channel)
        self.stopping.clear()
        self.assertEqual(self.client.metadata(), cached)
        self.assertEqual(len(self.service.metadata_requests), 1)

    def test_stale_reply_fails_without_poisoning_cache(self):
        cached = self.client.metadata()
        self.service.stale_reply = True
        with self.assertRaises(WorkflowError) as raised:
            self.client.metadata()
        self.assertEqual(raised.exception.code, "stale_policy_reply")
        self.assertIsNone(self.client.channel)
        self.assertEqual(self.client.metadata(), cached)

    def test_malformed_metadata_is_rejected(self):
        cached = self.client.metadata()
        self.service.invalid_json = True
        with self.assertRaises(WorkflowError) as raised:
            self.client.metadata()
        self.assertEqual(raised.exception.code, "invalid_rpc_reply")
        self.assertIsNone(self.client.channel)
        self.assertEqual(self.client.metadata(), cached)

    def test_cancellation_during_refresh_returns_last_valid_snapshot(self):
        cached = self.client.metadata()
        self.service.block_metadata = True
        with futures.ThreadPoolExecutor(max_workers=1) as executor:
            refresh = executor.submit(self.client.metadata)
            try:
                self.assertTrue(self.service.metadata_entered.wait(timeout=2))
                self.stopping.set()
                self.assertEqual(refresh.result(timeout=2), cached)
                self.assertIsNone(self.client.channel)
            finally:
                self.service.metadata_release.set()


if __name__ == "__main__":
    unittest.main()
