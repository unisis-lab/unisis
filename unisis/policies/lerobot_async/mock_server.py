"""Legacy LeRobot 0.6.1 AsyncInference mock; no real policy or 0.7 compatibility."""

from __future__ import annotations

import logging
import pickle
import threading
from concurrent import futures
from queue import Empty, Full, Queue
from typing import Optional

import grpc
import torch

from .runtime import require_legacy_runtime, require_safe_pickle_endpoint

require_legacy_runtime()

from lerobot.async_inference.helpers import (
    RemotePolicyConfig,
    TimedAction,
    TimedObservation,
)
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import receive_bytes_in_chunks

logger = logging.getLogger(__name__)


class _MockAsyncInferenceServicer(services_pb2_grpc.AsyncInferenceServicer):
    def __init__(self, *, action_dim: int = 6, actions_per_chunk: int = 10) -> None:
        self._obs_queue: Queue = Queue(maxsize=8)
        self._policy_config: Optional[RemotePolicyConfig] = None
        self._action_dim = int(action_dim)
        self._actions_per_chunk = int(actions_per_chunk)
        self._lock = threading.Lock()
        self._last_timestep = 0

    def Ready(self, request, context):  # noqa: N802
        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        cfg = pickle.loads(request.data)  # nosec
        with self._lock:
            self._policy_config = cfg
            if getattr(cfg, "actions_per_chunk", None):
                self._actions_per_chunk = int(cfg.actions_per_chunk)
        logger.info(
            "Mock server loaded policy instructions: %s @ %s",
            getattr(cfg, "policy_type", "?"),
            getattr(cfg, "pretrained_name_or_path", "?"),
        )
        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):  # noqa: N802
        data = receive_bytes_in_chunks(
            request_iterator, None, threading.Event(), log_prefix="[MOCK]"
        )
        if not data:
            return services_pb2.Empty()
        obs = pickle.loads(data)  # nosec
        try:
            self._obs_queue.put_nowait(obs)
        except Full:
            try:
                self._obs_queue.get_nowait()
            except Empty:
                pass
            self._obs_queue.put_nowait(obs)
        return services_pb2.Empty()

    def GetActions(self, request, context):  # noqa: N802
        try:
            timed_obs = self._obs_queue.get(timeout=0.05)
        except Empty:
            return services_pb2.Actions(data=b"")

        if not isinstance(timed_obs, TimedObservation):
            return services_pb2.Actions(data=b"")

        with self._lock:
            n = self._actions_per_chunk
            dim = self._action_dim
            # Prefer action shape from features if present.
            feats = getattr(self._policy_config, "lerobot_features", None) or {}
            action_meta = feats.get("action") if isinstance(feats, dict) else None
            if isinstance(action_meta, dict) and action_meta.get("shape"):
                dim = int(action_meta["shape"][0])

        base_ts = int(timed_obs.get_timestep())
        now = float(timed_obs.get_timestamp())
        actions = []
        for i in range(n):
            # Deterministic non-zero pattern so clients can assert connectivity.
            vec = torch.full((dim,), float(base_ts + i) * 0.001, dtype=torch.float32)
            actions.append(
                TimedAction(timestamp=now, timestep=base_ts + i + 1, action=vec)
            )
        with self._lock:
            self._last_timestep = base_ts + n
        return services_pb2.Actions(data=pickle.dumps(actions))


class MockPolicyServer:
    """Background gRPC server implementing LeRobot AsyncInference."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        action_dim: int = 6,
        actions_per_chunk: int = 10,
        allow_remote_pickle: bool = False,
    ) -> None:
        require_safe_pickle_endpoint(host, allow_remote_pickle=allow_remote_pickle)
        self.host = host
        self.port = int(port)
        self._server: Optional[grpc.Server] = None
        self._servicer = _MockAsyncInferenceServicer(
            action_dim=action_dim, actions_per_chunk=actions_per_chunk
        )
        self.bound_port: Optional[int] = None

    @property
    def address(self) -> str:
        if self.bound_port is None:
            raise RuntimeError("MockPolicyServer not started")
        return f"{self.host}:{self.bound_port}"

    def start(self) -> str:
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=4),
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(self._servicer, self._server)
        bound = self._server.add_insecure_port(f"{self.host}:{self.port}")
        if bound == 0:
            raise RuntimeError(f"Failed to bind mock policy server on {self.host}:{self.port}")
        self.bound_port = int(bound)
        self._server.start()
        logger.info("Mock policy server listening on %s", self.address)
        return self.address

    def stop(self, grace: float = 1.0) -> None:
        if self._server is not None:
            self._server.stop(grace)
            self._server = None
            self.bound_port = None
