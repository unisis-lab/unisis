"""gRPC client compatible with ``lerobot.async_inference.policy_server`` (no robot hardware)."""

from __future__ import annotations

import logging
import pickle
import threading
import time
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AsyncPolicyClientConfig:
    """Config for connecting to a LeRobot async policy server."""

    server_address: str
    policy_type: str = "smolvla"
    pretrained_name_or_path: str = ""
    actions_per_chunk: int = 50
    policy_device: str = "cuda"
    client_device: str = "cpu"
    fps: int = 30
    chunk_size_threshold: float = 0.5
    # Dataset-style features (same object robot_client sends via RemotePolicyConfig).
    lerobot_features: Optional[Dict[str, Dict[str, Any]]] = None
    camera_keys: Sequence[str] = field(default_factory=lambda: ("top", "wrist"))
    image_height: int = 480
    image_width: int = 640
    aggregate: str = "latest_only"  # latest_only | weighted_average | average


class AsyncPolicyClient:
    """Talk to LeRobot ``AsyncInference`` without binding a physical ``Robot``.

    Typical loop::

        client = AsyncPolicyClient(cfg)
        assert client.start()
        client.start_action_receiver()
        while running:
            raw = pack_so101_raw_observation(state=..., images=..., task=task)
            client.offer_observation(raw, task=task)
            action = client.get_action(block=False)
            if action is not None:
                apply(action)
        client.stop()
    """

    def __init__(self, config: AsyncPolicyClientConfig) -> None:
        self.config = config
        if not config.server_address:
            raise ValueError("server_address is required (host:port)")
        if not config.pretrained_name_or_path:
            raise ValueError("pretrained_name_or_path is required (loaded on the server)")

        from lerobot.async_inference.helpers import RemotePolicyConfig
        from lerobot.transport import services_pb2_grpc
        from lerobot.transport.utils import grpc_channel_options
        import grpc

        from .features import build_so101_vla_lerobot_features

        features = config.lerobot_features
        if features is None:
            features = build_so101_vla_lerobot_features(
                camera_keys=config.camera_keys,
                image_height=config.image_height,
                image_width=config.image_width,
            )
        self.lerobot_features = features

        self.policy_config = RemotePolicyConfig(
            config.policy_type,
            config.pretrained_name_or_path,
            features,  # type: ignore[arg-type]  # official client also passes dataset dicts
            int(config.actions_per_chunk),
            config.policy_device,
        )

        env_dt = 1.0 / max(float(config.fps), 1e-6)
        self._channel = grpc.insecure_channel(
            config.server_address,
            grpc_channel_options(initial_backoff=f"{env_dt:.4f}s"),
        )
        self._stub = services_pb2_grpc.AsyncInferenceStub(self._channel)

        self._shutdown = threading.Event()
        self._shutdown.set()
        self._action_queue: Queue = Queue()
        self._action_queue_lock = threading.Lock()
        self._latest_action = -1
        self._latest_action_lock = threading.Lock()
        self._action_chunk_size = -1
        self._chunk_size_threshold = float(config.chunk_size_threshold)
        self._must_go = threading.Event()
        self._must_go.set()
        self._receiver_thread: Optional[threading.Thread] = None
        self._aggregate_fn = self._resolve_aggregate(config.aggregate)
        self._started = False

    @staticmethod
    def _resolve_aggregate(
        name: str,
    ) -> Callable[[Any, Any], Any]:
        from lerobot.async_inference.configs import get_aggregate_function

        return get_aggregate_function(name)

    @property
    def running(self) -> bool:
        return not self._shutdown.is_set()

    def start(self) -> bool:
        """Handshake + send policy instructions. Returns False on gRPC failure."""
        from lerobot.transport import services_pb2
        import grpc

        try:
            self._stub.Ready(services_pb2.Empty())
            setup = services_pb2.PolicySetup(data=pickle.dumps(self.policy_config))
            self._stub.SendPolicyInstructions(setup)
            self._shutdown.clear()
            self._started = True
            logger.info(
                "Connected to policy server %s (%s @ %s)",
                self.config.server_address,
                self.config.policy_type,
                self.config.pretrained_name_or_path,
            )
            return True
        except grpc.RpcError as exc:
            logger.error("Failed to start AsyncPolicyClient: %s", exc)
            return False

    def start_action_receiver(self) -> None:
        if not self._started or not self.running:
            raise RuntimeError("Call start() successfully before start_action_receiver()")
        if self._receiver_thread is not None and self._receiver_thread.is_alive():
            return
        self._receiver_thread = threading.Thread(
            target=self._receive_actions_loop, name="lerobot-async-actions", daemon=True
        )
        self._receiver_thread.start()

    def stop(self) -> None:
        self._shutdown.set()
        if self._receiver_thread is not None:
            self._receiver_thread.join(timeout=2.0)
            self._receiver_thread = None
        try:
            self._channel.close()
        except Exception:
            pass
        self._started = False

    def actions_available(self) -> bool:
        with self._action_queue_lock:
            return not self._action_queue.empty()

    def queue_size(self) -> int:
        with self._action_queue_lock:
            return int(self._action_queue.qsize())

    def ready_to_send_observation(self) -> bool:
        with self._action_queue_lock:
            if self._action_chunk_size <= 0:
                return True
            return (
                self._action_queue.qsize() / float(self._action_chunk_size)
                <= self._chunk_size_threshold
            )

    def offer_observation(
        self,
        raw_observation: Mapping[str, Any],
        *,
        task: Optional[str] = None,
        timestep: Optional[int] = None,
        must_go: Optional[bool] = None,
    ) -> bool:
        """Send one raw observation (hardware-style dict) to the policy server."""
        if not self.running:
            raise RuntimeError("Client not running; call start() first")

        from lerobot.async_inference.helpers import TimedObservation
        from lerobot.transport import services_pb2
        from lerobot.transport.utils import send_bytes_in_chunks
        import grpc

        obs_dict = dict(raw_observation)
        if task is not None:
            obs_dict["task"] = str(task)

        with self._latest_action_lock:
            latest = int(self._latest_action)
        ts = int(timestep) if timestep is not None else max(latest, 0)

        with self._action_queue_lock:
            empty = self._action_queue.empty()
        go = bool(must_go) if must_go is not None else (self._must_go.is_set() and empty)

        timed = TimedObservation(
            timestamp=time.time(),
            timestep=ts,
            observation=obs_dict,
            must_go=go,
        )
        try:
            observation_bytes = pickle.dumps(timed)
            iterator = send_bytes_in_chunks(
                observation_bytes,
                services_pb2.Observation,
                log_prefix="[UNISIS] Observation",
                silent=True,
            )
            self._stub.SendObservations(iterator)
            if go:
                self._must_go.clear()
            return True
        except grpc.RpcError as exc:
            logger.error("SendObservations failed: %s", exc)
            return False

    def get_action(
        self, *, block: bool = False, timeout: float = 0.0
    ) -> Optional[np.ndarray]:
        """Pop next action as float32 vector (SO101: length 6), or None."""
        try:
            if block:
                timed = self._action_queue.get(timeout=None if timeout <= 0 else timeout)
            else:
                with self._action_queue_lock:
                    if self._action_queue.empty():
                        return None
                    timed = self._action_queue.get_nowait()
        except Empty:
            return None

        from lerobot.async_inference.helpers import TimedAction
        import torch

        assert isinstance(timed, TimedAction)
        action = timed.get_action()
        if isinstance(action, torch.Tensor):
            if action.device.type != "cpu":
                action = action.detach().to("cpu")
            vec = action.float().reshape(-1).numpy()
        else:
            vec = np.asarray(action, dtype=np.float32).reshape(-1)
        with self._latest_action_lock:
            self._latest_action = int(timed.get_timestep())
        return np.asarray(vec, dtype=np.float32)

    def _receive_actions_loop(self) -> None:
        from lerobot.transport import services_pb2
        import grpc

        while self.running:
            try:
                chunk = self._stub.GetActions(services_pb2.Empty())
                if len(chunk.data) == 0:
                    time.sleep(0.001)
                    continue
                timed_actions = pickle.loads(chunk.data)  # nosec
                if not timed_actions:
                    continue

                client_device = self.config.client_device
                if client_device != "cpu":
                    for timed_action in timed_actions:
                        tensor = timed_action.get_action()
                        if tensor.device.type != client_device:
                            timed_action.action = tensor.to(client_device)

                self._action_chunk_size = max(self._action_chunk_size, len(timed_actions))
                self._aggregate_action_queues(timed_actions)
                self._must_go.set()
            except grpc.RpcError as exc:
                if self.running:
                    logger.error("GetActions error: %s", exc)
                time.sleep(0.05)

    def _aggregate_action_queues(self, incoming_actions: List[Any]) -> None:
        from lerobot.async_inference.helpers import TimedAction

        future: Queue = Queue()
        with self._action_queue_lock:
            internal = list(self._action_queue.queue)

        current = {a.get_timestep(): a.get_action() for a in internal}
        with self._latest_action_lock:
            latest = int(self._latest_action)

        for new_action in incoming_actions:
            ts = int(new_action.get_timestep())
            if ts <= latest:
                continue
            if ts not in current:
                future.put(new_action)
                continue
            future.put(
                TimedAction(
                    timestamp=new_action.get_timestamp(),
                    timestep=ts,
                    action=self._aggregate_fn(current[ts], new_action.get_action()),
                )
            )

        with self._action_queue_lock:
            self._action_queue = future
