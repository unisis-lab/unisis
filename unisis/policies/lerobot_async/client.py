"""Legacy LeRobot 0.6.1 gRPC client; run in profiles/lerobot-async."""

from __future__ import annotations

import logging
import pickle
import threading
import time
from collections import deque
from dataclasses import dataclass, field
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
    allow_remote_pickle: bool = False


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

        from .runtime import require_legacy_runtime, require_safe_pickle_endpoint

        require_safe_pickle_endpoint(
            config.server_address,
            allow_remote_pickle=config.allow_remote_pickle,
        )
        require_legacy_runtime()
        import grpc
        from lerobot.async_inference.helpers import RemotePolicyConfig
        from lerobot.transport import services_pb2_grpc
        from lerobot.transport.utils import grpc_channel_options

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
        self._action_queue: deque = deque()
        self._action_ready = threading.Condition()
        self._latest_action = -1
        # Optional upper bound on accepted action timesteps after an episode reset.
        self._reject_above: Optional[int] = None
        self._action_chunk_size = -1
        self._chunk_size_threshold = float(config.chunk_size_threshold)
        self._must_go = threading.Event()
        self._must_go.set()
        self._receiver_thread: Optional[threading.Thread] = None
        self._receiver_error: Exception | None = None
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

    def _check_receiver(self) -> None:
        if self._receiver_error is not None:
            raise RuntimeError("Policy action receiver failed") from self._receiver_error

    def start(self) -> bool:
        """Handshake + send policy instructions. Returns False on gRPC failure."""
        self._check_receiver()
        import grpc
        from lerobot.transport import services_pb2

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
        self._check_receiver()
        if not self._started or not self.running:
            raise RuntimeError("Call start() successfully before start_action_receiver()")
        if self._receiver_thread is not None and self._receiver_thread.is_alive():
            return
        self._receiver_thread = threading.Thread(
            target=self._receive_actions_loop, name="lerobot-async-actions", daemon=True
        )
        self._receiver_thread.start()

    def stop(self) -> None:
        with self._action_ready:
            self._shutdown.set()
            self._action_ready.notify_all()
        try:
            self._channel.close()
        finally:
            if self._receiver_thread is not None:
                self._receiver_thread.join(timeout=2.0)
                self._receiver_thread = None
            self._started = False

    def begin_new_episode(self) -> None:
        """Reset action queue and re-arm timestep bounds for a new episode."""
        with self._action_ready:
            self._latest_action = -1
            self._reject_above = max(0, int(self.config.actions_per_chunk) - 1)
            self._action_queue.clear()
            self._action_ready.notify_all()

    def allow_actions_through(self, timestep: int) -> None:
        """Advance the episode upper bound on accepted future action timesteps."""
        with self._action_ready:
            if self._reject_above is None:
                return
            self._reject_above = max(int(self._reject_above), int(timestep))

    def actions_available(self) -> bool:
        with self._action_ready:
            self._check_receiver()
            return bool(self._action_queue)

    def queue_size(self) -> int:
        with self._action_ready:
            self._check_receiver()
            return len(self._action_queue)

    def received_chunk_size(self) -> int:
        with self._action_ready:
            return int(self._action_chunk_size)

    def ready_to_send_observation(self) -> bool:
        with self._action_ready:
            self._check_receiver()
            return (
                self._action_chunk_size <= 0
                or len(self._action_queue) / self._action_chunk_size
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
        self._check_receiver()
        if not self.running:
            raise RuntimeError("Client not running; call start() first")

        import grpc
        from lerobot.async_inference.helpers import TimedObservation
        from lerobot.transport import services_pb2
        from lerobot.transport.utils import send_bytes_in_chunks

        obs_dict = dict(raw_observation)
        if task is not None:
            obs_dict["task"] = str(task)

        with self._action_ready:
            latest = self._latest_action
            empty = not self._action_queue
        ts = int(timestep) if timestep is not None else max(latest, 0)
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
            self.allow_actions_through(ts + int(self.config.actions_per_chunk) - 1)
            return True
        except grpc.RpcError as exc:
            logger.error("SendObservations failed: %s", exc)
            return False

    def get_action(
        self, *, block: bool = False, timeout: float = 0.0
    ) -> Optional[np.ndarray]:
        """Pop next action as float32 vector (SO101: length 6), or None."""
        import torch
        from lerobot.async_inference.helpers import TimedAction

        with self._action_ready:
            if block:
                self._action_ready.wait_for(
                    lambda: self._action_queue or not self.running,
                    timeout=None if timeout <= 0 else timeout,
                )
            self._check_receiver()
            if not self._action_queue:
                return None
            timed = self._action_queue.popleft()
            assert isinstance(timed, TimedAction)
            self._latest_action = int(timed.get_timestep())

        action = timed.get_action()
        if isinstance(action, torch.Tensor):
            if action.device.type != "cpu":
                action = action.detach().to("cpu")
            vec = action.float().reshape(-1).numpy()
        else:
            vec = np.asarray(action, dtype=np.float32).reshape(-1)
        return np.asarray(vec, dtype=np.float32)

    def _receive_actions_loop(self) -> None:
        import grpc
        from lerobot.transport import services_pb2

        while self.running:
            try:
                chunk = self._stub.GetActions(services_pb2.Empty())
                if len(chunk.data) == 0:
                    time.sleep(0.001)
                    continue
                timed_actions = pickle.loads(chunk.data)  # nosec
                from lerobot.async_inference.helpers import TimedAction

                if not isinstance(timed_actions, list) or any(
                    not isinstance(action, TimedAction) for action in timed_actions
                ):
                    raise ValueError("Policy response must be a list of TimedAction objects")
                if not timed_actions:
                    continue

                client_device = self.config.client_device
                if client_device != "cpu":
                    for timed_action in timed_actions:
                        tensor = timed_action.get_action()
                        if tensor.device.type != client_device:
                            timed_action.action = tensor.to(client_device)

                self._aggregate_action_queues(timed_actions)
                self._must_go.set()
            except grpc.RpcError as exc:
                if self.running:
                    logger.error("GetActions error: %s", exc)
                time.sleep(0.05)
            except Exception as exc:
                with self._action_ready:
                    if self.running:
                        self._receiver_error = exc
                        self._shutdown.set()
                        self._started = False
                        self._action_queue.clear()
                        self._action_ready.notify_all()
                return

    def _aggregate_action_queues(self, incoming_actions: List[Any]) -> None:
        from lerobot.async_inference.helpers import TimedAction

        with self._action_ready:
            latest = int(self._latest_action)
            reject_above = self._reject_above

            def _keep(ts: int) -> bool:
                if ts <= latest:
                    return False
                if reject_above is not None and ts > int(reject_above):
                    return False
                return True

            # Preserve unconsumed queued steps even when a later chunk starts at a higher timestep.
            merged: Dict[int, Any] = {}
            for a in self._action_queue:
                ts = int(a.get_timestep())
                if _keep(ts):
                    merged[ts] = a

            for new_action in incoming_actions:
                ts = int(new_action.get_timestep())
                if not _keep(ts):
                    continue
                if ts not in merged:
                    merged[ts] = new_action
                    continue
                merged[ts] = TimedAction(
                    timestamp=new_action.get_timestamp(),
                    timestep=ts,
                    action=self._aggregate_fn(
                        merged[ts].get_action(), new_action.get_action()
                    ),
                )

            self._action_queue.clear()
            for ts in sorted(merged):
                self._action_queue.append(merged[ts])
            self._action_chunk_size = max(self._action_chunk_size, len(incoming_actions))
            self._action_ready.notify_all()
