"""
Unisis JSON policy gRPC server for RemotePolicyClient (unisis.json_policy).
This wire protocol is separate from LeRobot's pickle-based async inference service.

Usage:
  - This module implements AsyncInferenceServicer: receive observation stream, return action.
  - Start the server with run_async_inference_server(policy, obs_to_batch, port).
  - Unisis uses RemotePolicyClient(host, port).get_action(obs) to get actions.

Observation/Action format matches RemotePolicyClient: obs is a JSON-serialized dict,
Actions.data is a JSON-serialized list of floats. obs_to_batch converts the obs dict
into the batch (dict of tensors) expected by the LeRobot policy.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

import grpc

from unisis.policies.json_rpc import services_pb2, services_pb2_grpc
from unisis.policies.json_rpc.options import GRPC_OPTIONS
from unisis.policies.output import policy_action

TRANSFER_END = services_pb2.TRANSFER_END

logger = logging.getLogger(__name__)


def _default_deserialize_obs(data: bytes) -> Dict[str, Any]:
    """Deserialize observation bytes from gRPC to obs dict (JSON)."""
    if not data:
        return {}
    return json.loads(data.decode("utf-8"))


def _default_serialize_action(action: List[float]) -> bytes:
    """Serialize action (list of float) to gRPC Actions.data (JSON bytes)."""
    return json.dumps(action, allow_nan=False).encode("utf-8")


class LeRobotAsyncInferenceServicer(services_pb2_grpc.AsyncInferenceServicer):
    """
    Implements AsyncInference: run LeRobot policy on the latest observation and return action.

    - SendObservations(stream): consume observation stream, keep the last message as current obs.
    - GetActions(Empty): run current obs through obs_to_batch -> policy -> return action.
    - SendPolicyInstructions(PolicySetup): optional, for policy config (e.g. model path).
    - Ready(Empty): health check.
    """

    def __init__(
        self,
        policy: Any,
        obs_to_batch: Callable[[Dict[str, Any]], Dict[str, Any]],
        *,
        deserialize_obs: Optional[Callable[[bytes], Dict[str, Any]]] = None,
        serialize_action: Optional[Callable[[List[float]], bytes]] = None,
        postprocess_action: Optional[Callable[[Any], Any]] = None,
    ):
        """
        Args:
            policy: LeRobot policy with select_action(batch) or forward(batch).
            obs_to_batch: obs dict (from JSON) -> batch (dict of tensors) for the policy.
            deserialize_obs: observation bytes -> obs dict, default JSON.
            serialize_action: action (list of float) -> bytes, default JSON.
            postprocess_action: Optional checkpoint postprocessor, applied before serialization.
        """
        self._policy = policy
        self._obs_to_batch = obs_to_batch
        self._deserialize_obs = deserialize_obs or _default_deserialize_obs
        self._serialize_action = serialize_action or _default_serialize_action
        self._postprocess_action = postprocess_action
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._latest_obs: Dict[str, Any] = {}
        self._policy_setup_data: Optional[bytes] = None

    def _log_obs_summary(self, obs: Dict[str, Any]) -> None:
        """Log a brief summary of received observation for debugging."""
        if not obs:
            logger.info("[SendObservations] Received empty observation")
            return
        keys = list(obs.keys())
        parts = [f"keys={keys}"]
        if "observation" in obs and isinstance(obs["observation"], dict):
            o = obs["observation"]
            if "state" in o:
                s = o["state"]
                n = len(s) if hasattr(s, "__len__") else "?"
                parts.append(f"state_len={n}")
                if hasattr(s, "__len__") and len(s) <= 16:
                    parts.append(f"state={s}")
            if "images" in o and isinstance(o["images"], dict):
                img_keys = list(o["images"].keys())
                parts.append(f"images={img_keys}")
        if "language_instruction" in obs:
            parts.append(f"instruction={(obs['language_instruction'] or '')[:80]!r}")
        elif "instruction" in obs:
            parts.append(f"instruction={(obs.get('instruction') or '')[:80]!r}")
        logger.info(
            "[SendObservations] Received observation: %s",
            ", ".join(str(p) for p in parts),
        )

    def SendObservations(self, request_iterator, context):
        """Consume observation stream and keep the last message (TRANSFER_END) as current obs."""
        last_data = b""
        for obs_msg in request_iterator:
            last_data = obs_msg.data
            if obs_msg.transfer_state == TRANSFER_END:
                break
        with self._lock:
            if last_data:
                self._latest_obs = self._deserialize_obs(last_data)
                self._log_obs_summary(self._latest_obs)
        return services_pb2.Empty()

    def GetActions(self, request, context):
        """Run inference on current obs and return Actions."""
        with self._lock:
            obs = self._latest_obs.copy()
        try:
            with self._inference_lock:
                batch = self._obs_to_batch(obs)
                if hasattr(self._policy, "select_action"):
                    action_out = policy_action(self._policy.select_action(batch))
                else:
                    action_out = policy_action(self._policy.forward(batch))
                if action_out is None:
                    context.set_code(grpc.StatusCode.INTERNAL)
                    context.set_details("Policy returned no action")
                    return services_pb2.Actions()
                if self._postprocess_action is not None:
                    action_out = self._postprocess_action(action_out)
            # Convert to list[float]
            if hasattr(action_out, "detach"):
                action_out = action_out.detach()
            if hasattr(action_out, "cpu"):
                action_out = action_out.cpu()
            if hasattr(action_out, "numpy"):
                action_list = action_out.numpy().flatten().tolist()
            elif hasattr(action_out, "tolist"):
                action_list = action_out.flatten().tolist()
            else:
                action_list = list(action_out)
            data = self._serialize_action(action_list)
            # Log: returned action
            action_preview = action_list[:8] if len(action_list) >= 8 else action_list
            if len(action_list) > 8:
                action_preview_str = (
                    f"{action_preview} ... (total {len(action_list)} dims)"
                )
            else:
                action_preview_str = f"{action_preview} (total {len(action_list)} dims)"
            logger.info("[GetActions] Returned action: %s", action_preview_str)
            return services_pb2.Actions(data=data)
        except Exception as e:
            logger.exception("GetActions failed: %s", e)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return services_pb2.Actions()

    def SendPolicyInstructions(self, request, context):
        """Store policy config (e.g. model path); implementation may support hot-reload."""
        with self._lock:
            self._policy_setup_data = request.data if request.data else None
        return services_pb2.Empty()

    def Ready(self, request, context):
        """Health check."""
        return services_pb2.Empty()


def run_async_inference_server(
    policy: Any,
    obs_to_batch: Callable[[Dict[str, Any]], Dict[str, Any]],
    port: int = 50051,
    host: str = "127.0.0.1",
    **servicer_kw: Any,
) -> grpc.Server:
    """
    Start AsyncInference gRPC server with the given LeRobot policy and obs_to_batch.

    Args:
        policy: LeRobot policy instance (e.g. SmolVLAPolicy).
        obs_to_batch: obs dict -> batch dict.
        port: Listen port.
        host: Bind address.
        **servicer_kw: Extra arguments passed to LeRobotAsyncInferenceServicer.

    Returns:
        Started grpc.Server; call server.wait_for_termination() to block.
    """
    servicer = LeRobotAsyncInferenceServicer(
        policy=policy,
        obs_to_batch=obs_to_batch,
        **servicer_kw,
    )
    thread_pool = ThreadPoolExecutor(max_workers=10)
    server = grpc.server(thread_pool, options=GRPC_OPTIONS)
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(servicer, server)
    listen_addr = f"{host}:{port}"
    server.add_insecure_port(listen_addr)
    server.start()
    logger.info("LeRobot AsyncInference server listening on %s", listen_addr)
    return server
