"""
Client for Unisis's JSON policy gRPC service (unisis.json_policy).

Simulation (Robot) sends observations and receives actions from a remote Policy server.
Observation/Action payload inside gRPC bytes is JSON by default for interoperability.
"""

import json
from typing import Any, Callable, Dict, List, Optional

import grpc

from unisis.policies.json_rpc import services_pb2, services_pb2_grpc
from unisis.policies.json_rpc.options import GRPC_OPTIONS

# TransferState: use TRANSFER_END for single-message observation
TRANSFER_END = services_pb2.TRANSFER_END


def _default_serialize_obs(obs: Dict[str, Any]) -> bytes:
    """Serialize observation dict to bytes (JSON). LeRobot server may expect same format."""
    return json.dumps(
        obs, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
    ).encode("utf-8")


def _default_deserialize_action(data: bytes) -> List[float]:
    """Deserialize action from bytes (JSON list of floats)."""
    if not data:
        return []
    return json.loads(data.decode("utf-8"))


class RemotePolicyClient:
    """
    Client for the Unisis JSON service, not LeRobot's pickle-based async server.

    Usage:
        client = RemotePolicyClient("localhost", 50051)
        client.ready()  # optional health check
        action = client.get_action(obs)
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 50051,
        *,
        target: Optional[str] = None,
        serialize_obs: Optional[Callable[[Dict[str, Any]], bytes]] = None,
        deserialize_action: Optional[Callable[[bytes], List[float]]] = None,
    ):
        """
        Args:
            host: Policy server host.
            port: Policy server port.
            target: Override connection target (e.g. "localhost:50051"). If set, host/port ignored.
            serialize_obs: obs dict -> bytes. Default: JSON.
            deserialize_action: response bytes -> list of floats. Default: JSON list.
        """
        self._target = target or f"{host}:{port}"
        self._channel = grpc.insecure_channel(self._target, options=GRPC_OPTIONS)
        self._stub = services_pb2_grpc.AsyncInferenceStub(self._channel)
        self._serialize_obs = serialize_obs or _default_serialize_obs
        self._deserialize_action = deserialize_action or _default_deserialize_action

    def ready(self, timeout: float = 5.0) -> bool:
        """Check if the Policy server is ready."""
        try:
            self._stub.Ready(services_pb2.Empty(), timeout=timeout)
            return True
        except grpc.RpcError:
            return False

    def send_observations(self, obs: Dict[str, Any]) -> None:
        """
        Send a single observation to the server (stream of one message with TRANSFER_END).

        The JSON service accepts a stream; this client sends one Observation per step.
        """

        def _obs_stream():
            data = self._serialize_obs(obs)
            yield services_pb2.Observation(transfer_state=TRANSFER_END, data=data)

        self._stub.SendObservations(_obs_stream())

    def get_action(self, obs: Dict[str, Any]) -> List[float]:
        """
        Send observation and get action from remote Policy (SendObservations then GetActions).

        Sends the current observation, then calls GetActions. The server is expected
        to use the latest observation to compute and return the action.
        """
        self.send_observations(obs)
        response = self._stub.GetActions(services_pb2.Empty())
        return self._deserialize_action(response.data)

    def send_policy_instructions(self, setup_data: bytes) -> None:
        """Send policy setup/config to the remote server (e.g. model path, config)."""
        self._stub.SendPolicyInstructions(services_pb2.PolicySetup(data=setup_data))

    def close(self) -> None:
        """Close the gRPC channel."""
        self._channel.close()

    def __enter__(self) -> "RemotePolicyClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
