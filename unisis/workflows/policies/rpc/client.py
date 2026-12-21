"""One sequential policy session over an existing gRPC endpoint."""

import json
import time
import uuid

import numpy as np

from ...errors import RunCancelled, WorkflowError
from .codec import (
    ACT_TIMEOUT,
    INIT_TIMEOUT,
    PROTOCOL,
    REQUEST_TIMEOUT,
    _array,
    _bounded,
    _endpoint,
    _options,
    _rpc,
    _tensor,
)


class RemotePolicy:
    """Single session, sequential requests, length-one action sequences; no RPC retries."""

    def __init__(
        self,
        spec,
        task_contract,
        *,
        stopping=None,
        _endpoint_override=None,
        _init_timeout=INIT_TIMEOUT,
    ):
        self.contract = task_contract
        self.channel = None
        self.session_id = None
        self.episode_id = None
        self.step = 0
        self._metadata = None
        self._stopping = stopping
        grpc, self.pb, bindings = _rpc()
        self.grpc = grpc
        endpoint = _endpoint(_endpoint_override or spec.endpoint)
        try:
            self.channel = grpc.insecure_channel(endpoint, options=_options())
            readiness = grpc.channel_ready_future(self.channel)
            deadline = time.monotonic() + _init_timeout
            while True:
                self._check_stop("Ready")
                process = getattr(self, "process", None)
                if process is not None and process.poll() is not None:
                    raise WorkflowError(
                        "policy_worker_failed",
                        f"Policy server exited with code {process.returncode}",
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise grpc.FutureTimeoutError()
                try:
                    readiness.result(timeout=min(0.1, remaining))
                    break
                except grpc.FutureTimeoutError:
                    continue
            self.stub = bindings.PolicyServiceStub(self.channel)
            ready = self._call("Ready", self.pb.Empty())
            if ready.protocol != PROTOCOL:
                raise WorkflowError(
                    "incompatible_protocol",
                    f"Unsupported policy protocol: {ready.protocol}",
                )
            spec_data = spec.model_dump(mode="json")
            spec_data.update(runtime=None, endpoint=None)
            reply = self._call(
                "SendPolicyInstructions",
                self.pb.PolicySetup(
                    spec_json=json.dumps(spec_data, allow_nan=False),
                    task_contract_json=json.dumps(
                        task_contract.model_dump(mode="json"), allow_nan=False
                    ),
                ),
                timeout=_init_timeout,
            )
            if not reply.session_id:
                raise WorkflowError(
                    "invalid_rpc_reply", "Policy server omitted session identity"
                )
            self.session_id = reply.session_id
            self._metadata = json.loads(reply.metadata_json)
            self._metadata["rpc"] = {
                "protocol": PROTOCOL,
                "transport": "uds" if endpoint.startswith("unix:") else "tcp",
                "action_sequence_length": 1,
            }
        except BaseException as exc:
            self._disconnect()
            if isinstance(exc, grpc.FutureTimeoutError):
                raise WorkflowError(
                    "policy_deadline_exceeded",
                    "Policy server did not become ready before deadline",
                    stage="policy.rpc.Ready",
                    details={"grpc_status": "DEADLINE_EXCEEDED"},
                ) from exc
            raise

    def _check_stop(self, method):
        if self._stopping is not None and self._stopping():
            raise RunCancelled(f"policy.rpc.{method}")

    def _call(self, method, request, *, timeout=REQUEST_TIMEOUT):
        pending = None
        try:
            if self.channel is None:
                raise WorkflowError(
                    "policy_worker_closed", "Policy connection is closed"
                )
            self._check_stop(method)
            # One RPC, polled for cancellation; never replay a stateful request.
            pending = getattr(self.stub, method).future(
                _bounded(request), timeout=timeout
            )
            while True:
                self._check_stop(method)
                try:
                    return pending.result(timeout=0.1)
                except self.grpc.FutureTimeoutError:
                    continue
        except self.grpc.RpcError as exc:
            self._disconnect()
            try:
                error = json.loads(exc.details())
                raise WorkflowError.from_dict(error) from exc
            except (ValueError, KeyError, TypeError):
                status = exc.code().name
                code = {
                    "DEADLINE_EXCEEDED": "policy_deadline_exceeded",
                    "UNAVAILABLE": "policy_connection_failed",
                }.get(status, "policy_worker_failed")
                raise WorkflowError(
                    code,
                    f"{status}: {exc.details()}",
                    retryable=False,
                    stage=f"policy.rpc.{method}",
                    details={"grpc_status": status},
                ) from exc
        except WorkflowError:
            self._disconnect()
            raise
        finally:
            if pending is not None and not pending.done():
                pending.cancel()

    def _disconnect(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None

    def metadata(self):
        # Runtime metadata (for example the episode's inference-noise stream)
        # changes after setup. Keep the last valid snapshot for failure reports.
        if self.channel is None or (
            self._stopping is not None and self._stopping()
        ):
            return self._metadata.copy()
        try:
            reply = self._call(
                "Metadata", self.pb.Session(session_id=self.session_id)
            )
        except RunCancelled:
            return self._metadata.copy()
        if reply.session_id != self.session_id:
            self._disconnect()
            raise WorkflowError(
                "stale_policy_reply", "Metadata does not match the active session"
            )
        try:
            metadata = json.loads(reply.metadata_json)
            if not isinstance(metadata, dict):
                raise ValueError("Metadata must be a JSON object")
        except (TypeError, ValueError) as exc:
            self._disconnect()
            raise WorkflowError(
                "invalid_rpc_reply", "Policy server returned invalid metadata"
            ) from exc
        for key in ("rpc", "worker"):
            if key in self._metadata:
                metadata[key] = self._metadata[key]
        self._metadata = metadata
        return self._metadata.copy()

    def reset(self, seed=None):
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise WorkflowError(
                "invalid_seed", "RPC episode reset requires a uint32 seed"
            )
        episode_id = str(uuid.uuid4())
        reply = self._call(
            "Reset",
            self.pb.ResetRequest(
                session_id=self.session_id, episode_id=episode_id, seed=seed
            ),
        )
        if (
            reply.session_id != self.session_id
            or reply.episode_id != episode_id
            or reply.timestep != 0
        ):
            self._disconnect()
            raise WorkflowError(
                "stale_policy_reply", "Reset acknowledgement does not match the episode"
            )
        self.episode_id, self.step = episode_id, 0

    def act(self, observation):
        if self.episode_id is None:
            raise WorkflowError(
                "reset_required", "Reset the remote policy before acting"
            )
        timestamp = time.time()
        message = self.pb.TimedObservation(
            session_id=self.session_id,
            episode_id=self.episode_id,
            timestep=self.step,
            timestamp=timestamp,
        )
        for key, value in observation.items():
            if not isinstance(key, str):
                raise WorkflowError(
                    "invalid_observation", "Observation keys must be strings"
                )
            if isinstance(value, str):
                message.text[key] = value
            elif isinstance(value, np.ndarray):
                message.tensors.append(_tensor(key, value, self.pb))
            else:
                raise WorkflowError(
                    "invalid_observation",
                    "RPC observations require ndarray or text values",
                )
        ack = self._call("SendObservations", message)
        if (ack.session_id, ack.episode_id, ack.timestep) != (
            self.session_id,
            self.episode_id,
            self.step,
        ):
            self._disconnect()
            raise WorkflowError(
                "stale_policy_reply", "Observation acknowledgement is stale"
            )
        reply = self._call(
            "GetActions",
            self.pb.ActionRequest(
                session_id=self.session_id,
                episode_id=self.episode_id,
                timestep=self.step,
            ),
            timeout=ACT_TIMEOUT,
        )
        if (
            reply.session_id != self.session_id
            or reply.episode_id != self.episode_id
            or len(reply.actions) != 1
        ):
            self._disconnect()
            raise WorkflowError(
                "stale_policy_reply",
                "Action sequence does not match the active episode",
            )
        timed = reply.actions[0]
        if timed.timestep != self.step or timed.observation_timestamp != timestamp:
            self._disconnect()
            raise WorkflowError(
                "stale_policy_reply", "Action does not match the submitted observation"
            )
        try:
            result = _array(timed.action)
        except WorkflowError:
            self._disconnect()
            raise
        if (
            result.shape != (len(self.contract.action_names),)
            or not np.isfinite(result).all()
        ):
            self._disconnect()
            raise WorkflowError("invalid_action", "Worker returned an invalid action")
        self.step += 1
        return result

    def close(self):
        try:
            if self.channel is not None and self.session_id:
                if self._stopping is None or not self._stopping():
                    self._call(
                        "Close", self.pb.Session(session_id=self.session_id), timeout=5
                    )
        except (RunCancelled, WorkflowError):
            pass
        finally:
            self._disconnect()
