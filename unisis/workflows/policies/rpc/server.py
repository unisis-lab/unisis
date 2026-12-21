"""Policy-only gRPC service; Reset clears policy state, never simulator state."""

import argparse
import contextlib
import json
import math
import os
import sys
import threading
import uuid
from concurrent import futures
from pathlib import Path

import numpy as np

from ...errors import WorkflowError, at_stage
from ...observations import policy_observation
from ...runs import versions
from ...runtimes import runtime_metadata
from .codec import PROTOCOL, _array, _bounded, _endpoint, _options, _rpc, _tensor


class PolicyService:
    """One initialized client per server lifetime; every operation serialized under one lock."""

    def __init__(self, factory=None):
        self.grpc, self.pb, _ = _rpc()
        self.factory = factory
        self.lock = threading.Lock()
        self.policy = None
        self.contract = None
        self.session_id = None
        self.episode_id = None
        self.step = 0
        self.pending = None
        self.failed = False

    def _execute(self, context, operation):
        with self.lock:
            if not context.is_active():
                context.abort(self.grpc.StatusCode.CANCELLED, "RPC deadline elapsed")
            try:
                result = operation()
                if not context.is_active():
                    self.failed = True
                    self.close()
                    raise WorkflowError(
                        "policy_deadline_exceeded", "Operation completed after deadline"
                    )
                return result
            except Exception as exc:
                error = at_stage(exc, f"policy.rpc.{operation.__name__}").as_dict()
                context.abort(
                    self.grpc.StatusCode.FAILED_PRECONDITION, json.dumps(error)
                )

    def _session(self, request, *, episode=False):
        if (
            self.policy is None
            or not self.session_id
            or request.session_id != self.session_id
        ):
            raise WorkflowError(
                "invalid_session", "Policy session is absent or does not match"
            )
        if self.failed:
            raise WorkflowError(
                "policy_session_failed", "Restart the server after a failed inference"
            )
        if episode and (
            not self.episode_id
            or request.episode_id != self.episode_id
            or request.timestep != self.step
        ):
            raise WorkflowError(
                "stale_policy_request", "Observation episode or timestep does not match"
            )

    def Ready(self, request, context):
        return self.pb.ReadyReply(protocol=PROTOCOL)

    def SendPolicyInstructions(self, request, context):
        def initialize():
            if self.session_id is not None:
                raise WorkflowError(
                    "already_initialized",
                    "Each policy server accepts one initialization",
                )
            from ...tasks.base import TaskContract
            from .. import load_policy
            from ..config import PolicySpec

            spec = PolicySpec.model_validate_json(request.spec_json)
            if spec.runtime is not None or spec.endpoint is not None:
                raise WorkflowError(
                    "invalid_config", "Nested policy transports are not allowed"
                )
            contract = TaskContract.model_validate_json(request.task_contract_json)
            policy = (self.factory or load_policy)(spec, contract)
            self.contract = contract
            self.policy = policy
            self.session_id = str(uuid.uuid4())
            return self._metadata()

        return self._execute(context, initialize)

    def _metadata(self):
        return _bounded(
            self.pb.PolicyMetadata(
                session_id=self.session_id,
                metadata_json=json.dumps(
                    {
                        **self.policy.metadata(),
                        "service_runtime": runtime_metadata(),
                        "service_versions": versions(),
                    },
                    allow_nan=False,
                ),
            )
        )

    def Reset(self, request, context):
        def reset():
            self._session(request)
            if (
                not request.episode_id
                or request.episode_id == self.episode_id
                or request.seed > 2**32 - 1
            ):
                raise WorkflowError(
                    "invalid_reset", "A new episode ID and uint32 seed are required"
                )
            self.policy.reset(seed=request.seed)
            self.episode_id, self.step, self.pending = request.episode_id, 0, None
            return self.pb.Ack(
                session_id=self.session_id, episode_id=self.episode_id, timestep=0
            )

        return self._execute(context, reset)

    def SendObservations(self, request, context):
        def receive():
            self._session(request, episode=True)
            if self.pending is not None or not math.isfinite(request.timestamp):
                raise WorkflowError(
                    "invalid_observation",
                    "Observation already pending or timestamp invalid",
                )
            observation = dict(request.text)
            for tensor in request.tensors:
                if tensor.name in observation:
                    raise WorkflowError(
                        "invalid_observation", "Duplicate observation feature"
                    )
                observation[tensor.name] = _array(tensor)
            allowed = {"observation.state", "task", *self.contract.cameras}
            if set(observation) - allowed:
                raise WorkflowError(
                    "invalid_observation",
                    "Only declared robot observations are allowed",
                )
            self.pending = (
                policy_observation(observation, self.contract),
                request.timestamp,
            )
            return self.pb.Ack(
                session_id=self.session_id,
                episode_id=self.episode_id,
                timestep=self.step,
            )

        return self._execute(context, receive)

    def GetActions(self, request, context):
        def infer():
            self._session(request, episode=True)
            if self.pending is None:
                raise WorkflowError(
                    "missing_observation",
                    "Submit an observation before requesting actions",
                )
            observation, timestamp = self.pending
            self.pending = None
            try:
                action = np.asarray(self.policy.act(observation))
                if (
                    action.shape != (len(self.contract.action_names),)
                    or not np.isfinite(action).all()
                ):
                    raise WorkflowError(
                        "invalid_action", "Policy returned an invalid action"
                    )
                if not context.is_active():
                    raise WorkflowError(
                        "policy_deadline_exceeded",
                        "Inference completed after its deadline",
                    )
                reply = self.pb.ActionSequence(
                    session_id=self.session_id,
                    episode_id=self.episode_id,
                    actions=[
                        self.pb.TimedAction(
                            timestep=self.step,
                            observation_timestamp=timestamp,
                            action=_tensor("action", action, self.pb),
                        )
                    ],
                )
                _bounded(reply)
            except BaseException:
                self.failed = True
                self.close()
                raise
            self.step += 1
            return reply

        return self._execute(context, infer)

    def Metadata(self, request, context):
        def metadata():
            self._session(request)
            return self._metadata()

        return self._execute(context, metadata)

    def Close(self, request, context):
        def close():
            # A failed session must still be closable by its owner.
            if not self.session_id or request.session_id != self.session_id:
                raise WorkflowError("invalid_session", "Session does not match")
            self.close()
            return self.pb.Ack(session_id=self.session_id)

        return self._execute(context, close)

    def close(self):
        policy, self.policy, self.pending = self.policy, None, None
        if policy is not None:
            policy.close()


def serve(endpoint, *, factory=None, watch_stdin=False):
    grpc, _, bindings = _rpc()
    endpoint = _endpoint(endpoint)
    service = PolicyService(factory=factory)
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=2),
        options=_options(),
        maximum_concurrent_rpcs=2,
    )
    bindings.add_PolicyServiceServicer_to_server(service, server)
    if not server.add_insecure_port(endpoint):
        raise WorkflowError("rpc_bind_failed", f"Cannot listen on {endpoint}")
    server.start()
    if watch_stdin:

        def owner_watch():
            # This pipe carries no RPC messages. Its writer belongs only to the launcher.
            while os.read(sys.stdin.fileno(), 1):
                pass
            server.stop(grace=0)
            if endpoint.startswith("unix:"):
                socket = Path(endpoint[5:])
                with contextlib.suppress(OSError):
                    socket.unlink()
                if socket.parent.name.startswith("unisis-"):
                    with contextlib.suppress(OSError):
                        socket.parent.rmdir()
            # Inference can be blocked in native GPU code; interpreter shutdown could wait
            # indefinitely for its executor. Process exit releases those resources as well.
            os._exit(0)

        threading.Thread(
            target=owner_watch, name="policy-owner-lifetime", daemon=True
        ).start()
    try:
        server.wait_for_termination()
    finally:
        server.stop(grace=0).wait()
        service.close()


def main():
    parser = argparse.ArgumentParser(
        description="Policy-only gRPC service; trusted network or SSH tunnel required"
    )
    parser.add_argument("--listen", default="127.0.0.1:50051")
    parser.add_argument(
        "--watch-stdin",
        action="store_true",
        help="Exit when managed launcher stdin closes",
    )
    arguments = parser.parse_args()
    serve(arguments.listen, watch_stdin=arguments.watch_stdin)


if __name__ == "__main__":
    main()
