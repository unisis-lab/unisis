"""Typed tensor encoding, protocol limits, and lazy optional gRPC bindings."""

from pathlib import Path

import numpy as np

from ...errors import WorkflowError, require

MAX_MESSAGE = 16 * 1024 * 1024
INIT_TIMEOUT = 600
ACT_TIMEOUT = 120
REQUEST_TIMEOUT = 30
PROTOCOL = "unisis.policy.v1/synchronous"


def _rpc():
    grpc = require("grpc", "rpc")
    require("google.protobuf", "rpc")
    from ..proto import policy_pb2, policy_pb2_grpc

    return grpc, policy_pb2, policy_pb2_grpc


def _options():
    return [
        ("grpc.max_receive_message_length", MAX_MESSAGE),
        ("grpc.max_send_message_length", MAX_MESSAGE),
        ("grpc.enable_retries", 0),
    ]


def _tensor(name, value, pb):
    value = np.asarray(value)
    if value.dtype.kind not in "biuf" or value.nbytes > MAX_MESSAGE or value.ndim > 8:
        raise WorkflowError(
            "invalid_tensor", "RPC tensors must be bounded numeric arrays"
        )
    value = np.ascontiguousarray(value)
    return pb.Tensor(
        name=name, dtype=value.dtype.str, shape=value.shape, data=value.tobytes()
    )


def _array(tensor):
    try:
        dtype = np.dtype(tensor.dtype)
        if dtype.kind not in "biuf" or len(tensor.shape) > 8:
            raise ValueError("Unsupported dtype or rank")
        count = 1
        for size in tensor.shape:
            count *= size
            if count * dtype.itemsize > MAX_MESSAGE:
                raise ValueError("Tensor exceeds 16 MiB")
        if len(tensor.data) != count * dtype.itemsize:
            raise ValueError("Tensor byte count differs from shape")
        return np.frombuffer(tensor.data, dtype=dtype).reshape(tensor.shape).copy()
    except (TypeError, ValueError) as exc:
        raise WorkflowError("invalid_tensor", str(exc)) from exc


def _bounded(message):
    if message.ByteSize() > MAX_MESSAGE:
        raise WorkflowError("rpc_message_too_large", "RPC message exceeds 16 MiB")
    return message


def _endpoint(value):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise WorkflowError(
            "invalid_endpoint", "Supply a unix:/absolute/path or host:port endpoint"
        )
    if value.startswith("unix:"):
        if not Path(value[5:]).is_absolute():
            raise WorkflowError(
                "invalid_endpoint", "Unix socket paths must be absolute"
            )
    elif ":" not in value:
        raise WorkflowError("invalid_endpoint", "TCP endpoints require host:port")
    return value
