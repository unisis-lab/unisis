"""The legacy gRPC protocol is isolated from LeRobot 0.7's Zenoh transport."""

import ipaddress
import os
from importlib.metadata import PackageNotFoundError, version

LEGACY_VERSION = "0.6.1"
LEGACY_COMMAND = (
    "uv run --project profiles/lerobot-async --locked python -m "
    "examples.policies.so101_purple_die_lerobot_async --smoke"
)
_ALLOW_REMOTE_PICKLE_ENV = "UNISIS_ALLOW_UNSAFE_REMOTE_PICKLE"


def is_loopback_address(address: str) -> bool:
    """Return True when ``address`` targets localhost / loopback or a UNIX socket."""
    raw = str(address or "").strip()
    if not raw:
        return False
    if raw.startswith("unix:"):
        return True
    if raw.startswith("["):
        end = raw.find("]")
        host = raw[1:end] if end != -1 else raw
    elif raw.count(":") == 1:
        host = raw.split(":", 1)[0]
    else:
        host = raw
    host_norm = host.strip().rstrip(".").lower()
    if host_norm in {"localhost", "::1"} or host_norm.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host_norm).is_loopback
    except ValueError:
        return False


def require_safe_pickle_endpoint(
    address: str, *, allow_remote_pickle: bool = False
) -> None:
    """Refuse unauthenticated legacy pickle RPC over non-loopback hosts unless opted in."""
    if allow_remote_pickle:
        return
    env_flag = os.environ.get(_ALLOW_REMOTE_PICKLE_ENV, "").strip().lower()
    if env_flag in {"1", "true", "yes"}:
        return
    if not is_loopback_address(address):
        raise ValueError(
            f"Refusing legacy pickle AsyncInference over non-loopback address {address!r}. "
            f"Use SSH port forwarding to localhost or set allow_remote_pickle=True / "
            f"{_ALLOW_REMOTE_PICKLE_ENV}=1 on a trusted private network."
        )


def legacy_runtime_available() -> bool:
    try:
        return version("lerobot") == LEGACY_VERSION
    except PackageNotFoundError:
        return False


def require_legacy_runtime() -> None:
    if not legacy_runtime_available():
        raise RuntimeError(
            "This legacy gRPC client requires LeRobot 0.6.1. "
            "LeRobot 0.7 uses a different Zenoh remote protocol. "
            "Run the isolated legacy example with: " + LEGACY_COMMAND
        )
