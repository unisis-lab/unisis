"""Private Unix socket service process launched from a locked uv profile."""

import contextlib
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from ...errors import WorkflowError
from ...runtimes import profile_path
from .client import RemotePolicy
from .codec import INIT_TIMEOUT


class SubprocessPolicy(RemotePolicy):
    """Run a locked profile policy service on a private temporary Unix socket."""

    def __init__(
        self,
        spec,
        task_contract,
        *,
        stopping=None,
        _command=None,
        _init_timeout=INIT_TIMEOUT,
    ):
        self.process = None
        self._socket_directory = tempfile.TemporaryDirectory(
            prefix="unisis-", dir="/tmp"
        )
        self.channel = None
        endpoint = "unix:" + str(Path(self._socket_directory.name) / "policy.sock")
        profile = None
        try:
            if _command is None:
                profile = profile_path(spec.runtime, capability="policy")
                uv = shutil.which("uv")
                if uv is None:
                    raise WorkflowError(
                        "runtime_unavailable", "Install uv to run policy profiles"
                    )
                _command = [
                    uv,
                    "run",
                    "--locked",
                    "--project",
                    str(profile),
                    "python",
                    "-m",
                    "unisis.workflows.policies.rpc.server",
                ]
            environment = os.environ.copy()
            environment.pop("VIRTUAL_ENV", None)
            environment.pop("UV_PROJECT_ENVIRONMENT", None)
            if profile is not None:
                environment["UNISIS_RUNTIME_PROFILE"] = str(profile)
            self.process = subprocess.Popen(
                [*_command, "--listen", endpoint, "--watch-stdin"],
                env=environment,
                stdin=subprocess.PIPE,
                stdout=sys.stderr,
                stderr=None,
                shell=False,
                start_new_session=True,
            )
            super().__init__(
                spec,
                task_contract,
                stopping=stopping,
                _endpoint_override=endpoint,
                _init_timeout=_init_timeout,
            )
            self._metadata["worker"] = {
                "runtime": spec.runtime,
                "profile_lock_sha256": hashlib.sha256(
                    (profile / "uv.lock").read_bytes()
                ).hexdigest()
                if profile is not None
                else None,
            }
        except BaseException:
            self._terminate()
            raise

    def _disconnect(self):
        RemotePolicy._disconnect(self)
        self._terminate()

    def _terminate(self):
        RemotePolicy._disconnect(self)
        process, self.process = self.process, None
        try:
            if process is not None:
                if process.stdin is not None:
                    process.stdin.close()
                # Kill the entire own process group even if uv already exited: its child can remain.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            if process is not None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
        finally:
            self._socket_directory.cleanup()

    def close(self):
        try:
            super().close()
        finally:
            self._terminate()
