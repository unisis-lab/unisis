"""POSIX subprocess supervision whose lifetime follows its owning workflow process."""

import contextlib
import os
import select
import signal
import subprocess
import sys


class ManagedProcess:
    """A small supervisor owns the command's process group and watches a private pipe.

    EOF also arrives when the workflow is killed, so native subprocesses cannot outlive
    their owner merely because Python cleanup did not run. Commands must not daemonize
    or deliberately escape their process group.
    """

    def __init__(self, command, *, stdout=None, stderr=None):
        self.process = subprocess.Popen(
            [sys.executable, "-m", "unisis.workflows.processes", *command],
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )

    def wait(self, timeout=None):
        return self.process.wait(timeout=timeout)

    def poll(self):
        return self.process.poll()

    def close(self):
        if self.process.stdin is not None:
            self.process.stdin.close()
        # The supervisor's cleanup has a bounded TERM grace period. Do not kill the
        # supervisor before it has killed/reaped its owned command and descendants.
        self.process.wait(timeout=10)


def _terminate_group(process):
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    # A child can exit while a grandchild ignores TERM: always kill remaining group.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=2)


def supervise(command):
    stopped = False

    def stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    # The native command must not inherit the ownership pipe.
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, start_new_session=True
    )
    try:
        while not stopped:
            code = process.poll()
            if code is not None:
                return code if code >= 0 else 128 - code
            readable, _, _ = select.select([sys.stdin.fileno()], [], [], 0.1)
            if readable and not os.read(sys.stdin.fileno(), 1024):
                stopped = True
        return 143
    finally:
        _terminate_group(process)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("A command is required")
    raise SystemExit(supervise(sys.argv[1:]))
