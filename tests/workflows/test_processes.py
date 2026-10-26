import os
import signal
import subprocess
import sys
import time

import pytest

from unisis.workflows.processes import ManagedProcess


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    pytest.fail("Managed process did not reach the expected state")


def running(pid):
    result = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    )
    # An orphaned zombie awaits its host's init reaper; it cannot hold GPU resources.
    return bool(result.stdout.strip()) and not result.stdout.strip().startswith("Z")


def payload(tmp_path):
    script = tmp_path / "child.py"
    script.write_text(
        "import os,signal,subprocess,sys,time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'])\n"
        f"Path({str(tmp_path / 'pids')!r}).write_text(str(os.getpid())+' '+str(child.pid))\n"
        "time.sleep(60)\n"
    )
    return [sys.executable, str(script)]


def test_cooperative_close_kills_native_group(tmp_path):
    process = ManagedProcess(payload(tmp_path))
    try:
        wait_for(lambda: (tmp_path / "pids").exists())
        pids = [int(value) for value in (tmp_path / "pids").read_text().split()]
        process.close()
        wait_for(lambda: not any(running(pid) for pid in pids))
        assert process.poll() == 143
    finally:
        process.close()


@pytest.mark.parametrize("owner_signal", [signal.SIGTERM, signal.SIGKILL])
def test_owner_death_closes_pipe_and_kills_native_group(tmp_path, owner_signal):
    command = payload(tmp_path)
    owner = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from unisis.workflows.processes import ManagedProcess; import time; "
            f"process=ManagedProcess({command!r}); time.sleep(60)",
        ]
    )
    pids = []
    try:
        wait_for(lambda: (tmp_path / "pids").exists())
        pids = [int(value) for value in (tmp_path / "pids").read_text().split()]
        os.kill(owner.pid, owner_signal)
        owner.wait(timeout=3)
        wait_for(lambda: not any(running(pid) for pid in pids))
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait()
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_native_exit_status_is_preserved():
    process = ManagedProcess([sys.executable, "-c", "raise SystemExit(7)"])
    try:
        assert process.wait(timeout=5) == 7
    finally:
        process.close()


def test_finished_command_does_not_leave_descendants(tmp_path):
    command = payload(tmp_path)
    script = tmp_path / "child.py"
    text = script.read_text()
    script.write_text(text.rsplit("time.sleep(60)", 1)[0] + "raise SystemExit(0)\n")
    process = ManagedProcess(command)
    try:
        assert process.wait(timeout=5) == 0
        pids = [int(value) for value in (tmp_path / "pids").read_text().split()]
        wait_for(lambda: not any(running(pid) for pid in pids))
    finally:
        process.close()
