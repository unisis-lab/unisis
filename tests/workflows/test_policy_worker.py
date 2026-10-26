import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("grpc")
pytest.importorskip("google.protobuf")

from unisis.workflows.errors import WorkflowError
from unisis.workflows.policies.config import PolicySpec
from unisis.workflows.policies.rpc import RemotePolicy, SubprocessPolicy
from unisis.workflows.policies.rpc.codec import (
    MAX_MESSAGE,
    _array,
    _bounded,
    _rpc,
    _tensor,
)
from unisis.workflows.tasks.base import TaskContract


@pytest.fixture
def spec():
    contract = TaskContract(
        robot="test",
        control_mode="test",
        action_names=("a",),
        action_units=("normalized",),
        action_low=(-1,),
        action_high=(1,),
        control_hz=20,
        state_names=("s",),
        cameras={"observation.images.front": (16, 16, 3)},
        language_required=True,
    )
    return PolicySpec(
        provider="lerobot", path="unused", contract=contract, runtime="test"
    )


def observation(value=0, *, task="test"):
    return {
        "observation.state": np.array([value], dtype=np.float32),
        "observation.images.front": np.zeros((16, 16, 3), dtype=np.uint8),
        "task": task,
    }


WORKER = """
import os
import numpy as np
import unisis.workflows.policies as policies
from unisis.workflows.policies.rpc.server import main
class Fake:
    def __init__(self): self.seed = None
    def metadata(self): return {"kind": "fake", "pid": os.getpid()}
    def reset(self,seed=None): self.seed=seed
    def act(self,obs):
        print("python banner", flush=True)
        os.write(1,b"native banner\\n")
        if obs.get("task") == "structured":
            from unisis.workflows.errors import WorkflowError
            raise WorkflowError("test_error", "structured failure", retryable=False,
                               category="compatibility", stage="policy.preprocess",
                               details={"feature": "state"}, suggested_action="fix feature")
        if obs.get("task") == "fail": raise ValueError("inference failed")
        if obs.get("task") == "invalid": return np.zeros(2,dtype=np.float32)
        if obs.get("task") == "slow":
            import time; time.sleep(5)
        return np.array([self.seed+obs["observation.state"][0]],dtype=np.float32)
    def close(self): pass
policies.load_policy=lambda spec,contract: Fake()
main()
"""


def test_real_uds_worker_typed_observation_seed_and_cleanup(spec):
    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", WORKER]
    )
    process = proxy.process
    directory = proxy._socket_directory.name
    assert os.stat(directory).st_mode & 0o777 == 0o700
    try:
        proxy.reset(seed=7)
        result = proxy.act(observation(2))
        np.testing.assert_array_equal(result, [9])
        assert proxy.metadata()["rpc"]["transport"] == "uds"
        assert (
            proxy.metadata()["service_runtime"]["python_executable"] == sys.executable
        )
        assert proxy.metadata()["service_versions"]["python"]
        assert proxy.step == 1
        proxy.reset(seed=2)
        assert proxy.step == 0
        np.testing.assert_array_equal(proxy.act(observation(1)), [3])
    finally:
        proxy.close()
    assert process.poll() is not None and proxy.process is None
    assert not os.path.exists(directory)


@pytest.mark.parametrize(
    "task,match", [("fail", "inference failed"), ("invalid", "invalid action")]
)
def test_rpc_failure_reaps_local_process_without_retry(spec, task, match):
    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", WORKER]
    )
    process = proxy.process
    proxy.reset(seed=0)
    with pytest.raises(WorkflowError, match=match):
        proxy.act(observation(task=task))
    assert process.poll() is not None and proxy.process is None
    proxy.close()


def test_initialization_timeout_reaps_child(spec):
    with pytest.raises(WorkflowError, match="deadline"):
        SubprocessPolicy(
            spec,
            spec.contract,
            _command=[sys.executable, "-c", "import time; time.sleep(10)"],
            _init_timeout=0.05,
        )


def test_crashed_child_fails_without_waiting_full_deadline(spec):
    with pytest.raises(WorkflowError, match="exited"):
        SubprocessPolicy(
            spec,
            spec.contract,
            _command=[sys.executable, "-c", "raise SystemExit(17)"],
            _init_timeout=2,
        )


def test_act_deadline_terminates_local_process(spec, monkeypatch):
    import unisis.workflows.policies.rpc.client as worker

    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", WORKER]
    )
    process = proxy.process
    proxy.reset(seed=0)
    monkeypatch.setattr(worker, "ACT_TIMEOUT", 0.05)
    with pytest.raises(WorkflowError, match="DEADLINE_EXCEEDED") as caught:
        proxy.act(observation(task="slow"))
    assert caught.value.code == "policy_deadline_exceeded"
    assert caught.value.stage == "policy.rpc.GetActions"
    assert caught.value.details == {"grpc_status": "DEADLINE_EXCEEDED"}
    assert caught.value.retryable is False
    assert process.poll() is not None and proxy.process is None


def test_tensor_validation_and_size_bounds():
    _, pb, _ = _rpc()
    with pytest.raises(WorkflowError, match="numeric"):
        _tensor("state", np.array([object()], dtype=object), pb)
    with pytest.raises(WorkflowError, match="dtype"):
        _array(pb.Tensor(dtype="O", shape=[1], data=b""))
    with pytest.raises(WorkflowError, match="byte count"):
        _array(pb.Tensor(dtype="<f4", shape=[10], data=b"1234"))
    with pytest.raises(WorkflowError, match="16 MiB"):
        _array(pb.Tensor(dtype="<f4", shape=[MAX_MESSAGE]))
    with pytest.raises(WorkflowError, match="16 MiB"):
        _bounded(pb.PolicySetup(spec_json="x" * MAX_MESSAGE))


def test_real_tcp_endpoint_and_stale_episode_rejection(spec):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    endpoint = f"127.0.0.1:{port}"
    process = subprocess.Popen(
        [sys.executable, "-c", WORKER, "--listen", endpoint], start_new_session=True
    )
    proxy = None
    try:
        remote_spec = spec.model_copy(update={"runtime": None, "endpoint": endpoint})
        proxy = RemotePolicy(remote_spec, spec.contract, _init_timeout=5)
        proxy.reset(seed=4)
        np.testing.assert_array_equal(proxy.act(observation(2)), [6])
        assert proxy.metadata()["rpc"]["transport"] == "tcp"
        with pytest.raises(WorkflowError, match="does not match"):
            proxy._call(
                "GetActions",
                proxy.pb.ActionRequest(
                    session_id=proxy.session_id,
                    episode_id="stale-episode",
                    timestep=proxy.step,
                ),
            )
    finally:
        if proxy is not None:
            proxy.close()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)


def test_privileged_observations_cannot_cross_policy_boundary(spec):
    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", WORKER]
    )
    proxy.reset(seed=0)
    try:
        with pytest.raises(WorkflowError, match="declared robot"):
            proxy.act(
                {"observation.state": np.array([1]), "sim.success": np.array([True])}
            )
        assert proxy.process is None
    finally:
        proxy.close()


def test_rpc_preserves_structured_error_fields(spec):
    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", WORKER]
    )
    proxy.reset(seed=0)
    try:
        with pytest.raises(WorkflowError) as caught:
            proxy.act(observation(task="structured"))
        error = caught.value.as_dict()
        assert error["code"] == "test_error"
        assert error["category"] == "compatibility"
        assert error["stage"] == "policy.preprocess"
        assert error["details"] == {"feature": "state"}
        assert error["suggested_action"] == "fix feature"
        assert error["retryable"] is False
        assert proxy.process is None
    finally:
        proxy.close()


def test_stale_action_response_is_rejected_and_local_worker_reaped(spec):
    bad_server = WORKER.replace(
        "main()",
        """
import unisis.workflows.policies.rpc.server as server
original=server.PolicyService.GetActions
def stale(self, request, context):
    reply=original(self,request,context)
    reply.actions[0].timestep+=1
    return reply
server.PolicyService.GetActions=stale
main()
""",
    )
    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", bad_server]
    )
    proxy.reset(seed=0)
    try:
        with pytest.raises(WorkflowError, match="does not match"):
            proxy.act(observation(1))
        assert proxy.process is None
    finally:
        proxy.close()


@pytest.mark.parametrize("invalid", ["state_shape", "camera_dtype", "missing_language"])
def test_server_validates_complete_robot_observation_before_policy(spec, invalid):
    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", WORKER]
    )
    proxy.reset(seed=0)
    payload = observation()
    if invalid == "state_shape":
        payload["observation.state"] = np.zeros(2, dtype=np.float32)
    elif invalid == "camera_dtype":
        payload["observation.images.front"] = np.zeros((16, 16, 3), dtype=np.float32)
    else:
        payload.pop("task")
    try:
        with pytest.raises(WorkflowError) as caught:
            proxy.act(payload)
        assert caught.value.code == "invalid_observation"
        assert caught.value.stage == "policy.rpc.receive"
        assert proxy.process is None
    finally:
        proxy.close()


def test_unavailable_service_has_transport_code_stage_and_no_retry(spec):
    proxy = SubprocessPolicy(
        spec, spec.contract, _command=[sys.executable, "-c", WORKER]
    )
    process = proxy.process
    os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)
    try:
        with pytest.raises(WorkflowError) as caught:
            proxy.reset(seed=0)
        assert caught.value.code == "policy_connection_failed"
        assert caught.value.stage == "policy.rpc.Reset"
        assert caught.value.details == {"grpc_status": "UNAVAILABLE"}
        assert caught.value.retryable is False
        assert proxy.process is None
    finally:
        proxy.close()


@pytest.mark.parametrize("via_uv", [False, True])
def test_managed_worker_exits_and_removes_socket_after_owner_os_exit(
    spec, tmp_path, via_uv
):
    uv = shutil.which("uv")
    if via_uv and uv is None:
        pytest.skip("uv is required to prove launcher stdin inheritance")
    command = [sys.executable, "-c", WORKER]
    if via_uv:
        command = [
            uv,
            "run",
            "--no-sync",
            "--no-project",
            "--python",
            sys.executable,
            "python",
            "-c",
            WORKER,
        ]
    state_file = tmp_path / "worker.json"
    owner = f"""
import json,os
from pathlib import Path
from unisis.workflows.policies.config import PolicySpec
from unisis.workflows.policies.rpc import SubprocessPolicy
spec=PolicySpec.model_validate_json({spec.model_dump_json()!r})
proxy=SubprocessPolicy(spec,spec.contract,_command={command!r},_init_timeout=5)
Path({str(state_file)!r}).write_text(json.dumps({{"pid":proxy.metadata()["pid"],
    "group":proxy.process.pid,"directory":proxy._socket_directory.name}}))
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", owner],
        check=True,
        timeout=10,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    state = json.loads(state_file.read_text())
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = subprocess.run(
                ["ps", "-p", str(state["pid"]), "-o", "stat="],
                capture_output=True,
                text=True,
            )
            exited = status.returncode != 0 or status.stdout.strip().startswith("Z")
            if exited and not Path(state["directory"]).exists():
                break
            time.sleep(0.05)
        assert exited, "Managed policy service outlived its launcher"
        assert not Path(state["directory"]).exists()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(state["group"], signal.SIGKILL)


def test_stop_cancels_unavailable_endpoint_before_deadline(spec, tmp_path):
    from unisis.workflows.errors import RunCancelled

    remote_spec = spec.model_copy(
        update={"runtime": None, "endpoint": "unix:" + str(tmp_path / "absent.sock")}
    )
    started = time.monotonic()
    with pytest.raises(RunCancelled) as caught:
        RemotePolicy(
            remote_spec,
            spec.contract,
            stopping=lambda: time.monotonic() - started > 0.2,
            _init_timeout=30,
        )
    assert caught.value.stage == "policy.rpc.Ready"
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("phase", ["startup", "initialize", "act"])
def test_stop_cancels_wait_and_reaps_worker_without_replay(
    spec, tmp_path, monkeypatch, phase
):
    from unisis.workflows.errors import RunCancelled

    marker = tmp_path / "entered"
    pause = (
        f"from pathlib import Path; Path({str(marker)!r}).open('a').write('entered\\n'); "
        "import time; time.sleep(30)"
    )
    if phase == "startup":
        worker = pause
    elif phase == "initialize":
        worker = WORKER.replace(
            "def __init__(self): self.seed = None",
            f"def __init__(self): {pause}; self.seed = None",
        )
    else:
        worker = WORKER.replace('print("python banner", flush=True)', pause)
    processes = []
    original = subprocess.Popen

    def launch(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    proxy = None
    started = time.monotonic()
    try:
        with pytest.raises(RunCancelled) as caught:
            proxy = SubprocessPolicy(
                spec,
                spec.contract,
                stopping=marker.exists,
                _command=[sys.executable, "-c", worker],
                _init_timeout=30,
            )
            if phase == "act":
                proxy.reset(seed=0)
                proxy.act(observation())
        expected = {
            "startup": "Ready",
            "initialize": "SendPolicyInstructions",
            "act": "GetActions",
        }
        assert caught.value.stage == "policy.rpc." + expected[phase]
        assert time.monotonic() - started < 10
        assert len(processes) == 1
        process = processes[0]
        assert process.poll() is not None
        endpoint = process.args[process.args.index("--listen") + 1]
        assert not Path(endpoint.removeprefix("unix:")).parent.exists()
        assert marker.read_text() == "entered\n"
    finally:
        if proxy is not None:
            proxy.close()
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
