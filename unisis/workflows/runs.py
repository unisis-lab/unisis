import fcntl
import importlib.metadata
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .errors import WorkflowError, at_stage
from .runtimes import runtime_metadata
from .storage import read_json, write_json


def versions():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "unisis",
        "numpy",
        "genesis-world",
        "newton",
        "mujoco",
        "lerobot",
        "skrl",
        "hf-libero",
        "robosuite",
        "torch",
        "transformers",
    ):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def now():
    return datetime.now(UTC).isoformat()


class Run:
    def __init__(self, path: Path, kind: str, config):
        self.path = path.resolve()
        try:
            self.path.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise WorkflowError(
                "output_exists", f"Run directory already exists: {self.path}"
            ) from exc
        self.manifest = {
            "schema_version": 1,
            "run_id": str(uuid.uuid4()),
            "kind": kind,
            "status": "running",
            "created_at": now(),
            "config": config.model_dump(mode="json"),
            "versions": versions(),
            "runtime": runtime_metadata(),
            "artifacts": {},
        }
        self._lock = (self.path / ".lock").open("a")
        fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.update()

    def update(self, **fields):
        self.manifest.update(fields, updated_at=now())
        write_json(self.path / "run.json", self.manifest)

    @property
    def stopping(self):
        return (self.path / "stop.request").exists()

    def event(self, **fields):
        import json

        with (self.path / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": now(), **fields}, allow_nan=False) + "\n")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            return self._finish(exc_type, exc)
        finally:
            self._lock.close()

    def _finish(self, exc_type, exc):
        if exc:
            error = at_stage(exc, f"{self.manifest['kind']}.execute").as_dict()
            self.update(
                status="cancelled" if exc_type is KeyboardInterrupt else "failed",
                error=error,
            )
        elif self.manifest["status"] == "running":
            self.update(status="cancelled" if self.stopping else "completed")
        return False


def request_stop(path: Path):
    manifest = inspect_run(path)
    if manifest["status"] != "running":
        raise WorkflowError(
            "invalid_state", "Only a running job accepts a stop request"
        )
    (path / "stop.request").touch(exist_ok=True)
    return {"run_id": manifest["run_id"], "status": "stop_requested"}


def inspect_run(path: Path):
    """Recover stale running status after an uncatchable process exit (local POSIX runs)."""
    manifest = read_json(path / "run.json")
    if manifest["status"] != "running":
        return manifest
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return read_json(path / "run.json")
        manifest = read_json(path / "run.json")
        if manifest["status"] == "running":
            manifest.update(status="interrupted", updated_at=now())
            write_json(path / "run.json", manifest)
    return manifest
