"""Paper Exp1 trial logger: CSV + replayable state for LIBERO teleop."""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TIMEOUT_S = 180.0
REPLAY_FORMAT = "unisis_exp1_replay_v1"
REPLAY_PERIOD_S = 1.0 / 30.0
_CSV_FIELDS = (
    "run_id",
    "timestamp_utc",
    "scene",
    "method",
    "data_source",
    "operator",
    "result",
    "elapsed_s",
    "timeout_s",
    "run_dir",
)


def normalize_exp1_method(method: str) -> str:
    """Canonical Exp1 method tags: ours | anyteleop."""
    key = str(method or "").strip().lower()
    if key in ("ours", "full", "proposed"):
        return "ours"
    if key in ("anyteleop", "baseline", "at"):
        return "anyteleop"
    raise ValueError(f"Exp1 method must be 'ours' or 'anyteleop' (got {method!r})")


def default_exp1_root(project_root: Path, method: str = "ours") -> Path:
    """Single Exp1 root; distinguish methods via the ``method`` / ``data_source`` columns."""
    del method  # kept for call-site compatibility
    return project_root / "Paper" / "exp1_libero"


def resolve_timeout_s(explicit: float | None = None) -> float:
    if explicit is not None and explicit > 0:
        return float(explicit)
    env = os.environ.get("UNISIS_PAPER_TIMEOUT_S", "").strip()
    if env:
        try:
            value = float(env)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_TIMEOUT_S


def _as_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    try:
        if hasattr(value, "cpu"):
            value = value.cpu().numpy()
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size == 0:
            return None
        return arr
    except Exception:
        return None


def read_entity_qpos(entity: Any) -> np.ndarray | None:
    backend = getattr(entity, "_backend_entity", None)
    if backend is not None and hasattr(backend, "get_qpos"):
        try:
            return _as_numpy(backend.get_qpos())
        except Exception:
            return None
    if hasattr(entity, "get_qpos"):
        try:
            return _as_numpy(entity.get_qpos())
        except Exception:
            return None
    return None


def _entity_pose(entity: Any) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        pos = _as_numpy(entity.get_pos())
        quat = _as_numpy(entity.get_quat())
    except Exception:
        return None
    if pos is None or quat is None or pos.size < 3 or quat.size < 4:
        return None
    return pos[:3].astype(np.float64), quat[:4].astype(np.float64)


def _make_user_owned(path: Path) -> None:
    """When RealSense demos run under sudo, keep Paper outputs owned by the login user."""
    try:
        if os.geteuid() != 0:
            return
    except AttributeError:
        return
    uid = os.environ.get("SUDO_UID", "")
    gid = os.environ.get("SUDO_GID", "")
    if not uid.isdigit() or not gid.isdigit():
        return
    try:
        os.chown(path, int(uid), int(gid))
        if path.is_dir():
            for child in path.rglob("*"):
                try:
                    os.chown(child, int(uid), int(gid))
                except OSError:
                    pass
    except OSError:
        pass


@dataclass
class PaperTrial:
    root: Path
    scene: str
    method: str = "ours"
    operator: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    log_prefix: str = "paper-exp1"
    extra: dict[str, Any] = field(default_factory=dict)
    run_id: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    t0: float = field(default_factory=time.monotonic)
    result: str | None = None
    _timer_armed: bool = False
    _log_t: float = 0.0
    _t: list[float] = field(default_factory=list)
    _robot_qpos: list[list[float]] = field(default_factory=list)
    _object_ids: list[str] = field(default_factory=list)
    _object_pos: list[list[list[float]]] = field(default_factory=list)
    _object_quat: list[list[list[float]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Do not normalize here: Exp2 reuses PaperTrial with ablation_* method tags.
        self.root = Path(self.root)
        self.run_dir = self.root / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        _make_user_owned(self.root)
        _make_user_owned(self.run_dir)
        meta = {
            "run_id": self.run_id,
            "scene": self.scene,
            "method": self.method,
            "data_source": self.method,
            "operator": self.operator,
            "timeout_s": self.timeout_s,
            "extra": dict(self.extra),
            "format": REPLAY_FORMAT,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.run_dir / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        _make_user_owned(self.run_dir / "meta.json")
        print(
            f"[{self.log_prefix}] PREPARE run_id={self.run_id} timeout={self.timeout_s:.0f}s "
            f"scene={self.scene} → {self.run_dir}",
            flush=True,
        )

    def arm_timer(self) -> None:
        """Start wall-clock after scene build; call once when control loop begins."""
        if self._timer_armed:
            return
        self.t0 = time.monotonic()
        self._timer_armed = True
        print(
            f"[{self.log_prefix}] TIMER ARMED timeout={self.timeout_s:.0f}s "
            f"(scene load not counted)",
            flush=True,
        )

    def restart_timer(self, *, reason: str = "Z reset") -> None:
        """Z / scene reset: count a fresh attempt (timeout clock + replay buffer)."""
        if self.result is not None:
            return
        self.t0 = time.monotonic()
        self._timer_armed = True
        self._log_t = 0.0
        self._t.clear()
        self._robot_qpos.clear()
        self._object_ids.clear()
        self._object_pos.clear()
        self._object_quat.clear()
        print(
            f"[{self.log_prefix}] TIMER RESTART ({reason}) "
            f"timeout={self.timeout_s:.0f}s again",
            flush=True,
        )

    @property
    def elapsed_s(self) -> float:
        if not self._timer_armed:
            return 0.0
        return float(time.monotonic() - self.t0)

    def timed_out(self) -> bool:
        return self.result is None and self.elapsed_s >= self.timeout_s

    def mark_success(self) -> None:
        if self.result is None:
            self.result = "success"

    def mark_timeout_fail(self) -> None:
        if self.result is None:
            self.result = "timeout_fail"

    def maybe_log(
        self,
        *,
        robot_qpos: np.ndarray | None = None,
        object_entities: list[Any] | None = None,
        # Legacy kwargs from older call sites (ignored).
        arm_command: Any = None,
        gripper_width: float | None = None,
        qpos: np.ndarray | None = None,
        period_s: float = REPLAY_PERIOD_S,
    ) -> None:
        """Sample robot + object poses for later viewer replay (~30 Hz)."""
        del arm_command, gripper_width
        if self.result is not None:
            return
        now = time.monotonic()
        if self._t and now - self._log_t < period_s:
            return
        self._log_t = now

        q = _as_numpy(robot_qpos if robot_qpos is not None else qpos)
        if q is None:
            return

        objs = list(object_entities or [])
        if not self._object_ids and objs:
            self._object_ids = [
                str(getattr(ent, "id", None) or f"obj_{i}")
                for i, ent in enumerate(objs)
            ]

        frame_pos: list[list[float]] = []
        frame_quat: list[list[float]] = []
        for ent in objs:
            pose = _entity_pose(ent)
            if pose is None:
                frame_pos.append([float("nan")] * 3)
                frame_quat.append([float("nan")] * 4)
            else:
                frame_pos.append(pose[0].tolist())
                frame_quat.append(pose[1].tolist())

        self._t.append(self.elapsed_s)
        self._robot_qpos.append(q.astype(float).reshape(-1).tolist())
        self._object_pos.append(frame_pos)
        self._object_quat.append(frame_quat)

    def finalize(self) -> Path:
        if self.result is None:
            self.result = "timeout_fail"
        elapsed = self.elapsed_s
        replay_path = self.run_dir / "replay.npz"
        n = len(self._t)
        if n == 0:
            t = np.zeros((0,), dtype=np.float64)
            robot = np.zeros((0, 0), dtype=np.float64)
            obj_pos = np.zeros((0, 0, 3), dtype=np.float64)
            obj_quat = np.zeros((0, 0, 4), dtype=np.float64)
        else:
            t = np.asarray(self._t, dtype=np.float64)
            max_dof = max(len(row) for row in self._robot_qpos)
            robot = np.full((n, max_dof), np.nan, dtype=np.float64)
            for i, row in enumerate(self._robot_qpos):
                robot[i, : len(row)] = np.asarray(row, dtype=np.float64)
            m = len(self._object_ids)
            obj_pos = np.full((n, m, 3), np.nan, dtype=np.float64)
            obj_quat = np.full((n, m, 4), np.nan, dtype=np.float64)
            for i in range(n):
                for j in range(min(m, len(self._object_pos[i]))):
                    obj_pos[i, j] = np.asarray(self._object_pos[i][j], dtype=np.float64)
                    obj_quat[i, j] = np.asarray(
                        self._object_quat[i][j], dtype=np.float64
                    )

        np.savez_compressed(
            replay_path,
            format=np.asarray(REPLAY_FORMAT),
            t=t,
            robot_qpos=robot,
            object_pos=obj_pos,
            object_quat=obj_quat,
            object_ids=np.asarray(self._object_ids, dtype=object),
        )
        _make_user_owned(replay_path)
        summary = {
            "run_id": self.run_id,
            "scene": self.scene,
            "method": self.method,
            "data_source": self.method,
            "operator": self.operator,
            "result": self.result,
            "elapsed_s": round(elapsed, 3),
            "timeout_s": self.timeout_s,
            "n_samples": n,
            "format": REPLAY_FORMAT,
            "replay": str(replay_path),
            "object_ids": list(self._object_ids),
            "extra": dict(self.extra),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        _make_user_owned(self.run_dir / "summary.json")
        csv_path = self.root / "trials.csv"
        extra_keys = sorted(str(k) for k in self.extra.keys())
        fieldnames = list(_CSV_FIELDS) + extra_keys
        row = {
            "run_id": self.run_id,
            "timestamp_utc": summary["finished_utc"],
            "scene": self.scene,
            "method": self.method,
            "data_source": self.method,
            "operator": self.operator,
            "result": self.result,
            "elapsed_s": f"{elapsed:.3f}",
            "timeout_s": f"{self.timeout_s:.3f}",
            "run_dir": str(self.run_dir),
        }
        for key in extra_keys:
            row[key] = self.extra[key]
        new_file = not csv_path.is_file()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        _make_user_owned(csv_path)
        _make_user_owned(self.run_dir)
        print(
            f"[{self.log_prefix}] DONE result={self.result} elapsed={elapsed:.1f}s "
            f"frames={n} replay={replay_path} csv={csv_path}",
            flush=True,
        )
        return csv_path
