"""Paper Exp3: collect teleop demos for server-side LeRobot training."""
from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from paper_exp1 import PaperTrial, resolve_timeout_s

FRANKA_STATE_NAMES = tuple(f"joint_{i}" for i in range(1, 8)) + (
    "finger_1",
    "finger_2",
)
FRANKA_ACTION_NAMES = FRANKA_STATE_NAMES


def default_exp3_root(project_root: Path) -> Path:
    return project_root / "Paper" / "exp3_policy"


def make_exp3_trial(
    *,
    project_root: Path,
    scene: str,
    method: str,
    operator: str,
    timeout_s: float | None = None,
) -> PaperTrial:
    return PaperTrial(
        root=default_exp3_root(project_root),
        scene=scene,
        method=str(method or "ours"),
        operator=operator,
        timeout_s=resolve_timeout_s(timeout_s),
        log_prefix="paper-exp3",
        extra={"dataset_method": str(method or "ours")},
    )


class Exp3DemoBuffer:
    """Buffers one trial; commits only on BDDL success into datasets/<method>/."""

    def __init__(
        self,
        *,
        root: Path,
        method: str,
        scene: str,
        task_language: str,
        operator: str,
        sample_period_s: float = 0.1,
    ) -> None:
        self.root = Path(root)
        self.method = method
        self.scene = scene
        self.task_language = task_language
        self.operator = operator
        self.sample_period_s = float(sample_period_s)
        self._last_t = 0.0
        self._t: list[float] = []
        self._state: list[list[float]] = []
        self._action: list[list[float]] = []
        self._front: list[np.ndarray] = []
        self._wrist: list[np.ndarray] = []
        self.datasets_dir = self.root / "datasets" / self.method
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

    def maybe_add(
        self,
        *,
        elapsed_s: float,
        state: np.ndarray | None,
        action: np.ndarray | None,
        front_rgb: np.ndarray | None,
        wrist_rgb: np.ndarray | None,
    ) -> None:
        now = float(elapsed_s)
        if self._t and now - self._last_t < self.sample_period_s:
            return
        if state is None or action is None:
            return
        self._last_t = now
        self._t.append(now)
        self._state.append(np.asarray(state, dtype=np.float32).reshape(-1).tolist())
        self._action.append(np.asarray(action, dtype=np.float32).reshape(-1).tolist())
        if front_rgb is not None:
            self._front.append(np.asarray(front_rgb, dtype=np.uint8))
        if wrist_rgb is not None:
            self._wrist.append(np.asarray(wrist_rgb, dtype=np.uint8))

    def discard(self) -> None:
        self._t.clear()
        self._state.clear()
        self._action.clear()
        self._front.clear()
        self._wrist.clear()
        self._last_t = 0.0

    def commit_success(self, *, run_id: str) -> Path | None:
        if len(self._t) < 2:
            print("[paper-exp3] skip commit: too few samples", flush=True)
            self.discard()
            return None
        scene_stem = Path(self.scene).stem
        scene_dir = self.datasets_dir / scene_stem
        scene_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(scene_dir.glob("ep_*"))
        ep_idx = len(existing)
        ep_dir = scene_dir / f"ep_{ep_idx:04d}"
        ep_dir.mkdir(parents=True, exist_ok=False)

        np.savez_compressed(
            ep_dir / "trajectory.npz",
            t=np.asarray(self._t, dtype=np.float64),
            observation_state=np.asarray(self._state, dtype=np.float32),
            action=np.asarray(self._action, dtype=np.float32),
            state_names=np.asarray(FRANKA_STATE_NAMES),
            action_names=np.asarray(FRANKA_ACTION_NAMES),
        )
        if self._front:
            front_dir = ep_dir / "images" / "front"
            front_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(self._front):
                _save_rgb(front_dir / f"{i:06d}.jpg", frame)
        if self._wrist:
            wrist_dir = ep_dir / "images" / "wrist"
            wrist_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(self._wrist):
                _save_rgb(wrist_dir / f"{i:06d}.jpg", frame)

        meta = {
            "run_id": run_id,
            "episode_index": ep_idx,
            "scene": self.scene,
            "method": self.method,
            "operator": self.operator,
            "task": self.task_language,
            "n_frames": len(self._t),
            "has_front": bool(self._front),
            "has_wrist": bool(self._wrist),
            "committed_utc": datetime.now(timezone.utc).isoformat(),
            "format": "unisis_paper_exp3_v1",
        }
        (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        index_path = self.datasets_dir / "episodes.jsonl"
        with index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
        print(
            f"[paper-exp3] SAVED demo → {ep_dir} (frames={len(self._t)})",
            flush=True,
        )
        self.discard()
        return ep_dir


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    import cv2

    frame = np.asarray(rgb)
    if frame.dtype != np.uint8:
        peak = float(np.nanmax(frame)) if frame.size else 1.0
        frame = (
            (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
            if peak <= 1.5
            else frame.astype(np.uint8)
        )
    if frame.ndim == 3 and frame.shape[-1] == 3:
        bgr = np.flip(frame, axis=-1)
    else:
        bgr = frame
    cv2.imwrite(str(path), bgr)


def pack_datasets_for_server(root: Path, method: str | None = None) -> Path:
    """Tar datasets/ (or one method) for scp to the training server."""
    root = Path(root)
    datasets = root / "datasets"
    if not datasets.is_dir():
        raise FileNotFoundError(f"missing {datasets}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if method:
        src = datasets / method
        if not src.is_dir():
            raise FileNotFoundError(f"missing {src}")
        out = root / f"upload_{method}_{stamp}.tar.gz"
        subprocess.check_call(
            ["tar", "-czf", str(out), "-C", str(datasets), method],
        )
    else:
        out = root / f"upload_all_{stamp}.tar.gz"
        subprocess.check_call(
            ["tar", "-czf", str(out), "-C", str(root), "datasets"],
        )
    print(f"[paper-exp3] packed {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out


def capture_camera_rgb(camera: Any) -> np.ndarray | None:
    if camera is None:
        return None
    if getattr(camera, "_attached_link", None) is not None:
        try:
            camera.move_to_attach()
        except Exception:
            pass
    try:
        result = camera.render(rgb=True)
    except Exception:
        return None
    rgb = result[0] if isinstance(result, (tuple, list)) else result
    if rgb is None:
        return None
    arr = np.asarray(rgb)
    if hasattr(arr, "cpu"):
        arr = arr.cpu().numpy()
    return arr
