"""
Trajectory recording for Unisis: optional per-step snapshots for offline validation.

Default is disabled. When enabled, records are appended after each simulation step.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from unisis.engine.unisis import Unisis


@dataclass
class TrajectoryEntityBinding:
    """Map one entity's world position into a flat key on each step dict (e.g. object_pos)."""

    entity_id: str
    key: str = "object_pos"


@dataclass
class TrajectoryConfig:
    """
    Configure what to record each step.

    Attributes:
        enabled: If False, recorder does nothing (same as not attached).
        every_n_steps: Record every N-th step only (1 = every step).
        include_raw_tactile: If True, store full displacement arrays under tactile[side].
        output_dir: Default directory for save_trajectory() when path is None.
        filename_prefix: Prefix for auto-generated filenames.
        entities: Which entities to snapshot (position after update_from_backend).
        tactile: Map logical side name -> sensor handle_id (from add_entity_sensor).
        clear_on_reset: If True, clear buffer when reset_scene() runs.
        extra_fields_fn: Optional (sim) -> dict merged into each step (e.g. gripper_width).
    """

    enabled: bool = True
    every_n_steps: int = 1
    include_raw_tactile: bool = True
    # Default output folder (relative to current working directory)
    # Kept as a relative path so examples can keep a stable repo-local layout.
    output_dir: str = "outputs/trajectories"
    filename_prefix: str = "traj"
    entities: List[TrajectoryEntityBinding] = field(default_factory=list)
    tactile: Dict[str, str] = field(default_factory=dict)
    clear_on_reset: bool = True
    extra_fields_fn: Optional[Callable[["Unisis"], Dict[str, Any]]] = None
    # Copied onto each step so offline eval can verify object_pos matches this scene entity id.
    tracked_entity_id: Optional[str] = None


class TrajectoryRecorder:
    """Collects list[dict] steps; attached to Unisis."""

    def __init__(self, config: TrajectoryConfig):
        self.config = config
        self._steps: List[Dict[str, Any]] = []
        self._reset_registered = False

    def clear(self) -> None:
        self._steps.clear()

    def get_steps(self) -> List[Dict[str, Any]]:
        return self._steps

    def record_after_step(self, sim: "Unisis") -> None:
        if not self.config.enabled:
            return
        n = sim.get_step_count()
        if self.config.every_n_steps < 1:
            return
        if n % self.config.every_n_steps != 0:
            return

        step: Dict[str, Any] = {"step": n, "t": time.perf_counter()}

        for binding in self.config.entities:
            ent = sim.get_entity(binding.entity_id)
            if ent is None:
                continue
            try:
                ent.update_from_backend()
            except Exception as exc:
                logger.debug("Trajectory update_from_backend skipped: %s", exc)
            step[binding.key] = list(ent.position)
            # Common validation key: if entity position is recorded as object_pos,
            # also record orientation for pose-aware task rules (e.g. tilt safety).
            if binding.key == "object_pos":
                try:
                    step["object_quat"] = list(ent.rotation)
                except (AttributeError, TypeError, ValueError) as exc:
                    logger.debug("Trajectory object_quat capture skipped: %s", exc)

        tactile_out: Dict[str, Any] = {}
        for side, handle in self.config.tactile.items():
            try:
                out = sim.get_sensor_output(handle)
                disp = out.get("displacement")
                if disp is None:
                    continue
                arr = np.asarray(disp, dtype=np.float64)
                if self.config.include_raw_tactile:
                    tactile_out[side] = {"displacement": arr.tolist()}
                else:
                    tactile_out[side] = {
                        "mean_norm": float(
                            np.linalg.norm(arr.reshape(-1, 3), axis=-1).mean()
                        )
                    }
            except Exception:
                continue
        if tactile_out:
            step["tactile"] = tactile_out

        tid = self.config.tracked_entity_id
        if tid:
            step["tracked_entity_id"] = str(tid)

        fn = self.config.extra_fields_fn
        if fn is not None:
            try:
                extra = fn(sim)
                if extra:
                    step.update(extra)
            except Exception as exc:
                logger.debug("Trajectory extra_fields_fn failed: %s", exc)

        self._steps.append(step)

    def save_npz(self, path: str, compress: bool = True) -> str:
        """Save steps as object array + meta JSON sidecar for non-numeric fields."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta_path = path.replace(".npz", ".meta.json")
        # Store steps as pickle inside npz is heavy; use json for list of dicts with variable tactile size
        serializable = []
        for s in self._steps:
            entry = dict(s)
            if "tactile" in entry and isinstance(entry["tactile"], dict):
                t = {}
                for k, v in entry["tactile"].items():
                    if isinstance(v, dict) and "displacement" in v:
                        t[k] = {"displacement": v["displacement"]}
                    else:
                        t[k] = v
                entry["tactile"] = t
            serializable.append(entry)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "format": "unisis_trajectory_v1",
                    "n_steps": len(serializable),
                    "steps": serializable,
                },
                f,
            )
        np.savez_compressed(
            path, n_steps=len(serializable), meta_path=os.path.basename(meta_path)
        )
        return meta_path

    def default_path(self) -> str:
        os.makedirs(self.config.output_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        base = f"{self.config.filename_prefix}_{ts}"
        return os.path.join(self.config.output_dir, f"{base}.npz")


__all__ = ["TrajectoryConfig", "TrajectoryEntityBinding", "TrajectoryRecorder"]
