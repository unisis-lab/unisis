"""
Rate-limit and delta-filter Unity scene-state sync (pose JSON over TCP).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_STATE_SYNC_HZ = 5.0
DEFAULT_POSE_DELTA_METERS = 0.001
DEFAULT_QUAT_DELTA = 0.002

PoseSnapshot = List[Tuple[str, Any, ...]]
TactileSnapshot = List[Tuple[str, Tuple[float, ...]]]


def state_sync_min_interval(hz: float) -> float:
    hz = max(0.1, float(hz))
    return 1.0 / hz


def extract_pose_snapshot(state: Dict[str, Any]) -> PoseSnapshot:
    """Compact pose fingerprint for change detection (entities + robot links)."""
    snapshot: PoseSnapshot = []
    entities = state.get("entities") or []
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        idx = ent.get("idx")
        snapshot.append(
            (
                "e",
                idx,
                _vec3(ent.get("position")),
                _vec4(ent.get("rotation")),
            )
        )
        for link in ent.get("links") or []:
            if not isinstance(link, dict):
                continue
            snapshot.append(
                (
                    "l",
                    idx,
                    link.get("name"),
                    _vec3(link.get("position")),
                    _vec4(link.get("rotation")),
                )
            )
    return snapshot


def pose_snapshot_changed_enough(
    previous: Optional[PoseSnapshot],
    current: PoseSnapshot,
    *,
    position_eps: float = DEFAULT_POSE_DELTA_METERS,
    quat_eps: float = DEFAULT_QUAT_DELTA,
) -> bool:
    if not previous:
        return True
    if previous == current:
        return False
    if len(previous) != len(current):
        return True

    pos_eps2 = float(position_eps) ** 2
    for old_row, new_row in zip(previous, current):
        if old_row[0] != new_row[0]:
            return True
        if old_row[0] == "e":
            if not _vec3_close(old_row[2], new_row[2], pos_eps2):
                return True
            if not _quat_close(old_row[3], new_row[3], quat_eps):
                return True
        elif old_row[0] == "l":
            if old_row[2] != new_row[2]:
                return True
            if not _vec3_close(old_row[3], new_row[3], pos_eps2):
                return True
            if not _quat_close(old_row[4], new_row[4], quat_eps):
                return True
    return False


def extract_tactile_snapshot(state: Dict[str, Any]) -> TactileSnapshot:
    """Compact tactile fingerprint for change detection (handle_id + displacement)."""
    snapshot: TactileSnapshot = []
    tactile = state.get("tactile") or []
    for entry in tactile:
        if not isinstance(entry, dict):
            continue
        handle_id = entry.get("handle_id")
        disp = entry.get("displacement")
        if not handle_id or not isinstance(disp, (list, tuple)) or len(disp) < 3:
            continue
        snapshot.append((str(handle_id), tuple(float(x) for x in disp)))
    snapshot.sort(key=lambda row: row[0])
    return snapshot


def tactile_snapshot_changed_enough(
    previous: Optional[TactileSnapshot],
    current: TactileSnapshot,
    *,
    displacement_eps: float = 1e-8,
) -> bool:
    """True when tactile displacement changed enough to warrant a Unity state send."""
    if not current:
        return False
    if not previous:
        return True
    if len(previous) != len(current):
        return True
    eps = float(displacement_eps)
    for old_row, new_row in zip(previous, current):
        if old_row[0] != new_row[0]:
            return True
        old_disp, new_disp = old_row[1], new_row[1]
        if len(old_disp) != len(new_disp):
            return True
        for a, b in zip(old_disp, new_disp):
            if abs(a - b) > eps:
                return True
    return False


def _vec3(value: Any) -> Tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return (0.0, 0.0, 0.0)
    return (float(value[0]), float(value[1]), float(value[2]))


def _vec4(value: Any) -> Tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return (1.0, 0.0, 0.0, 0.0)
    return (
        float(value[0]),
        float(value[1]),
        float(value[2]),
        float(value[3]),
    )


def _vec3_close(
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
    eps2: float,
) -> bool:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return (dx * dx + dy * dy + dz * dz) <= eps2


def _quat_close(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    eps: float,
) -> bool:
    dot = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    dot = min(1.0, dot)
    angle = 2.0 * math.acos(dot)
    return angle <= eps
