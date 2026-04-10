"""
Signal primitives: map one trajectory step dict -> float.
Registered by string name referenced from task YAML.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

SignalFn = Callable[[Dict[str, Any], Dict[str, Any]], float]


class SignalRegistry:
    def __init__(self) -> None:
        self._fns: Dict[str, SignalFn] = {}

    def register(self, name: str) -> Callable[[SignalFn], SignalFn]:
        def deco(fn: SignalFn) -> SignalFn:
            self._fns[name] = fn
            return fn

        return deco

    def get(self, name: str) -> SignalFn:
        if name in self._fns:
            return self._fns[name]

        # Dynamic scalar read: step.scalar:<field_name>
        if name.startswith("step.scalar:"):
            key = name.split(":", 1)[1].strip()
            if not key:
                raise KeyError(
                    "step.scalar requires a field name, e.g. step.scalar:my_field"
                )

            def _scalar(
                step: Dict[str, Any], ctx: Dict[str, Any], _k: str = key
            ) -> float:
                v = step.get(_k)
                if v is None:
                    return float("nan")
                try:
                    return float(v)
                except Exception:
                    return float("nan")

            return _scalar

        # Dynamic position-Z read: step.pos_z:<field_name>, where field value is [x,y,z]
        if name.startswith("step.pos_z:"):
            key = name.split(":", 1)[1].strip()
            if not key:
                raise KeyError(
                    "step.pos_z requires a field name, e.g. step.pos_z:object_pos"
                )

            def _pos_z(
                step: Dict[str, Any], ctx: Dict[str, Any], _k: str = key
            ) -> float:
                v = step.get(_k)
                if v is None or not hasattr(v, "__len__") or len(v) < 3:
                    return float("nan")
                try:
                    return float(v[2])
                except Exception:
                    return float("nan")

            return _pos_z

        raise KeyError(f"Unknown signal primitive '{name}'")


default_signal_registry = SignalRegistry()


def _disp(step: Dict[str, Any], side: str) -> Optional[Any]:
    t = step.get("tactile") or {}
    s = t.get(side)
    if not s:
        return None
    return s.get("displacement")


def _object_track_mismatch(step: Dict[str, Any], ctx: Dict[str, Any]) -> bool:
    expected = ctx.get("tracked_entity_id")
    step_tid = step.get("tracked_entity_id")
    return (
        expected is not None and step_tid is not None and str(step_tid) != str(expected)
    )


@default_signal_registry.register("object.height")
def object_height(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    if _object_track_mismatch(step, ctx):
        return float("nan")
    pos = step.get("object_pos")
    if pos is None or len(pos) < 3:
        return 0.0
    return float(pos[2])


def _quat_rotate_wxyz(q: List[float], v: List[float]) -> List[float]:
    w, x, y, z = q
    vx, vy, vz = v
    # q * v * q_conj (v treated as pure quaternion [0, vx, vy, vz])
    rw = -x * vx - y * vy - z * vz
    rx = w * vx + y * vz - z * vy
    ry = w * vy + z * vx - x * vz
    rz = w * vz + x * vy - y * vx
    return [
        -rw * x + rx * w - ry * z + rz * y,
        -rw * y + ry * w - rz * x + rx * z,
        -rw * z + rz * w - rx * y + ry * x,
    ]


@default_signal_registry.register("object.tilt_deg")
def object_tilt_deg(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    """
    Tilt angle in degrees from world-up (+Z), based on object_quat [w,x,y,z].
    0 = upright, 180 = upside-down.
    """
    if _object_track_mismatch(step, ctx):
        return float("nan")
    q = step.get("object_quat")
    if q is None or len(q) < 4:
        return float("nan")
    qw, qx, qy, qz = [float(q[i]) for i in range(4)]
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm < 1e-12:
        return float("nan")
    uq = [qw / norm, qx / norm, qy / norm, qz / norm]
    # Assume local +Z is the object's upright axis.
    up_world = _quat_rotate_wxyz(uq, [0.0, 0.0, 1.0])
    dot = max(-1.0, min(1.0, float(up_world[2])))
    return math.degrees(math.acos(dot))


@default_signal_registry.register("tactile.mean_norm_left")
def tactile_mean_norm_left(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    d = _disp(step, "left")
    if d is None:
        # If tactile isn't present, make conditions using this signal evaluate to False
        # (comparisons with NaN are always False), instead of incorrectly triggering safety.
        return float("nan")
    acc = 0.0
    n = 0
    for row in d:
        v = row[:3] if len(row) >= 3 else row
        acc += math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)
        n += 1
    return acc / n if n else 0.0


@default_signal_registry.register("tactile.mean_norm_right")
def tactile_mean_norm_right(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    d = _disp(step, "right")
    if d is None:
        return float("nan")
    acc = 0.0
    n = 0
    for row in d:
        v = row[:3] if len(row) >= 3 else row
        acc += math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)
        n += 1
    return acc / n if n else 0.0


@default_signal_registry.register("tactile.max_norm_any")
def tactile_max_norm_any(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    mx = 0.0
    any_side = False
    for side in ("left", "right"):
        d = _disp(step, side)
        if d is None:
            continue
        any_side = True
        for row in d:
            v = row[:3] if len(row) >= 3 else row
            n = math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)
            mx = max(mx, n)
    return mx if any_side else float("nan")


@default_signal_registry.register("tactile.balance_lr")
def tactile_balance_lr(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    a = tactile_mean_norm_left(step, ctx)
    b = tactile_mean_norm_right(step, ctx)
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return abs(a - b)


@default_signal_registry.register("tactile.mean_norm_combined")
def tactile_mean_combined(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    a = tactile_mean_norm_left(step, ctx)
    b = tactile_mean_norm_right(step, ctx)
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return 0.5 * (a + b)


@default_signal_registry.register("gripper.closure")
def gripper_closure(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    """
    Normalized squeeze proxy in [0,1] if step provides gripper_width and optional
    gripper_width_open / gripper_width_closed; else raw gripper_width or 0.
    """
    if "gripper_closure" in step:
        return float(step["gripper_closure"])
    w = step.get("gripper_width")
    if w is None:
        return 0.0
    w = float(w)
    o = step.get("gripper_width_open")
    c = step.get("gripper_width_closed")
    if o is not None and c is not None:
        o, c = float(o), float(c)
        if abs(o - c) < 1e-9:
            return 0.0
        t = (o - w) / (o - c)
        return max(0.0, min(1.0, t))
    return w


@default_signal_registry.register("time.step")
def time_step(step: Dict[str, Any], ctx: Dict[str, Any]) -> float:
    return float(step.get("step", 0))
