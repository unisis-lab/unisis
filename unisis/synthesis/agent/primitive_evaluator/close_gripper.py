from __future__ import annotations

import numpy as np

from unisis.synthesis.utils import UnisisBaseEnv

from .common import object_ee_distance, object_ee_xy_distance
from .grasp_object import build_grasp_geometry_feedback

_FINGER_CLOSED_QPOS_THRESHOLD_M = 0.002


def _read_finger_qpos(env: UnisisBaseEnv) -> list[float]:
    adapter = env.require_robot_adapter()
    qpos = np.asarray(adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
    if qpos.size == 0:
        raise ValueError("robot qpos is empty")

    fingers_dof = getattr(adapter, "fingers_dof", None)
    if fingers_dof:
        indices = [int(index) for index in fingers_dof if 0 <= int(index) < qpos.size]
    else:
        indices = list(range(max(0, qpos.size - 2), qpos.size))
    if not indices:
        raise ValueError("robot adapter does not expose valid finger qpos indices")
    return [float(qpos[index]) for index in indices]


def evaluate_close_gripper(env: UnisisBaseEnv, *, source: str) -> dict[str, object]:
    try:
        dist_3d = object_ee_distance(env, source)
        dist_xy = object_ee_xy_distance(env, source)
    except Exception as exc:
        out = {
            "success": False,
            "reason": "POSE_UNAVAILABLE",
            "message": str(exc),
        }
        out["geometry"] = build_grasp_geometry_feedback(env, object_name=source)
        return out

    try:
        finger_qpos = _read_finger_qpos(env)
        gripper_fully_closed = all(
            value <= _FINGER_CLOSED_QPOS_THRESHOLD_M for value in finger_qpos
        )
        qpos_error = ""
    except Exception as exc:
        finger_qpos = []
        gripper_fully_closed = False
        qpos_error = str(exc)

    # Top-down grasp: object center sits below the EE; use XY not 3D.
    center_aligned = dist_xy <= 0.14
    success = center_aligned and not gripper_fully_closed and not qpos_error
    out = {
        "success": success,
        "reason": "OK" if success else "NOT_GRASPED",
        "ee_object_xy_distance_m": dist_xy,
        "ee_object_distance_m": dist_3d,
        "finger_qpos": finger_qpos,
        "finger_closed_qpos_threshold_m": _FINGER_CLOSED_QPOS_THRESHOLD_M,
        "gripper_fully_closed": gripper_fully_closed,
        "gripper_object_detected": bool(finger_qpos) and not gripper_fully_closed,
    }
    if qpos_error:
        out["message"] = f"gripper qpos unavailable: {qpos_error}"
    elif gripper_fully_closed:
        out["message"] = "gripper fully closed; object is likely not between fingers"
    if not success:
        out["geometry"] = build_grasp_geometry_feedback(env, object_name=source)
    return out
