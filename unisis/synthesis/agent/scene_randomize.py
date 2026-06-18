"""Scene perturbations for agent demos (e.g. random target yaw)."""

from __future__ import annotations

import random

from typing import Any

from unisis.synthesis.utils import UnisisBaseEnv, open_gripper
from unisis.synthesis.utils.api.queries.state_queries import get_object_pose
from unisis.synthesis.utils.engines.grasp.geometry import euler_deg_to_quat_wxyz, to_numpy


def snapshot_object_pose(env: UnisisBaseEnv, object_name: str) -> dict[str, Any]:
    """Record world position + rotation (wxyz) for later restore."""
    pos, quat = get_object_pose(env, object_name)
    return {
        "object_name": object_name,
        "position": to_numpy(pos).reshape(-1)[:3].astype(float).tolist(),
        "rotation": to_numpy(quat).reshape(-1)[:4].astype(float).tolist(),
    }


def restore_object_pose(
    env: UnisisBaseEnv,
    snapshot: dict[str, Any],
    *,
    settle_steps: int = 80,
) -> None:
    """Restore pose and zero linear/angular dynamics for a free object."""
    name = str(snapshot["object_name"])
    entity = env.require_entity(name)
    position = list(snapshot["position"])
    rotation = list(snapshot["rotation"])
    entity.set_position(position)
    entity.set_rotation(rotation)
    entity.set_velocity([0.0, 0.0, 0.0])
    if hasattr(entity, "zero_all_dofs_velocity"):
        entity.zero_all_dofs_velocity()
    backend = env.resolve_backend_entity(entity)
    if hasattr(backend, "set_pos"):
        try:
            backend.set_pos(position, zero_velocity=True)
        except TypeError:
            backend.set_pos(position)
    if hasattr(backend, "set_quat"):
        try:
            backend.set_quat(rotation, zero_velocity=True)
        except TypeError:
            backend.set_quat(rotation)
    if settle_steps > 0:
        env.settle_robot_at_default_pose(settle_steps)


def stabilize_before_task_motion(
    env: UnisisBaseEnv,
    *,
    pre_steps: int | None = None,
) -> None:
    """Open gripper and hold home pose until physics is calm (no scene reset)."""
    open_gripper(env)
    settle = (
        int(env.config.run_start_settle_steps)
        if pre_steps is None
        else max(0, int(pre_steps))
    )
    env.settle_robot_at_default_pose(settle, gripper_open=True)


def prepare_stable_run_start(
    env: UnisisBaseEnv,
    *,
    pre_steps: int | None = None,
) -> None:
    """Hard reset then stabilize_before_task_motion (validation / cold start)."""
    env.hard_reset_for_run()
    stabilize_before_task_motion(env, pre_steps=pre_steps)


def restore_run_local_state(
    env: UnisisBaseEnv,
    object_snapshot: dict[str, Any] | None,
    *,
    object_settle_steps: int = 120,
) -> None:
    """Full scene reset, robot cleanup, then optional target-object pose restore."""
    env.hard_reset_for_run(settle_steps=0)
    if object_snapshot is not None:
        restore_object_pose(env, object_snapshot, settle_steps=object_settle_steps)
    settle_steps = int(getattr(env.config, "reset_settle_steps", 400))
    if settle_steps > 0:
        env.settle_robot_at_default_pose(settle_steps)


def randomize_object_yaw(
    env: UnisisBaseEnv,
    object_name: str,
    *,
    yaw_deg: float | None = None,
    settle_steps: int | None = None,
) -> float:
    """Rotate an object about world +Z (horizontal) by a random angle."""
    angle = random.uniform(0.0, 360.0) if yaw_deg is None else float(yaw_deg)
    entity = env.require_entity(object_name)
    quat = euler_deg_to_quat_wxyz([0.0, 0.0, angle])
    entity.set_rotation(to_numpy(quat).reshape(-1).tolist())
    if settle_steps is None:
        settle_steps = int(getattr(env.config, "post_perturb_settle_steps", 150))
    if settle_steps > 0:
        env.settle_robot_at_default_pose(settle_steps)
    return angle
