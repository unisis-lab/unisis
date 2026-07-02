"""Scene perturbations for agent demos (e.g. random target yaw)."""

from __future__ import annotations

import random
from typing import Any

from unisis.synthesis.utils import UnisisBaseEnv, open_gripper
from unisis.synthesis.utils.engines.grasp.geometry import (
    euler_deg_to_quat_wxyz,
    to_numpy,
)


def snapshot_run_state(env: UnisisBaseEnv) -> Any:
    """Record the whole backend physics state for retry restore."""
    return env.sim.get_backend_state()


def stabilize_before_task_motion(
    env: UnisisBaseEnv,
    *,
    pre_steps: int | None = None,
) -> None:
    """Open gripper and hold home pose until physics is calm (no scene reset)."""
    open_gripper(env)
    settle = int(env.config.run_start_settle_steps)
    if pre_steps is not None:
        settle = max(0, int(pre_steps))
    env.step(settle)
    # env.settle_robot_at_default_pose(settle, gripper_open=True)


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
    run_state: Any | None,
) -> None:
    """Restore the whole backend physics state captured before the run."""
    if run_state is None:
        env.sim.reset_backend_state()
        return
    env.sim.reset_backend_state(run_state)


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
