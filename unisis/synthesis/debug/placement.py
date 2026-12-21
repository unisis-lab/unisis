from __future__ import annotations

from typing import Any

import numpy as np

from ..env.base_env import UnisisBaseEnv
from .grasp import (
    _ee_pose_debug,
    _set_robot_motion_qpos,
    hidden_transform,
    pose_to_transform,
)

# Placement debug frame colors (RGB in [0, 1] for Genesis draw_debug_frame).
# Shown together by update_placement_debug_frames() during put_on/put_into_region:
#
#   yellow  placement_anchor  — candidate.placement_point (object anchor target)
#   blue    object_goal       — object_goal_pos (object center at final placement)
#   cyan    object_preplace   — object_preplace_pos (object center before approach)
#   green   preplace_hand     — end-effector at preplace (plan_to_pose target)
#   red     goal_hand         — end-effector at final placement (cartesian_push target)
_COLOR_ANCHOR = np.array([1.0, 0.85, 0.0], dtype=np.float64)  # yellow
_COLOR_OBJECT_GOAL = np.array([0.2, 0.55, 1.0], dtype=np.float64)  # blue
_COLOR_OBJECT_PREPLACE = np.array([0.2, 0.9, 0.9], dtype=np.float64)  # cyan
_COLOR_HAND_PREPLACE = np.array([0.2, 0.95, 0.35], dtype=np.float64)  # green
_COLOR_HAND_GOAL = np.array([1.0, 0.25, 0.25], dtype=np.float64)  # red


def update_placement_debug_frames(
    env: UnisisBaseEnv,
    *,
    placement_anchor_pos: Any | None = None,
    placement_anchor_quat: Any | None = None,
    object_goal_pos: Any | None = None,
    object_goal_quat: Any | None = None,
    object_preplace_pos: Any | None = None,
    object_preplace_quat: Any | None = None,
    preplace_hand_pos: Any | None = None,
    preplace_hand_quat: Any | None = None,
    goal_hand_pos: Any | None = None,
    goal_hand_quat: Any | None = None,
) -> None:
    """Visualize placement targets in the viewer (see module color legend above)."""
    frames, current_transforms = _ensure_placement_debug_frames(env)
    if frames is None or current_transforms is None:
        return

    if placement_anchor_pos is not None:
        quat = placement_anchor_quat
        if quat is None and object_goal_quat is not None:
            quat = object_goal_quat
        if quat is not None:
            current_transforms["placement_anchor"] = pose_to_transform(
                placement_anchor_pos, quat
            )

    if object_goal_pos is not None and object_goal_quat is not None:
        current_transforms["object_goal"] = pose_to_transform(
            object_goal_pos, object_goal_quat
        )

    if object_preplace_pos is not None:
        quat = object_preplace_quat
        if quat is None and object_goal_quat is not None:
            quat = object_goal_quat
        if quat is not None:
            current_transforms["object_preplace"] = pose_to_transform(
                object_preplace_pos, quat
            )

    if preplace_hand_pos is not None and preplace_hand_quat is not None:
        current_transforms["preplace_hand"] = pose_to_transform(
            preplace_hand_pos, preplace_hand_quat
        )

    if goal_hand_pos is not None and goal_hand_quat is not None:
        current_transforms["goal_hand"] = pose_to_transform(
            goal_hand_pos, goal_hand_quat
        )

    _update_placement_debug_objects(
        env,
        frames,
        current_transforms,
        (
            "placement_anchor",
            "object_goal",
            "object_preplace",
            "preplace_hand",
            "goal_hand",
        ),
    )


def preview_placement_pose_sequence(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str,
    *,
    relation: str,
    region: str | None = None,
    target_link_name: str | None = None,
    placement_kwargs: dict[str, Any] | None = None,
    hold_steps: int = 120,
    restore_steps: int = 1,
    restore: bool = True,
) -> dict[str, Any]:
    """Temporarily snap the robot to placement preview poses, then restore state."""
    from ..api.primitives.placement import _place_entity

    snapshot = env.sim.get_backend_state()
    robot_adapter = env.require_robot_adapter()
    qpos_sequence: dict[str, np.ndarray] = {}
    pose_sequence_debug: dict[str, Any] = {}
    restored = False
    try:
        result = _place_entity(
            env,
            grasped_object_name,
            target_object_name,
            relation=relation,
            region=region,
            target_link_name=target_link_name,
            placement_kwargs=placement_kwargs,
            preview=True,
        )
        current_qpos = robot_adapter.get_current_qpos()
        preplace_qpos = robot_adapter.solve_ik_to_pose(
            target_pos=result["preplace_hand_pos"],
            target_quat=result["preplace_hand_quat"],
            init_qpos=current_qpos if current_qpos.size else None,
        )
        _set_robot_motion_qpos(env, robot_adapter, preplace_qpos)
        qpos_sequence["preplace_qpos"] = np.asarray(
            preplace_qpos, dtype=np.float64
        ).reshape(-1)
        env.step(max(0, int(hold_steps)))
        pose_sequence_debug["preplace"] = _ee_pose_debug(
            robot_adapter,
            target_pos=result["preplace_hand_pos"],
            target_quat=result["preplace_hand_quat"],
        )

        goal_qpos = robot_adapter.solve_ik_to_pose(
            target_pos=result["goal_hand_pos"],
            target_quat=result["goal_hand_quat"],
            init_qpos=preplace_qpos,
        )
        _set_robot_motion_qpos(env, robot_adapter, goal_qpos)
        qpos_sequence["goal_qpos"] = np.asarray(goal_qpos, dtype=np.float64).reshape(-1)
        env.step(max(0, int(hold_steps)))
        pose_sequence_debug["goal"] = _ee_pose_debug(
            robot_adapter,
            target_pos=result["goal_hand_pos"],
            target_quat=result["goal_hand_quat"],
        )

        result.update(qpos_sequence)
        result["pose_sequence_debug"] = pose_sequence_debug
        result["preview_pose_sequence"] = {
            "grasped_object_name": grasped_object_name,
            "target_object_name": target_object_name,
            "relation": relation,
            "hold_steps": int(hold_steps),
            "restore_steps": int(restore_steps),
            "visited_preplace": True,
            "visited_goal": True,
            "restored": False,
        }
        return result
    finally:
        if restore:
            env.sim.reset_backend_state(snapshot)
            restored = True
            if restore_steps > 0:
                env.step(int(restore_steps))
        if "result" in locals() and "preview_pose_sequence" in result:
            result["preview_pose_sequence"]["restored"] = restored


def hide_placement_debug_frames(env: UnisisBaseEnv) -> None:
    frames, current_transforms = _ensure_placement_debug_frames(env)
    if frames is None or current_transforms is None:
        return
    hidden = hidden_transform()
    for name in current_transforms:
        current_transforms[name] = hidden
    _update_placement_debug_objects(
        env,
        frames,
        current_transforms,
        tuple(current_transforms.keys()),
    )


def _ensure_placement_debug_frames(
    env: UnisisBaseEnv,
) -> tuple[dict[str, Any] | None, dict[str, np.ndarray] | None]:
    scene = env.sim.get_scene()
    if scene is None or not hasattr(scene, "draw_debug_frame"):
        return None, None

    visualizer = getattr(scene, "visualizer", None)
    context = getattr(visualizer, "context", None)
    if context is None or not hasattr(context, "update_debug_objects"):
        return None, None

    frames = getattr(env, "_placement_debug_frames", None)
    if frames is None:
        frames = {
            "placement_anchor": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.07,
                origin_size=0.010,
                axis_radius=0.004,
                color=_COLOR_ANCHOR,
            ),
            "object_goal": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.09,
                origin_size=0.009,
                axis_radius=0.004,
                color=_COLOR_OBJECT_GOAL,
            ),
            "object_preplace": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.08,
                origin_size=0.007,
                axis_radius=0.003,
                color=_COLOR_OBJECT_PREPLACE,
            ),
            "preplace_hand": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.10,
                origin_size=0.008,
                axis_radius=0.004,
                color=_COLOR_HAND_PREPLACE,
            ),
            "goal_hand": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.10,
                origin_size=0.008,
                axis_radius=0.004,
                color=_COLOR_HAND_GOAL,
            ),
        }
        setattr(env, "_placement_debug_frames", frames)

    current_transforms = getattr(env, "_placement_debug_transforms", None)
    if current_transforms is None:
        current_transforms = {name: np.eye(4, dtype=np.float64) for name in frames}
        setattr(env, "_placement_debug_transforms", current_transforms)

    return frames, current_transforms


def _update_placement_debug_objects(
    env: UnisisBaseEnv,
    frames: dict[str, Any],
    current_transforms: dict[str, np.ndarray],
    names: tuple[str, ...],
) -> None:
    visualizer = getattr(env.sim.get_scene(), "visualizer", None)
    context = getattr(visualizer, "context", None)
    if context is None or not hasattr(context, "update_debug_objects"):
        return
    setattr(env, "_placement_debug_transforms", current_transforms)
    context.update_debug_objects(
        tuple(frames[name] for name in names),
        tuple(current_transforms[name] for name in names),
    )
