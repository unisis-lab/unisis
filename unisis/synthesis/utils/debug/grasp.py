from __future__ import annotations

from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..engines.grasp.geometry import normalize, quat_to_rotmat_wxyz

_HIDDEN_TRANSLATION = np.array([1.0e6, 1.0e6, 1.0e6], dtype=np.float64)


def update_grasp_debug_frames(
    env: UnisisBaseEnv,
    *,
    grasp_pos: Any | None = None,
    grasp_quat: Any | None = None,
    pregrasp_pos: Any | None = None,
    pregrasp_quat: Any | None = None,
    robot_target_pos: Any | None = None,
    robot_target_quat: Any | None = None,
) -> None:
    frames, current_transforms = _ensure_debug_frames(env)
    if frames is None or current_transforms is None:
        return
    if grasp_pos is not None and grasp_quat is not None:
        current_transforms["grasp"] = pose_to_transform(grasp_pos, grasp_quat)
    if pregrasp_pos is not None and pregrasp_quat is not None:
        current_transforms["pregrasp"] = pose_to_transform(pregrasp_pos, pregrasp_quat)
    if robot_target_pos is not None and robot_target_quat is not None:
        current_transforms["target"] = pose_to_transform(
            robot_target_pos, robot_target_quat
        )
    _update_debug_objects(
        env,
        frames,
        current_transforms,
        ("grasp", "pregrasp", "target"),
    )


def update_contact_axis_debug_frames(
    env: UnisisBaseEnv,
    *,
    object_axis_pos: Any | None = None,
    object_axis_dir: Any | None = None,
    live_object_axis_pos: Any | None = None,
    live_object_axis_dir: Any | None = None,
) -> None:
    frames, current_transforms = _ensure_debug_frames(env)
    if frames is None or current_transforms is None:
        return
    if object_axis_pos is not None and object_axis_dir is not None:
        current_transforms["object_axis"] = axis_to_transform(
            object_axis_pos, object_axis_dir
        )
    if live_object_axis_pos is not None and live_object_axis_dir is not None:
        current_transforms["live_object_axis"] = axis_to_transform(
            live_object_axis_pos, live_object_axis_dir
        )

    _update_debug_objects(
        env,
        frames,
        current_transforms,
        ("object_axis", "live_object_axis"),
    )


def hide_robot_target_debug_frame(env: UnisisBaseEnv) -> None:
    frames, current_transforms = _ensure_debug_frames(env)
    if frames is None or current_transforms is None:
        return
    current_transforms["target"] = hidden_transform()
    _update_debug_objects(env, frames, current_transforms, ("target",))


def build_contact_axis_debug_pose(
    candidate: Any,
    object_pos: Any,
    object_quat: Any,
) -> tuple[np.ndarray, np.ndarray] | None:
    metadata = getattr(candidate, "metadata", None)
    if not isinstance(metadata, dict):
        return None

    contact_axis_local = metadata.get("contact_axis_local")
    grasped_center = metadata.get("grasped_center")
    if contact_axis_local is None or grasped_center is None:
        return None

    object_rot = quat_to_rotmat_wxyz(object_quat)
    axis_pos = np.asarray(object_pos, dtype=np.float64).reshape(
        -1
    ) + object_rot @ np.asarray(grasped_center, dtype=np.float64).reshape(-1)
    axis_dir = object_rot @ np.asarray(contact_axis_local, dtype=np.float64).reshape(-1)
    return axis_pos, axis_dir


def build_live_contact_axis_debug_pose(
    candidate: Any,
    grasped_object: Any,
) -> tuple[np.ndarray, np.ndarray] | None:
    return build_contact_axis_debug_pose(
        candidate,
        grasped_object.get_pos(),
        grasped_object.get_quat(),
    )


def pose_to_transform(pos: Any, quat_wxyz: Any) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quat_to_rotmat_wxyz(quat_wxyz)
    transform[:3, 3] = np.asarray(pos, dtype=np.float64)
    return transform


def axis_to_transform(pos: Any, axis_dir: Any) -> np.ndarray:
    z_axis = normalize(np.asarray(axis_dir, dtype=np.float64))
    if np.linalg.norm(z_axis) < 1e-8:
        return pose_to_transform(pos, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, helper))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = normalize(np.cross(helper, z_axis))
    y_axis = normalize(np.cross(z_axis, x_axis))

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    transform[:3, 3] = np.asarray(pos, dtype=np.float64)
    return transform


def hidden_transform() -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = _HIDDEN_TRANSLATION.copy()
    return transform


def _ensure_debug_frames(
    env: UnisisBaseEnv,
) -> tuple[dict[str, Any] | None, dict[str, np.ndarray] | None]:
    scene = env.sim.get_scene()
    if scene is None or not hasattr(scene, "draw_debug_frame"):
        return None, None

    visualizer = getattr(scene, "visualizer", None)
    context = getattr(visualizer, "context", None)
    if context is None or not hasattr(context, "update_debug_objects"):
        return None, None

    frames = getattr(env, "_grasp_debug_frames", None)
    if frames is None:
        frames = {
            "grasp": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.10,
                origin_size=0.008,
                axis_radius=0.004,
            ),
            "pregrasp": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.08,
                origin_size=0.006,
                axis_radius=0.003,
            ),
            "target": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.08,
                origin_size=0.006,
                axis_radius=0.003,
            ),
            "object_axis": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.12,
                origin_size=0.007,
                axis_radius=0.0035,
            ),
            "live_object_axis": scene.draw_debug_frame(
                T=np.eye(4),
                axis_length=0.10,
                origin_size=0.006,
                axis_radius=0.003,
            ),
        }
        setattr(env, "_grasp_debug_frames", frames)

    current_transforms = getattr(env, "_grasp_debug_transforms", None)
    if current_transforms is None:
        current_transforms = {
            "grasp": np.eye(4, dtype=np.float64),
            "pregrasp": np.eye(4, dtype=np.float64),
            "target": np.eye(4, dtype=np.float64),
            "object_axis": np.eye(4, dtype=np.float64),
            "live_object_axis": np.eye(4, dtype=np.float64),
        }
        setattr(env, "_grasp_debug_transforms", current_transforms)

    return frames, current_transforms


def _update_debug_objects(
    env: UnisisBaseEnv,
    frames: dict[str, Any],
    current_transforms: dict[str, np.ndarray],
    names: tuple[str, ...],
) -> None:
    visualizer = getattr(env.sim.get_scene(), "visualizer", None)
    context = getattr(visualizer, "context", None)
    if context is None or not hasattr(context, "update_debug_objects"):
        return
    setattr(env, "_grasp_debug_transforms", current_transforms)
    context.update_debug_objects(
        tuple(frames[name] for name in names),
        tuple(current_transforms[name] for name in names),
    )
