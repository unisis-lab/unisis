from __future__ import annotations

from typing import Any

import numpy as np

from .base_env import UnisisBaseEnv
from .grasp.geometry import quat_to_rotmat_wxyz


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
    scene = env.sim.get_scene()
    if scene is None or not hasattr(scene, "draw_debug_frame"):
        return

    visualizer = getattr(scene, "visualizer", None)
    context = getattr(visualizer, "context", None)
    if context is None or not hasattr(context, "update_debug_objects"):
        return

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
        }
        setattr(env, "_grasp_debug_frames", frames)

    current_transforms = getattr(env, "_grasp_debug_transforms", None)
    if current_transforms is None:
        current_transforms = {
            "grasp": np.eye(4, dtype=np.float64),
            "pregrasp": np.eye(4, dtype=np.float64),
            "target": np.eye(4, dtype=np.float64),
        }

    if grasp_pos is not None and grasp_quat is not None:
        current_transforms["grasp"] = pose_to_transform(grasp_pos, grasp_quat)
    if pregrasp_pos is not None and pregrasp_quat is not None:
        current_transforms["pregrasp"] = pose_to_transform(pregrasp_pos, pregrasp_quat)
    if robot_target_pos is not None and robot_target_quat is not None:
        current_transforms["target"] = pose_to_transform(
            robot_target_pos, robot_target_quat
        )

    setattr(env, "_grasp_debug_transforms", current_transforms)

    context.update_debug_objects(
        (frames["grasp"], frames["pregrasp"], frames["target"]),
        (
            current_transforms["grasp"],
            current_transforms["pregrasp"],
            current_transforms["target"],
        ),
    )


def pose_to_transform(pos: Any, quat_wxyz: Any) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quat_to_rotmat_wxyz(quat_wxyz)
    transform[:3, 3] = np.asarray(pos, dtype=np.float64)
    return transform
