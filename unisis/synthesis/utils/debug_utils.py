from __future__ import annotations

from typing import Any

import numpy as np

from .base_env import UnisisBaseEnv
from .grasp.geometry import quat_to_rotmat_wxyz


def update_grasp_debug_frames(
    env: UnisisBaseEnv,
    *,
    grasp_pos: Any,
    grasp_quat: Any,
    pregrasp_pos: Any,
    pregrasp_quat: Any,
    robot_target_pos: Any,
    robot_target_quat: Any,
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

    context.update_debug_objects(
        (frames["grasp"], frames["pregrasp"], frames["target"]),
        (
            pose_to_transform(grasp_pos, grasp_quat),
            pose_to_transform(pregrasp_pos, pregrasp_quat),
            pose_to_transform(robot_target_pos, robot_target_quat),
        ),
    )


def pose_to_transform(pos: Any, quat_wxyz: Any) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quat_to_rotmat_wxyz(quat_wxyz)
    transform[:3, 3] = np.asarray(pos, dtype=np.float64)
    return transform
