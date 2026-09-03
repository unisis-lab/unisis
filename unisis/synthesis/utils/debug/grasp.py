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


# TODO: 增强 preview_grasp_object_pose_sequence 给 LLM 的判断信息
#
# - [x] 实际 IK 后的 EE pose
#   - 在 set 到 pregrasp 后记录实际 `ee_pos/ee_quat`
#   - 在 set 到 grasp 后记录实际 `ee_pos/ee_quat`
#   - 计算 target pose vs actual pose 的位置误差和旋转误差
#   - 输出到 `pose_sequence_debug.pregrasp.actual_ee_pose`
#   - 输出到 `pose_sequence_debug.grasp.actual_ee_pose`
#
# - [ ] 相对物体的几何关系
#   - 记录 object world pose
#   - 记录 object local/world bounds 或 AABB/OBB 信息
#   - 把 `grasp_pos/pregrasp_pos` 转到 object local frame
#   - 输出 `grasp_pos_local/pregrasp_pos_local`
#
# - [ ] 接近方向和抓取方向解释
#   - 输出 `approach_axis_world`
#   - 输出 `closing_axis_world`
#   - 转换并输出 `approach_axis_object`
#   - 转换并输出 `closing_axis_object`
#   - 从 `candidate.metadata` 提取 `local_aabb_direction/center_offset/surface_offset/approach_rotation` 等语义字段
#
# - [ ] 关节/IK 可行性
#   - 记录 `pregrasp_qpos/grasp_qpos`
#   - 计算当前 qpos 到 pregrasp 的 delta
#   - 计算 pregrasp 到 grasp 的 delta
#   - 如 adapter/robot 能拿到 joint limits，则计算最小 joint limit margin
#   - 输出 `ik_debug.pregrasp` 和 `ik_debug.grasp`
#
# - [ ] 图片/截图
#   - 在 pregrasp pose set 后保存一张 RGB 图
#   - 在 grasp pose set 后保存一张 RGB 图
#   - 输出图片路径到 `pose_sequence_debug.preview_images`
#   - 默认保存到 `output/debug/grasp_preview/`
#   - 允许参数控制是否截图，例如 `capture_images: bool = False`
#
# - [ ] 返回结构整理
#   - 新增统一字段 `pose_sequence_debug`
#   - 保留现有 `candidate_debug/pregrasp_qpos/grasp_qpos/preview_pose_sequence`
#   - 所有给 LLM 的字段尽量 JSON-friendly
def preview_grasp_object_pose_sequence(
    env: UnisisBaseEnv,
    object_name: str,
    *,
    grasp_kwargs: dict[str, Any] | None = None,
    hold_steps: int = 120,
    restore_steps: int = 1,
    restore: bool = True,
) -> dict[str, Any]:
    """Temporarily snap the robot to grasp preview poses, then restore state.

    This debug helper first calls ``grasp_object(..., preview=True)`` to compute
    the selected grasp candidate and hand poses without executing motion. It
    then solves IK for the pregrasp and grasp poses, directly sets robot DOFs to
    each pose for viewer inspection, and restores the backend state captured
    before preview.
    """

    from ..api.primitives.grasp import grasp_object

    snapshot = env.sim.get_backend_state()
    robot_adapter = env.require_robot_adapter()
    qpos_sequence: dict[str, np.ndarray] = {}
    pose_sequence_debug: dict[str, Any] = {}
    restored = False
    try:
        result = grasp_object(
            env,
            object_name,
            grasp_kwargs=grasp_kwargs,
            preview=True,
        )
        current_qpos = robot_adapter.get_current_qpos()
        pregrasp_qpos = robot_adapter.solve_ik_to_pose(
            target_pos=result["pregrasp_pos"],
            target_quat=result["pregrasp_quat"],
            init_qpos=current_qpos if current_qpos.size else None,
        )
        _set_robot_motion_qpos(env, robot_adapter, pregrasp_qpos)
        qpos_sequence["pregrasp_qpos"] = np.asarray(
            pregrasp_qpos, dtype=np.float64
        ).reshape(-1)
        env.step(max(0, int(hold_steps)))
        pose_sequence_debug["pregrasp"] = _ee_pose_debug(
            robot_adapter,
            target_pos=result["pregrasp_pos"],
            target_quat=result["pregrasp_quat"],
        )

        grasp_qpos = robot_adapter.solve_ik_to_pose(
            target_pos=result["grasp_pos"],
            target_quat=result["grasp_quat"],
            init_qpos=pregrasp_qpos,
        )
        _set_robot_motion_qpos(env, robot_adapter, grasp_qpos)
        qpos_sequence["grasp_qpos"] = np.asarray(grasp_qpos, dtype=np.float64).reshape(
            -1
        )
        env.step(max(0, int(hold_steps)))
        pose_sequence_debug["grasp"] = _ee_pose_debug(
            robot_adapter,
            target_pos=result["grasp_pos"],
            target_quat=result["grasp_quat"],
        )

        result.update(qpos_sequence)
        result["pose_sequence_debug"] = pose_sequence_debug
        result["preview_pose_sequence"] = {
            "object_name": object_name,
            "hold_steps": int(hold_steps),
            "restore_steps": int(restore_steps),
            "visited_pregrasp": True,
            "visited_grasp": True,
            "restored": False,
        }
        return result
    finally:
        if restore:
            env.sim.reset_backend_state(snapshot)
            restored = True
            if restore_steps > 0:
                env.step(int(restore_steps))
        # The returned dict is unavailable if an exception was raised before
        # assignment, but the restoration still matters for interactive use.
        if "result" in locals() and "preview_pose_sequence" in result:
            result["preview_pose_sequence"]["restored"] = restored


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


def _set_robot_motion_qpos(
    env: UnisisBaseEnv,
    robot_adapter: Any,
    qpos: Any,
) -> None:
    qpos_arr = np.asarray(qpos, dtype=np.float64).reshape(-1)
    motion_joint_indices = robot_adapter.get_motion_joint_indices()
    robot_entity = robot_adapter.robot_entity
    if motion_joint_indices:
        max_index = max(motion_joint_indices)
        if qpos_arr.size > max_index:
            qpos_arr = qpos_arr[motion_joint_indices]
        elif qpos_arr.size != len(motion_joint_indices):
            raise ValueError(
                "IK qpos shape is incompatible with robot motion joint indices: "
                f"qpos size={qpos_arr.size}, motion joints={len(motion_joint_indices)}."
            )
        robot_entity.set_dofs_position(qpos_arr, motion_joint_indices)
        robot_adapter.get_backend_robot().control_dofs_position(
            qpos_arr,
            motion_joint_indices,
        )
    else:
        robot_entity.set_dofs_position(qpos_arr)
        robot_adapter.get_backend_robot().control_dofs_position(qpos_arr)
    if hasattr(robot_entity, "zero_all_dofs_velocity"):
        robot_entity.zero_all_dofs_velocity()
    scene = env.sim.get_scene()
    if scene is not None and hasattr(scene, "visualizer"):
        visualizer = getattr(scene, "visualizer", None)
        if hasattr(visualizer, "update"):
            visualizer.update()


def _ee_pose_debug(
    robot_adapter: Any,
    *,
    target_pos: Any,
    target_quat: Any,
) -> dict[str, Any]:
    actual_pos, actual_quat = robot_adapter.get_ee_pose()
    target_pos_arr = np.asarray(target_pos, dtype=np.float64).reshape(-1)
    target_quat_arr = np.asarray(target_quat, dtype=np.float64).reshape(-1)
    actual_pos_arr = np.asarray(actual_pos, dtype=np.float64).reshape(-1)
    actual_quat_arr = np.asarray(actual_quat, dtype=np.float64).reshape(-1)
    pos_err = actual_pos_arr - target_pos_arr
    return {
        "target_ee_pose": {
            "pos": target_pos_arr.tolist(),
            "quat": target_quat_arr.tolist(),
        },
        "actual_ee_pose": {
            "pos": actual_pos_arr.tolist(),
            "quat": actual_quat_arr.tolist(),
        },
        "pose_error": {
            "pos_err": pos_err.tolist(),
            "pos_err_norm_m": float(np.linalg.norm(pos_err)),
            "rot_err_deg": _quat_angular_error_deg(
                target_quat_arr,
                actual_quat_arr,
            ),
        },
    }


def _quat_angular_error_deg(target_quat: Any, actual_quat: Any) -> float:
    target_rot = quat_to_rotmat_wxyz(target_quat)
    actual_rot = quat_to_rotmat_wxyz(actual_quat)
    relative_rot = target_rot.T @ actual_rot
    trace = float(np.trace(relative_rot))
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cos_theta)))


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
