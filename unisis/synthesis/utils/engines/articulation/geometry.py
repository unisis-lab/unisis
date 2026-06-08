from __future__ import annotations

from typing import Any

import numpy as np

from ..grasp.geometry import (
    build_hand_rotmat,
    extract_entity_trimesh,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
    to_numpy,
    transform_dir,
    transform_point,
)

_AXIS_ALIASES = {
    "+x": np.array([1.0, 0.0, 0.0]),
    "-x": np.array([-1.0, 0.0, 0.0]),
    "+y": np.array([0.0, 1.0, 0.0]),
    "-y": np.array([0.0, -1.0, 0.0]),
    "+z": np.array([0.0, 0.0, 1.0]),
    "-z": np.array([0.0, 0.0, -1.0]),
}
_WORLD_CLOSING_AXES = {
    "world_x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "world_y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
}


def parse_direction_vector(direction: Any, *, frame: str) -> np.ndarray:
    if isinstance(direction, str):
        key = direction.strip().lower()
        if key not in _AXIS_ALIASES:
            raise ValueError(
                f"Unsupported direction string {direction!r}. "
                f"Use one of {sorted(_AXIS_ALIASES)}."
            )
        return _AXIS_ALIASES[key].copy()

    vec = to_numpy(direction).astype(np.float64).reshape(-1)
    if vec.shape != (3,):
        raise ValueError("direction must have shape (3,) or be an axis alias string.")
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        raise ValueError("direction must be non-zero.")
    vec /= norm
    if frame not in {"world", "link"}:
        raise ValueError("frame must be 'world' or 'link'.")
    return vec


def direction_to_world(
    direction: Any,
    *,
    frame: str,
    link_pos: np.ndarray,
    link_quat: np.ndarray,
) -> tuple[np.ndarray, str]:
    vec = parse_direction_vector(direction, frame=frame)
    if frame == "link":
        vec = normalize(transform_dir(link_quat, vec))
        return vec, "explicit_link"
    return vec, "explicit_world"


def infer_push_direction_from_joints(
    entity: Any,
    link_name: str,
    *,
    link_pos: np.ndarray,
    link_quat: np.ndarray,
) -> tuple[np.ndarray, str] | None:
    if not hasattr(entity, "get_link_joints"):
        return None

    connected = entity.get_link_joints(link_name)
    for joint in connected:
        axis = joint.get("anchor_axis")
        if axis is None:
            continue
        axis_local = to_numpy(axis).astype(np.float64).reshape(-1)
        if axis_local.shape != (3,):
            continue
        axis_world = normalize(transform_dir(link_quat, axis_local))
        return axis_world, f"joint:{joint.get('name', 'unknown')}"

    for joint in connected:
        name = str(joint.get("name", ""))
        if not hasattr(entity, "get_joint"):
            continue
        joint_obj = entity.get_joint(name)
        if joint_obj is None:
            continue
        axis = None
        if isinstance(joint_obj, dict):
            axis = joint_obj.get("anchor_axis")
        elif hasattr(joint_obj, "get_anchor_axis"):
            try:
                axis = joint_obj.get_anchor_axis()
                if hasattr(axis, "cpu"):
                    axis = axis.cpu()
                if hasattr(axis, "numpy"):
                    axis = axis.numpy()
                axis = np.asarray(axis, dtype=np.float64).reshape(-1)[:3]
            except Exception:
                axis = None
        if axis is None:
            continue
        axis_local = to_numpy(axis).astype(np.float64).reshape(-1)
        if axis_local.shape != (3,):
            continue
        axis_world = normalize(transform_dir(link_quat, axis_local))
        return axis_world, f"joint:{name}"

    return None


def infer_push_direction_from_mesh(
    link_mesh_entity: Any,
    *,
    link_pos: np.ndarray,
    link_quat: np.ndarray,
) -> tuple[np.ndarray, str]:
    mesh = merge_trimesh(extract_entity_trimesh(link_mesh_entity, prefer_visual=False))
    vertices = to_numpy(mesh.vertices).astype(np.float64)
    if vertices.size == 0:
        fallback = normalize(transform_dir(link_quat, np.array([0.0, 1.0, 0.0])))
        return fallback, "link_frame_fallback"

    vertices_world = np.array(
        [transform_point(link_pos, link_quat, vertex) for vertex in vertices],
        dtype=np.float64,
    )
    centered = vertices_world - np.mean(vertices_world, axis=0)
    if centered.shape[0] < 3:
        fallback = normalize(transform_dir(link_quat, np.array([0.0, 1.0, 0.0])))
        return fallback, "link_frame_fallback"

    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = normalize(vh[0])
    return axis, "mesh_pca"


def resolve_push_direction(
    entity: Any,
    link_name: str,
    link_mesh_entity: Any,
    *,
    direction: Any | None,
    frame: str,
) -> tuple[np.ndarray, str]:
    link_pos = to_numpy(entity.get_link_pose(link_name)[0]).reshape(-1)
    link_quat = to_numpy(entity.get_link_pose(link_name)[1]).reshape(-1)

    if direction is not None:
        return direction_to_world(
            direction,
            frame=frame,
            link_pos=link_pos,
            link_quat=link_quat,
        )

    inferred = infer_push_direction_from_joints(
        entity,
        link_name,
        link_pos=link_pos,
        link_quat=link_quat,
    )
    if inferred is not None:
        return inferred

    return infer_push_direction_from_mesh(
        link_mesh_entity,
        link_pos=link_pos,
        link_quat=link_quat,
    )


def rotate_vector_about_axis(
    vec: Any, *, axis: np.ndarray, angle_deg: float
) -> np.ndarray:
    vec = to_numpy(vec).astype(np.float64).reshape(3)
    axis_unit = normalize(axis)
    angle_rad = np.deg2rad(float(angle_deg))
    return (
        vec * np.cos(angle_rad)
        + np.cross(axis_unit, vec) * np.sin(angle_rad)
        + axis_unit * float(np.dot(axis_unit, vec)) * (1.0 - np.cos(angle_rad))
    )


def rotation_matrix_about_axis(axis: Any, angle_rad: float) -> np.ndarray:
    axis_unit = normalize(to_numpy(axis).astype(np.float64).reshape(3))
    if np.linalg.norm(axis_unit) < 1e-8:
        raise ValueError("rotation axis must be non-zero.")
    x, y, z = axis_unit
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    one_minus_c = 1.0 - c
    return np.array(
        [
            [
                c + x * x * one_minus_c,
                x * y * one_minus_c - z * s,
                x * z * one_minus_c + y * s,
            ],
            [
                y * x * one_minus_c + z * s,
                c + y * y * one_minus_c,
                y * z * one_minus_c - x * s,
            ],
            [
                z * x * one_minus_c - y * s,
                z * y * one_minus_c + x * s,
                c + z * z * one_minus_c,
            ],
        ],
        dtype=np.float64,
    )


def rotate_point_about_axis(
    point: Any,
    *,
    axis_point: Any,
    axis: Any,
    angle_rad: float,
) -> np.ndarray:
    point_arr = to_numpy(point).astype(np.float64).reshape(3)
    axis_point_arr = to_numpy(axis_point).astype(np.float64).reshape(3)
    rot = rotation_matrix_about_axis(axis, angle_rad)
    return axis_point_arr + rot @ (point_arr - axis_point_arr)


def resolve_closing_axis(
    closing_axis: Any | None,
    *,
    push_direction: np.ndarray,
    approach_axis: np.ndarray,
    link_quat: np.ndarray,
    frame: str = "world",
) -> tuple[np.ndarray, str]:
    """Resolve the gripper closing axis (2nd column of the hand rotmat)."""
    approach_axis = normalize(approach_axis)

    if closing_axis is None or (
        isinstance(closing_axis, str)
        and closing_axis.strip().lower() in {"push", "along_push"}
    ):
        horizontal = push_direction - approach_axis * float(
            np.dot(push_direction, approach_axis)
        )
        if np.linalg.norm(horizontal) < 1e-6:
            horizontal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return normalize(horizontal), "along_push"

    if isinstance(closing_axis, str):
        key = closing_axis.strip().lower()
        if key in _WORLD_CLOSING_AXES:
            axis_vec = _WORLD_CLOSING_AXES[key].copy()
            axis_vec = axis_vec - approach_axis * float(np.dot(axis_vec, approach_axis))
            if np.linalg.norm(axis_vec) < 1e-6:
                raise ValueError(
                    f"closing_axis {closing_axis!r} is parallel to the approach axis."
                )
            return normalize(axis_vec), key

    axis_vec = parse_direction_vector(closing_axis, frame=frame)
    if frame == "link":
        axis_vec = normalize(transform_dir(link_quat, axis_vec))
    axis_vec = axis_vec - approach_axis * float(np.dot(axis_vec, approach_axis))
    if np.linalg.norm(axis_vec) < 1e-6:
        raise ValueError("closing_axis is parallel to the approach axis.")
    return normalize(axis_vec), "explicit"


def pick_contact_point(
    link_mesh_entity: Any,
    *,
    link_pos: np.ndarray,
    link_quat: np.ndarray,
    push_direction: np.ndarray,
    contact_point: Any | None = None,
    face_percentile: float = 15.0,
) -> tuple[np.ndarray, str]:
    """Pick a point on the face from which the end-effector applies the push.

    The hand sits at ``contact - push_direction * offset``, so contact must lie on
    the upstream face (minimum projection along ``push_direction``), not the far
    side picked by ``argmax(dot, push_direction)``.
    """
    if contact_point is not None:
        return (
            to_numpy(contact_point).astype(np.float64).reshape(3),
            "explicit",
        )

    mesh = merge_trimesh(extract_entity_trimesh(link_mesh_entity, prefer_visual=False))
    vertices = to_numpy(mesh.vertices).astype(np.float64)
    if vertices.size == 0:
        raise ValueError(
            "Cannot pick a push contact point from an empty link mesh; "
            "provide articulation_engine.push context['contact_point']."
        )

    vertices_world = np.array(
        [transform_point(link_pos, link_quat, vertex) for vertex in vertices],
        dtype=np.float64,
    )
    direction = normalize(push_direction)
    scores = vertices_world @ direction
    percentile = float(np.clip(face_percentile, 1.0, 49.0))
    threshold = float(np.percentile(scores, percentile))
    face_vertices = vertices_world[scores <= threshold]
    if face_vertices.shape[0] == 0:
        face_vertices = vertices_world
    return np.mean(face_vertices, axis=0), "push_face_centroid"


def _project_perpendicular(vec: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis = normalize(axis)
    out = vec - axis * float(np.dot(vec, axis))
    norm = float(np.linalg.norm(out))
    if norm < 1e-8:
        raise ValueError("Vector is parallel to the reference axis.")
    return out / norm


def hand_pose_for_push(
    contact_point: np.ndarray,
    push_direction: np.ndarray,
    *,
    offset: float,
    approach_style: str = "along_push",
    approach_axis_override: np.ndarray | None = None,
    closing_axis: Any | None = None,
    closing_axis_frame: str = "world",
    closing_axis_angle_deg: float = 0.0,
    closing_axis_rotation_deg: float = 0.0,
    link_quat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a pre-contact push-center pose; Cartesian push follows ``push_direction``.

    Returned position is the fingertip-middle alignment point on the push axis
    (same convention as grasp ``GraspCandidate.pos``). Callers convert it to an
    EE target via ``RobotAdapter.grasp_center_to_hand_pose``.

    Hand frame columns match ``build_hand_rotmat``: X = cross(close, approach),
    Y = close (gripper closing / jaw axis), Z = approach (fingertip advance axis).

    Pre-contact ``push_center_pos`` always retreats along ``push_direction``
    (``along_push``: ``contact - push * offset``). The approach axis used for
    orientation may differ when ``approach_axis_override`` is set (e.g. tilt
    fingertips between world -X and -Z while ``execute`` still pushes along
    ``push_direction``).

    Default ``along_push`` also sets approach = ``push_direction``. Optional
    ``above`` uses world -Z approach and ``contact + (0,0,offset)``.

    ``closing_axis`` is the jaw-opening direction (must be ⊥ approach). Default
    ``along_push`` projects ``push_direction`` into that plane. Then:

    - ``closing_axis_angle_deg``: rotate closing about approach (in-plane yaw
      of finger orientation, same idea as ``local_aabb_approach_rotation_deg``).
    - ``closing_axis_rotation_deg``: rotate approach about closing (roll about
      the finger axis while keeping closing fixed).
    """
    direction = normalize(push_direction)
    style = str(approach_style).strip().lower()
    link_quat = (
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if link_quat is None
        else to_numpy(link_quat).astype(np.float64).reshape(4)
    )

    if style == "along_push":
        approach_axis = direction.copy()
        push_center_pos = contact_point - direction * float(offset)
    elif style == "above":
        approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        push_center_pos = contact_point + np.array(
            [0.0, 0.0, float(offset)], dtype=np.float64
        )
    else:
        raise ValueError(
            f"hand_pose_for_push approach_style must be 'above' or 'along_push', got {approach_style!r}."
        )

    if approach_axis_override is not None:
        approach_axis = normalize(
            to_numpy(approach_axis_override).astype(np.float64).reshape(3)
        )

    close_axis, closing_source = resolve_closing_axis(
        closing_axis,
        push_direction=direction,
        approach_axis=approach_axis,
        link_quat=link_quat,
        frame=str(closing_axis_frame).lower(),
    )
    close_axis = _project_perpendicular(close_axis, approach_axis)

    axis_angle_deg = float(closing_axis_angle_deg)
    if abs(axis_angle_deg) > 1e-8:
        close_axis = rotate_vector_about_axis(
            close_axis,
            axis=approach_axis,
            angle_deg=axis_angle_deg,
        )
        close_axis = _project_perpendicular(close_axis, approach_axis)

    approach_for_rot = approach_axis.copy()
    roll_deg = float(closing_axis_rotation_deg)
    if abs(roll_deg) > 1e-8:
        approach_for_rot = rotate_vector_about_axis(
            approach_for_rot,
            axis=close_axis,
            angle_deg=roll_deg,
        )
        approach_for_rot = normalize(approach_for_rot)

    hand_rot = build_hand_rotmat(approach_for_rot, close_axis)
    hand_quat = rotmat_to_quat_wxyz(hand_rot)
    pose_metadata = {
        "approach_style": style,
        "approach_axis": approach_for_rot.tolist(),
        "closing_axis_source": closing_source,
        "closing_axis_angle_deg": axis_angle_deg,
        "closing_axis_rotation_deg": roll_deg,
    }
    if approach_axis_override is not None:
        pose_metadata["approach_axis_override"] = True
    return push_center_pos, hand_quat, pose_metadata
