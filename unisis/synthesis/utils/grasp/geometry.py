from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import trimesh


def _require_trimesh():
    try:
        import trimesh
    except ImportError as exc:
        raise ImportError(
            "grasp geometry utilities require the 'trimesh' package."
        ) from exc
    return trimesh


def to_numpy(array_like) -> np.ndarray:
    if hasattr(array_like, "detach"):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like, dtype=np.float64)


def normalize(vec) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return vec.copy()
    return vec / norm


def quat_to_rotmat_wxyz(quat) -> np.ndarray:
    quat = to_numpy(quat).astype(np.float64)
    quat = quat / np.linalg.norm(quat)
    w, x, y, z = quat
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(rotmat) -> np.ndarray:
    rotmat = np.asarray(rotmat, dtype=np.float64)
    trace = np.trace(rotmat)
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (rotmat[2, 1] - rotmat[1, 2]) / s
        y = (rotmat[0, 2] - rotmat[2, 0]) / s
        z = (rotmat[1, 0] - rotmat[0, 1]) / s
    elif rotmat[0, 0] > rotmat[1, 1] and rotmat[0, 0] > rotmat[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rotmat[0, 0] - rotmat[1, 1] - rotmat[2, 2])
        w = (rotmat[2, 1] - rotmat[1, 2]) / s
        x = 0.25 * s
        y = (rotmat[0, 1] + rotmat[1, 0]) / s
        z = (rotmat[0, 2] + rotmat[2, 0]) / s
    elif rotmat[1, 1] > rotmat[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rotmat[1, 1] - rotmat[0, 0] - rotmat[2, 2])
        w = (rotmat[0, 2] - rotmat[2, 0]) / s
        x = (rotmat[0, 1] + rotmat[1, 0]) / s
        y = 0.25 * s
        z = (rotmat[1, 2] + rotmat[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + rotmat[2, 2] - rotmat[0, 0] - rotmat[1, 1])
        w = (rotmat[1, 0] - rotmat[0, 1]) / s
        x = (rotmat[0, 2] + rotmat[2, 0]) / s
        y = (rotmat[1, 2] + rotmat[2, 1]) / s
        z = 0.25 * s

    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    if quat[0] < 0.0:
        quat *= -1.0
    return quat


def build_hand_rotmat(approach_axis, close_axis) -> np.ndarray:
    approach_axis = normalize(approach_axis)
    close_axis = normalize(
        close_axis - approach_axis * np.dot(close_axis, approach_axis)
    )
    hand_x_axis = normalize(np.cross(close_axis, approach_axis))
    return np.column_stack([hand_x_axis, close_axis, approach_axis])


def make_transform(pos, quat_wxyz) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quat_to_rotmat_wxyz(quat_wxyz)
    transform[:3, 3] = np.asarray(pos, dtype=np.float64)
    return transform


def transform_point(pos, quat_wxyz, point) -> np.ndarray:
    rotmat = quat_to_rotmat_wxyz(quat_wxyz)
    return np.asarray(pos, dtype=np.float64) + rotmat @ np.asarray(
        point, dtype=np.float64
    )


def transform_dir(quat_wxyz, vec) -> np.ndarray:
    rotmat = quat_to_rotmat_wxyz(quat_wxyz)
    return rotmat @ np.asarray(vec, dtype=np.float64)


def transform_quat(parent_quat_wxyz, local_quat_wxyz) -> np.ndarray:
    world_rot = quat_to_rotmat_wxyz(parent_quat_wxyz) @ quat_to_rotmat_wxyz(
        local_quat_wxyz
    )
    return rotmat_to_quat_wxyz(world_rot)


def merge_trimesh(mesh) -> Any:
    trimesh = _require_trimesh()
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(mesh)!r}")
    return mesh.copy()


def extract_entity_trimesh(entity, prefer_visual: bool = True) -> Any:
    trimesh = _require_trimesh()
    geom_list = list(
        entity.vgeoms if prefer_visual and len(entity.vgeoms) > 0 else entity.geoms
    )
    if not geom_list:
        raise ValueError("Entity has no geoms to extract a mesh from.")

    meshes = []
    for geom in geom_list:
        mesh = merge_trimesh(geom.get_trimesh())
        mesh.apply_transform(make_transform(geom.init_pos, geom.init_quat))
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes)
