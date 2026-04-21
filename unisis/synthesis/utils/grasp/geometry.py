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


def euler_deg_to_quat_wxyz(euler_xyz_deg) -> np.ndarray:
    euler_xyz_deg = np.asarray(euler_xyz_deg, dtype=np.float64).reshape(-1)
    if euler_xyz_deg.shape != (3,):
        raise ValueError("Euler angles must have shape (3,) in degrees.")

    rx, ry, rz = np.deg2rad(euler_xyz_deg)
    cx, sx = np.cos(rx * 0.5), np.sin(rx * 0.5)
    cy, sy = np.cos(ry * 0.5), np.sin(ry * 0.5)
    cz, sz = np.cos(rz * 0.5), np.sin(rz * 0.5)

    qx = np.array([cx, sx, 0.0, 0.0], dtype=np.float64)
    qy = np.array([cy, 0.0, sy, 0.0], dtype=np.float64)
    qz = np.array([cz, 0.0, 0.0, sz], dtype=np.float64)
    return quat_multiply_wxyz(quat_multiply_wxyz(qx, qy), qz)


def quat_multiply_wxyz(q1, q2) -> np.ndarray:
    w1, x1, y1, z1 = to_numpy(q1).astype(np.float64)
    w2, x2, y2, z2 = to_numpy(q2).astype(np.float64)
    quat = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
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
    transform[:3, 3] = to_numpy(pos).reshape(-1)
    return transform


def invert_transform(transform) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def pose_from_transform(transform) -> tuple[np.ndarray, np.ndarray]:
    transform = np.asarray(transform, dtype=np.float64)
    return transform[:3, 3].copy(), rotmat_to_quat_wxyz(transform[:3, :3])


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
    if hasattr(entity, "get_trimesh"):
        return merge_trimesh(entity.get_trimesh(prefer_visual=prefer_visual))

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
