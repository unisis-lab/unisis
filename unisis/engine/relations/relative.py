"""
Relative Position and Orientation Checks

Provides functions for calculating relative positions and orientations between objects:
- Relative position in local coordinates
- Relative orientation
- Parallel/alignment checks
All functions calculate relative relationships at the current simulation state.
"""

from typing import Union

import numpy as np
import torch

from unisis.engine.relations.utils import get_entity_center


def _get_gu():
    """Lazy import genesis.utils.geom (avoid loading when --backend mujoco)."""
    import genesis.utils.geom as gu

    return gu


def get_relative_position(entity_a, entity_b, scene, envs_idx=None):
    """
    Get the position of entity A relative to entity B (in B's local coordinate frame).

    Args:
        entity_a: Entity A
        entity_b: Entity B (reference frame)
        scene: Scene object
        envs_idx: Environment indices (optional)

    Returns:
        np.ndarray: 3D position vector [x, y, z] in B's local frame
    """
    # Get positions and orientations
    pos_a = get_entity_center(entity_a, scene, envs_idx)
    pos_b = get_entity_center(entity_b, scene, envs_idx)

    # Get quaternion of entity B (Genesis uses [w, x, y, z] format)
    if hasattr(entity_b, "get_quat"):
        quat_b = entity_b.get_quat(envs_idx=envs_idx)
        if isinstance(quat_b, torch.Tensor):
            quat_b = quat_b.cpu().numpy()
        if quat_b.ndim == 2:
            quat_b = quat_b[0]
        # Ensure it's a 1D array
        quat_b = np.array(quat_b, dtype=np.float64).flatten()
    else:
        # Default: no rotation [w, x, y, z]
        quat_b = np.array([1, 0, 0, 0], dtype=np.float64)

    # Calculate relative position in world frame
    rel_pos_world = pos_a - pos_b

    # Transform to B's local frame
    # Inverse transform: rotate by inverse quaternion
    gu = _get_gu()
    quat_b_inv = gu.inv_quat(quat_b)
    rel_pos_local = gu.transform_by_quat(rel_pos_world, quat_b_inv)

    return np.array(rel_pos_local, dtype=np.float64)


def get_relative_orientation(entity_a, entity_b, scene, envs_idx=None, as_euler=False):
    """
    Get the orientation of entity A relative to entity B.

    Args:
        entity_a: Entity A
        entity_b: Entity B (reference frame)
        scene: Scene object
        envs_idx: Environment indices (optional)
        as_euler: If True, return Euler angles; if False, return quaternion

    Returns:
        np.ndarray: Quaternion [w, x, y, z] or Euler angles [roll, pitch, yaw]
    """
    # Get quaternions (Genesis uses [w, x, y, z] format)
    if hasattr(entity_a, "get_quat"):
        quat_a = entity_a.get_quat(envs_idx=envs_idx)
        if isinstance(quat_a, torch.Tensor):
            quat_a = quat_a.cpu().numpy()
        if quat_a.ndim == 2:
            quat_a = quat_a[0]
        quat_a = np.array(quat_a, dtype=np.float64).flatten()
    else:
        quat_a = np.array([1, 0, 0, 0], dtype=np.float64)

    if hasattr(entity_b, "get_quat"):
        quat_b = entity_b.get_quat(envs_idx=envs_idx)
        if isinstance(quat_b, torch.Tensor):
            quat_b = quat_b.cpu().numpy()
        if quat_b.ndim == 2:
            quat_b = quat_b[0]
        quat_b = np.array(quat_b, dtype=np.float64).flatten()
    else:
        quat_b = np.array([1, 0, 0, 0], dtype=np.float64)

    # Calculate relative orientation: quat_a relative to quat_b
    # rel_quat = quat_b^-1 * quat_a
    gu = _get_gu()
    quat_b_inv = gu.inv_quat(quat_b)
    rel_quat = gu.transform_quat_by_quat(quat_a, quat_b_inv)

    if as_euler:
        # Convert to Euler angles
        euler = gu.quat_to_xyz(rel_quat, rpy=True, degrees=False)
        return np.array(euler, dtype=np.float64)
    else:
        return np.array(rel_quat, dtype=np.float64)


def is_aligned(entity_a, entity_b, scene, axis="z", tolerance=0.1, envs_idx=None):
    """
    Check if two entities are aligned along a specified axis.

    This checks if the centers of the entities are aligned (have similar coordinates)
    along the specified axis, within tolerance.

    Args:
        entity_a: Entity A
        entity_b: Entity B
        scene: Scene object
        axis: Axis to check alignment ('x', 'y', or 'z')
        tolerance: Alignment tolerance
        envs_idx: Environment indices (optional)

    Returns:
        bool: True if entities are aligned along the specified axis, False otherwise
    """
    center_a = get_entity_center(entity_a, scene, envs_idx)
    center_b = get_entity_center(entity_b, scene, envs_idx)

    # Map axis to index
    axis_map = {"x": 0, "y": 1, "z": 2}
    if axis not in axis_map:
        raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'")

    axis_idx = axis_map[axis]

    # Check if centers are aligned along the specified axis
    distance_along_axis = abs(center_a[axis_idx] - center_b[axis_idx])

    return distance_along_axis <= tolerance


def is_parallel(entity_a, entity_b, scene, axis="z", tolerance=0.1, envs_idx=None):
    """
    Check if two entities' specified axes are parallel.

    This checks if the orientation of the specified axis (e.g., z-axis) of entity A
    is parallel to the same axis of entity B.

    Args:
        entity_a: Entity A
        entity_b: Entity B
        scene: Scene object
        axis: Axis to check ('x', 'y', or 'z')
        tolerance: Angular tolerance (in radians)
        envs_idx: Environment indices (optional)

    Returns:
        bool: True if axes are parallel, False otherwise
    """
    # Get quaternions (Genesis uses [w, x, y, z] format)
    if hasattr(entity_a, "get_quat"):
        quat_a = entity_a.get_quat(envs_idx=envs_idx)
        if isinstance(quat_a, torch.Tensor):
            quat_a = quat_a.cpu().numpy()
        if quat_a.ndim == 2:
            quat_a = quat_a[0]
        quat_a = np.array(quat_a, dtype=np.float64).flatten()
    else:
        quat_a = np.array([1, 0, 0, 0], dtype=np.float64)

    if hasattr(entity_b, "get_quat"):
        quat_b = entity_b.get_quat(envs_idx=envs_idx)
        if isinstance(quat_b, torch.Tensor):
            quat_b = quat_b.cpu().numpy()
        if quat_b.ndim == 2:
            quat_b = quat_b[0]
        quat_b = np.array(quat_b, dtype=np.float64).flatten()
    else:
        quat_b = np.array([1, 0, 0, 0], dtype=np.float64)

    # Map axis to direction vector
    axis_map = {
        "x": np.array([1, 0, 0], dtype=np.float64),
        "y": np.array([0, 1, 0], dtype=np.float64),
        "z": np.array([0, 0, 1], dtype=np.float64),
    }
    if axis not in axis_map:
        raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'")

    axis_vec = axis_map[axis]

    # Transform axis vectors to world frame
    gu = _get_gu()
    axis_a_world = gu.transform_by_quat(axis_vec, quat_a)
    axis_b_world = gu.transform_by_quat(axis_vec, quat_b)

    # Normalize
    axis_a_world = axis_a_world / (np.linalg.norm(axis_a_world) + 1e-10)
    axis_b_world = axis_b_world / (np.linalg.norm(axis_b_world) + 1e-10)

    # Check if parallel (dot product should be close to 1 or -1)
    dot_product = np.dot(axis_a_world, axis_b_world)

    # Angle between vectors
    angle = np.arccos(np.clip(abs(dot_product), -1.0, 1.0))

    return angle <= tolerance
