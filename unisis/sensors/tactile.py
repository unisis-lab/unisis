"""
Tactile sensor layout helpers: generate probe positions for grid-on-plane and hemisphere.
Used with add_entity_sensor(entity, {"type": "tactile", "layout": "grid_on_plane", ...}).
Pure NumPy; no backend dependency.
"""

import numpy as np


def _orthogonals(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two orthonormal vectors in the plane perpendicular to normal (shape 3,)."""
    a = np.asarray(normal, dtype=np.float64).ravel()
    n_norm = np.linalg.norm(a)
    if n_norm < 1e-10:
        raise ValueError("normal must be non-zero")
    a = a / n_norm
    if np.abs(a[1]) < 0.5:
        b = np.array([-a[0] * a[1], 1.0 - a[1] ** 2, -a[2] * a[1]], dtype=np.float64)
    else:
        b = np.array([-a[0] * a[2], -a[1] * a[2], 1.0 - a[2] ** 2], dtype=np.float64)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    return b, c


def grid_on_plane(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    normal: tuple[float, float, float],
    nx: int,
    ny: int,
) -> np.ndarray:
    """
    Build an nx-by-ny grid of points on the plane defined by bounds and normal.

    Args:
        lo: Lower bound (x, y, z) of the planar region.
        hi: Upper bound (x, y, z) of the planar region.
        normal: Plane normal vector (will be normalized).
        nx: Number of points along the first tangent direction.
        ny: Number of points along the second tangent direction.

    Returns:
        Grid of shape (ny, nx, 3) in link-local frame. Can be flattened to (ny*nx, 3)
        for probe_local_pos when needed.
    """
    lo = np.asarray(lo, dtype=np.float64).ravel()[:3]
    hi = np.asarray(hi, dtype=np.float64).ravel()[:3]
    normal = np.asarray(normal, dtype=np.float64).ravel()[:3]
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-10:
        raise ValueError("normal must be non-zero")
    normal = normal / n_norm
    t0, t1 = _orthogonals(normal)
    rot = np.stack((t0, t1, normal), axis=0)
    bounds = np.stack((lo, hi), axis=1)
    (lo_u, hi_u), (lo_v, hi_v), (lo_w, hi_w) = rot @ bounds
    plane_w = 0.5 * (lo_w + hi_w)
    u_vals = np.linspace(lo_u, hi_u, num=nx, dtype=np.float64)
    v_vals = np.linspace(lo_v, hi_v, num=ny, dtype=np.float64)
    vv, uu = np.meshgrid(v_vals, u_vals, indexing="ij")
    grid = (
        t0 * np.expand_dims(uu, axis=-1)
        + t1 * np.expand_dims(vv, axis=-1)
        + normal * plane_w
    )
    return grid


def hemisphere(
    radius: float,
    n_theta: int,
    n_phi: int,
    lower: bool = True,
) -> np.ndarray:
    """
    Build points on a hemisphere surface (spherical coordinates).

    Args:
        radius: Sphere radius (e.g. pusher radius).
        n_theta: Number of polar samples (e.g. theta from pi/2 to pi for lower).
        n_phi: Number of azimuthal samples (0 to 2*pi).
        lower: If True, lower hemisphere (theta in [pi/2, pi]); else upper.

    Returns:
        Array of shape (n_theta * n_phi, 3) in link-local frame. Each row is (x, y, z).
    """
    if lower:
        theta = np.linspace(np.pi / 2, np.pi, n_theta, endpoint=False)
    else:
        theta = np.linspace(0, np.pi / 2, n_theta, endpoint=False)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    theta, phi = np.meshgrid(theta, phi, indexing="ij")
    theta = theta.ravel()
    phi = phi.ravel()
    x = radius * np.sin(theta) * np.cos(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(theta)
    return np.stack([x, y, z], axis=-1).astype(np.float64)
