from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    build_hand_rotmat,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
)
from .models import GraspCandidate, GraspContext


@dataclass(frozen=True)
class _SliceProfile:
    height: float
    outer_points: np.ndarray
    center: np.ndarray
    outer_radius: float
    inner_radius: float | None
    contour_count: int


class RimGraspEngine(BaseGraspEngine):
    """Generate grasp candidates around the open rim of cup/bowl-like meshes."""

    name = "rim"

    @classmethod
    def allowed_call_keys(cls) -> set[str]:
        return {
            "rim_approach_mode",
            "rim_axis",
            "rim_candidate_count",
            "rim_depth",
            "rim_fixed_width",
            "rim_min_points",
            "rim_outset",
            "rim_radius_ratio",
            "rim_slice_band",
            "rim_slice_count",
            "rim_start_angle_deg",
            "rim_top_fraction",
            "rim_width_clearance",
        }

    def _generate_raw_candidates(
        self,
        mesh,
        common_context: GraspContext,
        private_context: dict[str, object] | None = None,
    ) -> list[GraspCandidate]:
        private_context = dict(private_context or {})
        mesh = merge_trimesh(mesh)
        if mesh.faces.shape[0] == 0 or mesh.vertices.shape[0] < 8:
            return []

        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        finite_mask = np.all(np.isfinite(vertices), axis=1)
        vertices = vertices[finite_mask]
        if vertices.shape[0] < 8:
            return []

        axis = _resolve_rim_axis(private_context.get("rim_axis"), vertices)
        axis_point = np.mean(vertices, axis=0)
        basis_u, basis_v = _orthonormal_plane_basis(axis)

        slice_count = max(8, int(private_context.get("rim_slice_count", 48)))
        top_fraction = float(private_context.get("rim_top_fraction", 0.45))
        top_fraction = float(np.clip(top_fraction, 0.05, 1.0))
        rim_radius_ratio = float(private_context.get("rim_radius_ratio", 0.82))
        rim_radius_ratio = float(np.clip(rim_radius_ratio, 0.1, 1.0))
        min_points = max(4, int(private_context.get("rim_min_points", 8)))

        heights = (vertices - axis_point) @ axis
        min_height = float(np.min(heights))
        max_height = float(np.max(heights))
        height_span = max_height - min_height
        if height_span < 1e-6:
            return []

        default_band = height_span / max(slice_count - 1, 1) * 0.75
        slice_band = float(private_context.get("rim_slice_band", default_band))
        profiles = _build_slice_profiles(
            mesh=mesh,
            vertices=vertices,
            vertex_heights=heights,
            axis=axis,
            axis_point=axis_point,
            basis_u=basis_u,
            basis_v=basis_v,
            min_height=min_height,
            max_height=max_height,
            slice_count=slice_count,
            slice_band=slice_band,
            min_points=min_points,
        )
        selected = _select_rim_profile(
            profiles,
            min_height=min_height,
            height_span=height_span,
            top_fraction=top_fraction,
            radius_ratio=rim_radius_ratio,
        )
        if selected is None:
            return []

        center, radius = _fit_rim_circle(
            selected.outer_points,
            axis_point=axis_point,
            axis=axis,
            basis_u=basis_u,
            basis_v=basis_v,
        )
        if radius <= 1e-6:
            return []

        candidate_count = max(1, int(private_context.get("rim_candidate_count", 16)))
        start_angle = np.deg2rad(float(private_context.get("rim_start_angle_deg", 0.0)))
        outset = float(private_context.get("rim_outset", 0.006))
        depth = float(private_context.get("rim_depth", 0.01))
        fixed_width = float(private_context.get("rim_fixed_width", 0.025))
        width_clearance = float(
            private_context.get("rim_width_clearance", common_context.width_clearance)
        )
        approach_mode = str(private_context.get("rim_approach_mode", "top_down"))
        approach_mode = approach_mode.strip().lower()
        if approach_mode not in {"top_down", "side", "angled"}:
            raise ValueError(
                "RimGraspEngine rim_approach_mode must be one of "
                "'top_down', 'side', or 'angled'."
            )

        if selected.inner_radius is not None and selected.inner_radius < radius:
            width_base = max(radius - selected.inner_radius, 0.0)
        else:
            width_base = fixed_width
        width = float(
            np.clip(
                width_base + width_clearance,
                common_context.min_gripper_width,
                common_context.max_gripper_width,
            )
        )

        candidates: list[GraspCandidate] = []
        for candidate_idx in range(candidate_count):
            theta = start_angle + 2.0 * np.pi * candidate_idx / candidate_count
            radial = normalize(np.cos(theta) * basis_u + np.sin(theta) * basis_v)
            tangent = normalize(np.cross(axis, radial))
            if np.linalg.norm(tangent) < 1e-8:
                continue

            grasp_center = center + radial * (radius + outset) - axis * depth
            if approach_mode == "top_down":
                approach_axis = -axis
                closing_axis = radial
            elif approach_mode == "side":
                approach_axis = -radial
                closing_axis = axis
            else:
                approach_axis = normalize(-axis - radial)
                closing_axis = tangent

            hand_rotmat = build_hand_rotmat(approach_axis, closing_axis)
            hand_quat = rotmat_to_quat_wxyz(hand_rotmat)
            height_score = (selected.height - min_height) / max(height_span, 1e-6)
            score = float(1.0 + 0.25 * height_score)

            candidates.append(
                GraspCandidate(
                    pos=grasp_center,
                    rot=hand_quat,
                    width=width,
                    score=score,
                    source=self.name,
                    label=f"rim_{candidate_idx:02d}",
                    pregrasp_pos=grasp_center
                    - approach_axis * common_context.pregrasp_offset,
                    approach_axis=approach_axis,
                    closing_axis=normalize(closing_axis),
                    metadata={
                        "approach_mode": approach_mode,
                        "axis": axis,
                        "axis_point": axis_point,
                        "rim_height": selected.height,
                        "rim_center": center,
                        "rim_radius": radius,
                        "rim_inner_radius": selected.inner_radius,
                        "rim_outer_radius": selected.outer_radius,
                        "rim_width_base": width_base,
                        "rim_outset": outset,
                        "rim_depth": depth,
                        "rim_candidate_angle_rad": theta,
                        "rim_contour_count": selected.contour_count,
                        "rim_point_count": int(selected.outer_points.shape[0]),
                    },
                )
            )
        return candidates


def _resolve_rim_axis(axis_spec: object, vertices: np.ndarray) -> np.ndarray:
    if axis_spec is None or str(axis_spec).strip().lower() == "auto":
        return _estimate_container_axis(vertices)
    return _parse_axis(axis_spec, "RimGraspEngine rim_axis")


def _parse_axis(axis_spec: object, error_prefix: str) -> np.ndarray:
    if isinstance(axis_spec, str):
        key = axis_spec.strip().lower()
        axis_by_key = {
            "+x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "-x": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
            "+y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "-y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
            "+z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "-z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
        }
        if key not in axis_by_key:
            raise ValueError(
                f"{error_prefix} string must be 'auto', '+x', '-x', '+y', '-y', '+z', or '-z'."
            )
        return axis_by_key[key]

    axis = np.asarray(axis_spec, dtype=np.float64).reshape(-1)
    if axis.shape != (3,):
        raise ValueError(f"{error_prefix} must have shape (3,).")
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError(f"{error_prefix} must be non-zero.")
    return axis / norm


def _estimate_container_axis(vertices: np.ndarray) -> np.ndarray:
    centered = vertices - np.mean(vertices, axis=0)
    covariance = centered.T @ centered / max(vertices.shape[0] - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)
    eigenvectors = eigenvectors[:, order]
    extents = np.ptp(centered @ eigenvectors, axis=0)
    largest_idx = int(np.argmax(extents))
    sorted_extents = np.sort(extents)
    if sorted_extents[-1] > sorted_extents[-2] * 1.25:
        axis = eigenvectors[:, largest_idx]
    else:
        axis = eigenvectors[:, int(np.argmin(extents))]

    heights = centered @ axis
    radius = np.linalg.norm(centered - np.outer(heights, axis), axis=1)
    bottom_radius = _percentile_for_height_band(heights, radius, 0.0, 0.15)
    top_radius = _percentile_for_height_band(heights, radius, 0.85, 1.0)
    if bottom_radius > top_radius:
        axis = -axis
    return normalize(axis)


def _percentile_for_height_band(
    heights: np.ndarray,
    radius: np.ndarray,
    lower: float,
    upper: float,
) -> float:
    min_height = float(np.min(heights))
    max_height = float(np.max(heights))
    span = max(max_height - min_height, 1e-9)
    lo = min_height + lower * span
    hi = min_height + upper * span
    mask = (heights >= lo) & (heights <= hi)
    if not np.any(mask):
        return 0.0
    return float(np.percentile(radius[mask], 90.0))


def _orthonormal_plane_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = normalize(axis)
    seed = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(seed, axis))) > 0.9:
        seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    basis_u = normalize(np.cross(seed, axis))
    basis_v = normalize(np.cross(axis, basis_u))
    return basis_u, basis_v


def _build_slice_profiles(
    *,
    mesh: Any,
    vertices: np.ndarray,
    vertex_heights: np.ndarray,
    axis: np.ndarray,
    axis_point: np.ndarray,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    min_height: float,
    max_height: float,
    slice_count: int,
    slice_band: float,
    min_points: int,
) -> list[_SliceProfile]:
    margin = max((max_height - min_height) / max(slice_count, 1) * 0.5, 1e-6)
    heights = np.linspace(min_height + margin, max_height - margin, slice_count)
    profiles: list[_SliceProfile] = []
    for height in heights:
        contours = _section_contours(mesh, axis_point + axis * height, axis)
        if not contours:
            contours = _band_contours(
                vertices,
                vertex_heights,
                height=height,
                band=max(slice_band, margin),
            )
        profile = _profile_from_contours(
            contours,
            height=float(height),
            axis_point=axis_point,
            axis=axis,
            basis_u=basis_u,
            basis_v=basis_v,
            min_points=min_points,
        )
        if profile is not None:
            profiles.append(profile)
    return profiles


def _section_contours(
    mesh: Any, plane_origin: np.ndarray, axis: np.ndarray
) -> list[np.ndarray]:
    try:
        section = mesh.section(plane_origin=plane_origin, plane_normal=axis)
    except Exception:
        return []
    if section is None:
        return []

    contours: list[np.ndarray] = []
    try:
        discrete = section.discrete
    except Exception:
        discrete = None
    if discrete:
        for item in discrete:
            points = np.asarray(item, dtype=np.float64).reshape(-1, 3)
            if points.shape[0] >= 2:
                contours.append(points)
    if contours:
        return contours

    vertices = np.asarray(getattr(section, "vertices", []), dtype=np.float64)
    if vertices.ndim == 2 and vertices.shape[1] == 3 and vertices.shape[0] >= 2:
        contours.append(vertices)
    return contours


def _band_contours(
    vertices: np.ndarray,
    vertex_heights: np.ndarray,
    *,
    height: float,
    band: float,
) -> list[np.ndarray]:
    mask = np.abs(vertex_heights - height) <= band
    if not np.any(mask):
        return []
    return [vertices[mask]]


def _profile_from_contours(
    contours: list[np.ndarray],
    *,
    height: float,
    axis_point: np.ndarray,
    axis: np.ndarray,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    min_points: int,
) -> _SliceProfile | None:
    contour_infos = []
    for contour in contours:
        points = np.asarray(contour, dtype=np.float64).reshape(-1, 3)
        if points.shape[0] < min_points:
            continue
        projected = _project_points_to_slice(
            points,
            axis_point=axis_point,
            axis=axis,
            height=height,
        )
        center, radius = _fit_rim_circle(
            projected,
            axis_point=axis_point,
            axis=axis,
            basis_u=basis_u,
            basis_v=basis_v,
        )
        if radius <= 1e-8:
            continue
        contour_infos.append((radius, center, projected))
    if not contour_infos:
        return None

    contour_infos.sort(key=lambda item: item[0], reverse=True)
    outer_radius, outer_center, outer_points = contour_infos[0]
    inner_radius = None
    for candidate_radius, _, _ in contour_infos[1:]:
        if candidate_radius < outer_radius * 0.98:
            inner_radius = float(candidate_radius)
            break

    return _SliceProfile(
        height=height,
        outer_points=outer_points,
        center=outer_center,
        outer_radius=float(outer_radius),
        inner_radius=inner_radius,
        contour_count=len(contour_infos),
    )


def _project_points_to_slice(
    points: np.ndarray,
    *,
    axis_point: np.ndarray,
    axis: np.ndarray,
    height: float,
) -> np.ndarray:
    relative = points - axis_point
    signed = relative @ axis
    return points - np.outer(signed - height, axis)


def _select_rim_profile(
    profiles: list[_SliceProfile],
    *,
    min_height: float,
    height_span: float,
    top_fraction: float,
    radius_ratio: float,
) -> _SliceProfile | None:
    if not profiles:
        return None
    min_rim_height = min_height + height_span * (1.0 - top_fraction)
    upper_profiles = [
        profile for profile in profiles if profile.height >= min_rim_height
    ]
    if not upper_profiles:
        upper_profiles = profiles

    max_radius = max(profile.outer_radius for profile in upper_profiles)
    eligible = [
        profile
        for profile in upper_profiles
        if profile.outer_radius >= max_radius * radius_ratio
    ]
    if not eligible:
        eligible = upper_profiles
    return max(eligible, key=lambda profile: (profile.height, profile.outer_radius))


def _fit_rim_circle(
    points: np.ndarray,
    *,
    axis_point: np.ndarray,
    axis: np.ndarray,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
) -> tuple[np.ndarray, float]:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    relative = points - axis_point
    xy = np.column_stack([relative @ basis_u, relative @ basis_v])
    if xy.shape[0] < 3:
        center_xy = np.mean(xy, axis=0)
    else:
        lhs = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(xy.shape[0])])
        rhs = xy[:, 0] ** 2 + xy[:, 1] ** 2
        try:
            solution, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
            center_xy = solution[:2]
        except np.linalg.LinAlgError:
            center_xy = np.mean(xy, axis=0)

    center_height = float(np.mean(relative @ axis))
    center = (
        axis_point
        + basis_u * center_xy[0]
        + basis_v * center_xy[1]
        + axis * center_height
    )
    radii = np.linalg.norm(xy - center_xy, axis=1)
    return center, float(np.median(radii))
