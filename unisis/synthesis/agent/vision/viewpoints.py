"""Viewpoint builders for fixed and object-relative camera specs."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from unisis.synthesis import UnisisBaseEnv
from unisis.synthesis.agent.vision.types import VisionViewSpec
from unisis.synthesis.api.queries.state_queries import get_object_position

logger = logging.getLogger(__name__)


def _as_xyz(value: Any) -> tuple[float, float, float]:
    xyz = np.asarray(value, dtype=np.float64).reshape(-1)[:3]
    if xyz.shape != (3,):
        raise ValueError(f"Expected xyz shape (3,), got {xyz.shape}.")
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def _roll_up_vector(
    pos: tuple[float, float, float],
    lookat: tuple[float, float, float],
    roll_deg: float,
    base_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float]:
    """Roll the camera up vector around its view axis (forward = lookat - pos)."""
    forward = np.asarray(lookat, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    norm = float(np.linalg.norm(forward))
    if norm < 1e-9 or abs(roll_deg) < 1e-9:
        return _as_xyz(base_up)
    axis = forward / norm
    up = np.asarray(base_up, dtype=np.float64)
    theta = np.deg2rad(roll_deg)
    # Rodrigues rotation of ``up`` around the view axis.
    rotated = (
        up * np.cos(theta)
        + np.cross(axis, up) * np.sin(theta)
        + axis * float(np.dot(axis, up)) * (1.0 - np.cos(theta))
    )
    return _as_xyz(rotated)


def build_fixed_view_specs(
    env: UnisisBaseEnv,
    *,
    view_ids: list[str],
    source_object: str = "",
    target_object: str = "",
    res: tuple[int, int] = (640, 480),
    fov: float = 60.0,
    gui: bool = False,
) -> list[VisionViewSpec]:
    """Build preset scene viewpoints around task focus center."""
    base_pos = _as_xyz(getattr(env.config, "camera_pos", (2.5, 0.0, 1.8)))
    source_center: np.ndarray | None = None
    target_center: np.ndarray | None = None
    if source_object:
        try:
            source_center = np.asarray(
                get_object_position(env, source_object), dtype=np.float64
            ).reshape(-1)[:3]
        except Exception:
            source_center = None
    if target_object:
        try:
            target_center = np.asarray(
                get_object_position(env, target_object), dtype=np.float64
            ).reshape(-1)[:3]
        except Exception:
            target_center = None
    if source_center is not None and target_center is not None:
        target = (source_center + target_center) * 0.5
        center_mode = "midpoint(source,target)"
    elif source_center is not None:
        target = source_center
        center_mode = "source"
    elif target_center is not None:
        target = target_center
        center_mode = "target"
    else:
        target = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
        center_mode = "fallback_origin"
    radius = min(
        2.5,
        max(
            0.8,
            float(np.linalg.norm(np.asarray(base_pos) - target)) * 0.9,
        ),
    )
    target_xyz = _as_xyz(target)
    presets: dict[
        str, tuple[tuple[float, float, float], tuple[float, float, float]]
    ] = {
        "front": (
            (target[0] + radius, target[1], target[2] + radius * 0.35),
            tuple(target),
        ),
        "left": (
            (target[0], target[1] + radius, target[2] + radius * 0.30),
            tuple(target),
        ),
        "right": (
            (target[0], target[1] - radius, target[2] + radius * 0.30),
            tuple(target),
        ),
        "top": (
            (target[0], target[1], target[2] + radius * 1.55),
            tuple(target),
        ),
    }
    roll_deg_by_view = {
        "front": 0.0,
        "top": 0.0,
        "left": 0.0,
        "right": 0.0,
    }
    specs: list[VisionViewSpec] = []
    for view_id in view_ids:
        if view_id not in presets:
            continue
        pos, lookat = presets[view_id]
        roll_deg = roll_deg_by_view.get(view_id, 0.0)
        up = _roll_up_vector(pos, lookat, roll_deg)
        specs.append(
            VisionViewSpec(
                view_id=view_id,
                view_kind="fixed",
                pos=_as_xyz(pos),
                lookat=_as_xyz(lookat),
                up=up,
                res=res,
                fov=fov,
                gui=gui,
                context={
                    "preset": view_id,
                    "fixed_center_xyz": target_xyz,
                    "fixed_radius_m": float(radius),
                    "fixed_center_mode": center_mode,
                    "roll_deg": float(roll_deg),
                },
            )
        )
    return specs


def build_relative_view_specs(
    env: UnisisBaseEnv,
    *,
    source_object: str = "",
    target_object: str = "",
    res: tuple[int, int] = (640, 480),
    fov: float = 55.0,
    gui: bool = False,
) -> list[VisionViewSpec]:
    """Build object-relative viewpoints for source and target objects."""
    specs: list[VisionViewSpec] = []
    templates = (
        ("rel_source_diag", np.array([0.38, -0.32, 0.26], dtype=np.float64), "source"),
        ("rel_source_side", np.array([0.08, -0.46, 0.20], dtype=np.float64), "source"),
        ("rel_target_diag", np.array([0.42, 0.30, 0.30], dtype=np.float64), "target"),
    )
    centers: dict[str, np.ndarray] = {}
    if source_object:
        try:
            centers["source"] = np.asarray(
                get_object_position(env, source_object), dtype=np.float64
            ).reshape(-1)[:3]
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("viewpoints source anchor skipped for %s: %s", source_object, exc)
    if target_object:
        try:
            centers["target"] = np.asarray(
                get_object_position(env, target_object), dtype=np.float64
            ).reshape(-1)[:3]
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("viewpoints target anchor skipped for %s: %s", target_object, exc)
    for view_id, offset, anchor in templates:
        center = centers.get(anchor)
        if center is None:
            continue
        pos = center + offset
        lookat = center + np.array([0.0, 0.0, 0.05], dtype=np.float64)
        specs.append(
            VisionViewSpec(
                view_id=view_id,
                view_kind="relative",
                pos=_as_xyz(pos),
                lookat=_as_xyz(lookat),
                up=(0.0, 0.0, 1.0),
                res=res,
                fov=fov,
                gui=gui,
                context={
                    "anchor": anchor,
                    "source_object": source_object,
                    "target_object": target_object,
                },
            )
        )
    return specs


def build_hybrid_view_specs(
    env: UnisisBaseEnv,
    *,
    fixed_view_ids: list[str],
    include_relative: bool,
    source_object: str = "",
    target_object: str = "",
    res: tuple[int, int] = (640, 480),
    fixed_fov: float = 60.0,
    relative_fov: float = 55.0,
    gui: bool = False,
) -> list[VisionViewSpec]:
    fixed_specs = build_fixed_view_specs(
        env,
        view_ids=fixed_view_ids,
        source_object=source_object,
        target_object=target_object,
        res=res,
        fov=fixed_fov,
        gui=gui,
    )
    if not include_relative:
        return fixed_specs
    relative_specs = build_relative_view_specs(
        env,
        source_object=source_object,
        target_object=target_object,
        res=res,
        fov=relative_fov,
        gui=gui,
    )
    return [*fixed_specs, *relative_specs]
