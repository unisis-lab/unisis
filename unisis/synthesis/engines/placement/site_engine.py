from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from ..grasp.geometry import make_transform, pose_from_transform, to_numpy
from .base import BasePlacementRegionEngine
from .geometry import (
    parse_axis_spec,
    placement_point_from_box_region,
    raise_placement_point_to_mesh_support,
    transform_from_mjcf_attrs,
)
from .models import PlacementContext, PlacementRegionCandidate


class SitePlacementRegionEngine(BasePlacementRegionEngine):
    """Generate placement regions from explicit asset sites."""

    name = "site"

    def __init__(self, *, max_tilt_deg: float = 25.0, snap_on_to_mesh: bool = True):
        self.max_tilt_deg = float(max_tilt_deg)
        self.snap_on_to_mesh = bool(snap_on_to_mesh)

    def _generate_raw_candidates(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        target_entity = context.metadata.get("target_entity")
        if target_entity is None:
            return []

        site_names = _candidate_site_names(context)
        if not site_names:
            return []

        site_records = _load_mjcf_sites(target_entity)
        placement_kwargs = dict(context.metadata.get("placement_kwargs", {}))
        clearance = float(placement_kwargs.get("clearance", 0.005))
        bottom_clearance = float(placement_kwargs.get("bottom_clearance", 0.01))
        xy_offset = placement_kwargs.get("xy_offset", (0.0, 0.0))
        approach_axis_spec = placement_kwargs.get("approach_axis")

        target_tf = make_transform(context.target_pos, context.target_quat_wxyz)
        candidates: list[PlacementRegionCandidate] = []
        for site_name in site_names:
            record = site_records.get(site_name)
            if record is None:
                continue
            half_size = record["half_size"]
            if half_size is None:
                half_size = np.array([0.01, 0.01, 0.01], dtype=np.float64)
            site_world_tf = target_tf @ record["transform"]
            center_pos, quat_wxyz = pose_from_transform(site_world_tf)
            placement_point = placement_point_from_box_region(
                center_pos=center_pos,
                quat_wxyz=quat_wxyz,
                half_size=half_size,
                relation=context.relation,
                clearance=clearance,
                bottom_clearance=bottom_clearance,
                xy_offset=xy_offset,
            )
            mesh_snap_debug: dict[str, float | None] = {}
            if context.relation == "on" and self.snap_on_to_mesh:
                placement_point, mesh_snap_debug = (
                    raise_placement_point_to_mesh_support(
                        placement_point,
                        target_mesh=target_mesh,
                        target_pos=context.target_pos,
                        target_quat_wxyz=context.target_quat_wxyz,
                        center_pos=center_pos,
                        quat_wxyz=quat_wxyz,
                        half_size=half_size,
                        clearance=clearance,
                        max_tilt_deg=self.max_tilt_deg,
                    )
                )
            approach_axis = parse_axis_spec(approach_axis_spec, quat_wxyz)
            if approach_axis_spec is None:
                approach_axis = -site_world_tf[:3, 2]

            candidates.append(
                PlacementRegionCandidate(
                    center_pos=center_pos,
                    quat_wxyz=quat_wxyz,
                    half_size=half_size,
                    placement_point=placement_point,
                    approach_dir=approach_axis / np.linalg.norm(approach_axis),
                    relation=context.relation,
                    score=2.0,
                    source=self.name,
                    label=f"site:{site_name}",
                    metadata={
                        "site_name": site_name,
                        "site_type": record["site_type"],
                        "site_half_size": half_size,
                        "mesh_snap": mesh_snap_debug,
                    },
                )
            )
        return candidates


def _candidate_site_names(context: PlacementContext) -> list[str]:
    names: list[str] = []
    if context.region:
        names.append(context.region)
    if not names:
        if context.relation == "in":
            names.extend(["contain_region", "heating_region", "bottom_region"])
        else:
            names.extend(["cook_region", "center_region", "top_side", "table_top"])
    return list(dict.fromkeys(names))


def _load_mjcf_sites(target_entity: Any) -> dict[str, dict[str, Any]]:
    config = getattr(target_entity, "config", {}) or {}
    file_path = config.get("file")
    if not isinstance(file_path, str):
        return {}
    path = Path(file_path).expanduser()
    if not path.exists():
        return {}

    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return {}
    compiler = root.find("compiler")
    compiler_angle = "degree"
    if compiler is not None:
        compiler_angle = str(compiler.attrib.get("angle", "degree")).lower()

    worldbody = root.find("worldbody")
    if worldbody is None:
        return {}

    sites: dict[str, dict[str, Any]] = {}
    for child in list(worldbody):
        if child.tag == "body":
            _collect_body_sites(
                child,
                parent_tf=np.eye(4, dtype=np.float64),
                compiler_angle=compiler_angle,
                sites=sites,
            )
        elif child.tag == "site":
            _collect_site(
                child,
                parent_tf=np.eye(4, dtype=np.float64),
                compiler_angle=compiler_angle,
                sites=sites,
            )
    return sites


def _collect_body_sites(
    body: ET.Element,
    *,
    parent_tf: np.ndarray,
    compiler_angle: str,
    sites: dict[str, dict[str, Any]],
) -> None:
    body_name: str | None = body.attrib.get("name")
    body_tf = parent_tf @ transform_from_mjcf_attrs(
        body.attrib,
        compiler_angle=compiler_angle,
    )
    for child in list(body):
        if child.tag == "body":
            _collect_body_sites(
                child,
                parent_tf=body_tf,
                compiler_angle=compiler_angle,
                sites=sites,
            )
        elif child.tag == "site":
            _collect_site(
                child,
                parent_tf=body_tf,
                body_name=body_name,
                compiler_angle=compiler_angle,
                sites=sites,
            )


def _collect_site(
    site: ET.Element,
    *,
    parent_tf: np.ndarray,
    body_name: str | None = None,
    compiler_angle: str,
    sites: dict[str, dict[str, Any]],
) -> None:
    name = site.attrib.get("name")
    if not name:
        return
    site_local_tf = transform_from_mjcf_attrs(
        site.attrib,
        compiler_angle=compiler_angle,
    )
    site_tf = parent_tf @ site_local_tf
    site_type = str(site.attrib.get("type", "sphere")).lower()
    half_size = _site_half_size(site.attrib.get("size"), site_type)
    sites[name] = {
        "transform": site_tf,  # site → entity root (zero-joint), used by placement
        "link_name": body_name,  # name of the body that directly owns this site
        "link_local_transform": site_local_tf,  # site → its own body (static offset)
        "site_type": site_type,
        "half_size": half_size,
    }


def _site_half_size(raw_size: str | None, site_type: str) -> np.ndarray | None:
    if raw_size is None:
        return None
    values = to_numpy(np.fromstring(raw_size.replace(",", " "), sep=" ")).reshape(-1)
    if values.size == 0:
        return None
    if site_type == "box":
        if values.size < 3:
            return np.pad(values, (0, 3 - values.size), constant_values=values[-1])
        return values[:3].astype(np.float64)
    if site_type == "cylinder":
        radius = float(values[0])
        half_height = float(values[1]) if values.size > 1 else radius
        return np.array([radius, radius, half_height], dtype=np.float64)
    radius = float(values[0])
    return np.array([radius, radius, radius], dtype=np.float64)
