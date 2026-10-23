"""Unisis-layer tactile sensor configuration (canonical fields from YAML)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union


def _as_vec3(
    value: Any, default: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    return default


def _as_optional_int_list(value: Any) -> Optional[List[int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    return [int(value)]


@dataclass
class TactileSensorConfig:
    """Tactile probe config in Unisis canonical units (meters, link-local).

    Layouts:
    - ``grid_on_plane``: ``grid_lo`` / ``grid_hi`` / ``normal`` / ``nx`` / ``ny``
    - ``hemisphere``: ``radius`` / ``n_theta`` / ``n_phi`` / ``normal``
    - ``points``: ``probe_local_pos`` / ``probe_local_normal``
    """

    type: str = field(default="tactile", init=True)
    link: str = ""
    layout: str = "grid_on_plane"
    mode: str = "auto"
    grid_lo: Tuple[float, float, float] = (-0.006, 0.0, 0.04)
    grid_hi: Tuple[float, float, float] = (0.008, 0.0, 0.05)
    normal: Tuple[float, float, float] = (0.0, -1.0, 0.0)
    nx: int = 8
    ny: int = 8
    radius: float = 0.1
    n_theta: int = 4
    n_phi: int = 12
    probe_local_pos: Any = None
    probe_local_normal: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    probe_radius: float = 0.002
    dilate_coefficient: float = 1e1
    shear_coefficient: float = 1e-2
    twist_coefficient: float = 1e-2
    draw_debug: bool = False
    max_magnitude: Optional[float] = None
    track_link_idx: Optional[List[int]] = None
    track_entity_idx: Optional[List[int]] = None
    n_sample_points: Optional[int] = None
    dilate_scale: Optional[float] = None
    shear_scale: Optional[float] = None
    lambda_d: Optional[float] = None
    lambda_s: Optional[float] = None

    @classmethod
    def from_dict(cls, config: Optional[Mapping[str, Any]]) -> "TactileSensorConfig":
        """Build from YAML / ``add_entity_sensor`` dict (existing keys accepted)."""
        d: Mapping[str, Any] = config or {}
        layout = str(d.get("layout", "grid_on_plane") or "grid_on_plane")
        default_normal = (
            (0.0, 0.0, -1.0) if layout == "hemisphere" else (0.0, -1.0, 0.0)
        )
        max_mag = d.get("max_magnitude")
        return cls(
            type=str(d.get("type", "tactile") or "tactile"),
            link=str(d.get("link", "") or ""),
            layout=layout,
            mode=str(d.get("mode", "auto") or "auto"),
            grid_lo=_as_vec3(d.get("grid_lo"), (-0.006, 0.0, 0.04)),
            grid_hi=_as_vec3(d.get("grid_hi"), (0.008, 0.0, 0.05)),
            normal=_as_vec3(d.get("normal"), default_normal),
            nx=int(d.get("nx", 8)),
            ny=int(d.get("ny", 8)),
            radius=float(d.get("radius", 0.1)),
            n_theta=int(d.get("n_theta", 4)),
            n_phi=int(d.get("n_phi", 12)),
            probe_local_pos=d.get("probe_local_pos"),
            probe_local_normal=_as_vec3(
                d.get("probe_local_normal"), (0.0, 0.0, 1.0)
            ),
            probe_radius=float(d.get("probe_radius", 0.002)),
            dilate_coefficient=float(d.get("dilate_coefficient", 1e1)),
            shear_coefficient=float(d.get("shear_coefficient", 1e-2)),
            twist_coefficient=float(d.get("twist_coefficient", 1e-2)),
            draw_debug=bool(d.get("draw_debug", False)),
            max_magnitude=float(max_mag) if max_mag is not None else None,
            track_link_idx=_as_optional_int_list(d.get("track_link_idx")),
            track_entity_idx=_as_optional_int_list(d.get("track_entity_idx")),
            n_sample_points=(
                int(d["n_sample_points"]) if "n_sample_points" in d else None
            ),
            dilate_scale=(
                float(d["dilate_scale"]) if "dilate_scale" in d else None
            ),
            shear_scale=(float(d["shear_scale"]) if "shear_scale" in d else None),
            lambda_d=float(d["lambda_d"]) if "lambda_d" in d else None,
            lambda_s=float(d["lambda_s"]) if "lambda_s" in d else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize with YAML-compatible keys."""
        out: Dict[str, Any] = {
            "type": "tactile",
            "link": self.link,
            "layout": self.layout,
            "mode": self.mode,
            "probe_radius": float(self.probe_radius),
            "dilate_coefficient": float(self.dilate_coefficient),
            "shear_coefficient": float(self.shear_coefficient),
            "twist_coefficient": float(self.twist_coefficient),
            "draw_debug": bool(self.draw_debug),
        }
        if self.layout == "grid_on_plane":
            out.update(
                {
                    "grid_lo": list(self.grid_lo),
                    "grid_hi": list(self.grid_hi),
                    "normal": list(self.normal),
                    "nx": int(self.nx),
                    "ny": int(self.ny),
                }
            )
        elif self.layout == "hemisphere":
            out.update(
                {
                    "radius": float(self.radius),
                    "n_theta": int(self.n_theta),
                    "n_phi": int(self.n_phi),
                    "normal": list(self.normal),
                }
            )
        elif self.layout == "points":
            out["probe_local_normal"] = list(self.probe_local_normal)
            if self.probe_local_pos is not None:
                out["probe_local_pos"] = self.probe_local_pos
        if self.max_magnitude is not None:
            out["max_magnitude"] = float(self.max_magnitude)
        if self.track_link_idx is not None:
            out["track_link_idx"] = list(self.track_link_idx)
        if self.track_entity_idx is not None:
            out["track_entity_idx"] = list(self.track_entity_idx)
        if self.n_sample_points is not None:
            out["n_sample_points"] = int(self.n_sample_points)
        if self.dilate_scale is not None:
            out["dilate_scale"] = float(self.dilate_scale)
        if self.shear_scale is not None:
            out["shear_scale"] = float(self.shear_scale)
        if self.lambda_d is not None:
            out["lambda_d"] = float(self.lambda_d)
        if self.lambda_s is not None:
            out["lambda_s"] = float(self.lambda_s)
        return out


def coerce_tactile_sensor_config(
    config: Union[TactileSensorConfig, Mapping[str, Any], None],
) -> TactileSensorConfig:
    if isinstance(config, TactileSensorConfig):
        return config
    return TactileSensorConfig.from_dict(config)
