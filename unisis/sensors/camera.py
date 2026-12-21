"""Unisis-layer RGB camera configuration (canonical units)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, Union


def _as_vec3(
    value: Any, default: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    return default


def _as_res(value: Any, default: Tuple[int, int] = (320, 240)) -> Tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return (int(value[0]), int(value[1]))
    return default


def _as_output(value: Any, default: Tuple[str, ...] = ("rgb",)) -> Tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(str(x) for x in value)
    return default


def _as_light_direction(
    value: Any,
) -> Optional[Union[str, Tuple[float, float, float]]]:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    return None


@dataclass
class RGBCameraConfig:
    """RGB (and optional depth) camera config in Unisis canonical units.

    - ``pos`` / ``lookat`` / ``up``: meters (entity cameras: link-local; scene: world).
    - ``fov_deg``: vertical field of view in **degrees**.
    - ``near_m`` / ``far_m``: clipping planes in meters.
    """

    link: str = ""
    pos: Tuple[float, float, float] = (0.05, 0.0, 0.02)
    lookat: Tuple[float, float, float] = (0.2, 0.0, 0.0)
    up: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    res: Tuple[int, int] = (320, 240)
    fov_deg: float = 60.0
    near_m: float = 0.05
    far_m: float = 100.0
    output: Tuple[str, ...] = ("rgb",)
    light_direction: Optional[Union[str, Tuple[float, float, float]]] = None
    light_shadows: Optional[bool] = None
    type: str = field(default="camera", init=True)

    @property
    def fov(self) -> float:
        """Alias for ``fov_deg`` (YAML / legacy ``EntitySensorConfig.fov``)."""
        return self.fov_deg

    @property
    def near(self) -> float:
        """Alias for ``near_m``."""
        return self.near_m

    @property
    def far(self) -> float:
        """Alias for ``far_m``."""
        return self.far_m

    @classmethod
    def from_dict(cls, config: Optional[Mapping[str, Any]]) -> "RGBCameraConfig":
        """Build from YAML / ``add_entity_sensor`` dict.

        Accepts keys: type, link, pos, lookat, up, res, fov / fov_deg, near / near_m,
        far / far_m, output.
        """
        d: Mapping[str, Any] = config or {}
        fov_raw = d.get("fov_deg", d.get("fov", 60.0))
        near_raw = d.get("near_m", d.get("near", 0.05))
        far_raw = d.get("far_m", d.get("far", 100.0))
        raw_shadows = d.get("light_shadows")
        return cls(
            type=str(d.get("type", "camera") or "camera"),
            link=str(d.get("link", "") or ""),
            pos=_as_vec3(d.get("pos"), (0.05, 0.0, 0.02)),
            lookat=_as_vec3(d.get("lookat"), (0.2, 0.0, 0.0)),
            up=_as_vec3(d.get("up"), (0.0, 0.0, 1.0)),
            res=_as_res(d.get("res"), (320, 240)),
            fov_deg=float(fov_raw),
            near_m=float(near_raw),
            far_m=float(far_raw),
            output=_as_output(d.get("output"), ("rgb",)),
            light_direction=_as_light_direction(d.get("light_direction")),
            light_shadows=None if raw_shadows is None else bool(raw_shadows),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize with YAML-compatible keys (``fov`` / ``near`` / ``far``)."""
        out: Dict[str, Any] = {
            "type": "camera",
            "link": self.link,
            "pos": list(self.pos),
            "lookat": list(self.lookat),
            "up": list(self.up),
            "res": list(self.res),
            "fov": float(self.fov_deg),
            "near": float(self.near_m),
            "far": float(self.far_m),
            "output": list(self.output),
        }
        if self.light_direction is not None:
            out["light_direction"] = (
                self.light_direction
                if isinstance(self.light_direction, str)
                else list(self.light_direction)
            )
        if self.light_shadows is not None:
            out["light_shadows"] = bool(self.light_shadows)
        return out


def coerce_rgb_camera_config(
    config: Union[RGBCameraConfig, Mapping[str, Any], None],
) -> RGBCameraConfig:
    if isinstance(config, RGBCameraConfig):
        return config
    return RGBCameraConfig.from_dict(config)
