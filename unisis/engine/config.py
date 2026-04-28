from __future__ import annotations

"""
Unisis 统一配置：device、同步地址、相机、仿真参数等。
默认值来自 unisis/config.yaml，由 load_default() 读取；examples 与脚本通过 load_default() 获取，
可通过环境变量 UNISIS_CONFIG 指定其它 yaml 路径覆盖。
"""

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


class Device(Enum):
    """Run device: chosen via Unisis enum, then mapped to engine (e.g. Genesis cpu/gpu)."""

    CPU = "cpu"
    GPU = "gpu"


class FrameSource(Enum):
    """Sensor frame source: from physics engine render or Unity render."""

    PHYSICS = "physics"
    UNITY = "unity"


@dataclass
class ServiceConfig:
    """
    Backend service config: communication and optional resource URL.
    - host/port: Unity sync address (e.g. TCP)
    - mesh_http_port: optional HTTP port for serving mesh assets
    - mesh_url_host: optional host used in mesh URLs (e.g. server IP)
    """

    host: str = "127.0.0.1"
    port: int = 8888
    mesh_http_port: Optional[int] = 8080
    mesh_url_host: Optional[str] = None


@dataclass
class CameraConfig:
    """
    Camera/viewport config: Unisis abstraction; backend adapts (e.g. Genesis ViewerOptions).
    """

    camera_pos: Tuple[float, float, float] = (0.0, -3.5, 2.5)
    camera_lookat: Tuple[float, float, float] = (0.0, 0.0, 0.5)
    camera_fov: float = 40.0
    max_FPS: int = 60
    res: Optional[Tuple[int, int]] = None  # (width, height), optional
    show_fps: bool = True  # show FPS in top-right corner (Unity)


@dataclass
class SimOptionsConfig:
    """Simulation options: dt, gravity, substeps, etc."""

    dt: float = 0.002
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    substeps: Optional[int] = None  # Genesis substeps per step (e.g. 2)


@dataclass
class EntitySensorConfig:
    """
    Config for a sensor attached to an entity link (e.g. camera on robot mesh).
    Used by add_entity_sensor(entity, config). link is the link name on the entity.

    Coordinate system: pos and lookat are in simulation (Genesis) frame (x, y, z),
    NOT Unity. For entity_sensor they are in link-local frame (relative to the link).
    Unity converts to its convention (x, z, -y) when rendering the sub-view.
    """

    type: str = "camera"
    link: str = ""
    pos: Tuple[float, float, float] = (0.05, 0.0, 0.02)  # Genesis (x, y, z), link-local
    lookat: Tuple[float, float, float] = (
        0.2,
        0.0,
        0.0,
    )  # Genesis (x, y, z), link-local
    res: Tuple[int, int] = (320, 240)
    fov: float = 60.0
    near: float = 0.05  # Near clipping plane (passed to Genesis)
    far: float = 100.0  # Far clipping plane (passed to Genesis)
    output: Tuple[str, ...] = ("rgb",)  # ("rgb",) or ("rgb", "depth")


@dataclass
class RigidOptionsConfig:
    """Rigid/constraint solver options (e.g. Genesis RigidOptions). Optional, engine-specific."""

    iterations: int = 100
    ls_iterations: int = 100
    noslip_iterations: int = 5
    constraint_timeconst: float = 0.01
    tolerance: float = 1e-6
    dt: Optional[float] = None  # rigid solver dt (usually same as sim dt)
    constraint_solver: Optional[str] = None  # e.g. "Newton"
    enable_collision: Optional[bool] = None
    enable_joint_limit: Optional[bool] = None
    max_collision_pairs: Optional[int] = None
    # Genesis RigidOptions: GJK is slower but more stable than MPR (esp. thin meshes / small dt).
    use_gjk_collision: Optional[bool] = None
    # Genesis RigidOptions: box-box contact (see Genesis examples/rigid/franka_cube.py).
    box_box_detection: Optional[bool] = None


def _seq_to_tuple(seq: Optional[List[Any]], size: int) -> Optional[Tuple[Any, ...]]:
    if seq is None or len(seq) != size:
        return None
    return tuple(seq)


def _dict_to_service_config(d: Optional[Dict[str, Any]]) -> ServiceConfig:
    if not d:
        return ServiceConfig()
    return ServiceConfig(
        host=str(d.get("host", "127.0.0.1")),
        port=int(d.get("port", 8888)),
        mesh_http_port=int(d["mesh_http_port"])
        if d.get("mesh_http_port") is not None
        else None,
        mesh_url_host=d.get("mesh_url_host"),
    )


def _dict_to_camera_config(d: Optional[Dict[str, Any]]) -> CameraConfig:
    if not d:
        return CameraConfig()
    res = d.get("res")
    if res is not None and isinstance(res, list) and len(res) == 2:
        res = (int(res[0]), int(res[1]))
    else:
        res = None
    return CameraConfig(
        camera_pos=tuple(d.get("camera_pos", (0.0, -3.5, 2.5)))[:3],
        camera_lookat=tuple(d.get("camera_lookat", (0.0, 0.0, 0.5)))[:3],
        camera_fov=float(d.get("camera_fov", 40.0)),
        max_FPS=int(d.get("max_FPS", 60)),
        res=res,
        show_fps=bool(d.get("show_fps", True)),
    )


def _dict_to_sim_options_config(d: Optional[Dict[str, Any]]) -> SimOptionsConfig:
    if not d:
        return SimOptionsConfig()
    g = d.get("gravity", (0.0, 0.0, -9.81))
    return SimOptionsConfig(
        dt=float(d.get("dt", 0.002)),
        gravity=tuple(g)[:3] if g else (0.0, 0.0, -9.81),
    )


def _dict_to_rigid_options_config(d: Optional[Dict[str, Any]]) -> RigidOptionsConfig:
    if not d:
        return RigidOptionsConfig()
    return RigidOptionsConfig(
        iterations=int(d.get("iterations", 100)),
        ls_iterations=int(d.get("ls_iterations", 100)),
        noslip_iterations=int(d.get("noslip_iterations", 5)),
        constraint_timeconst=float(d.get("constraint_timeconst", 0.01)),
        tolerance=float(d.get("tolerance", 1e-6)),
        box_box_detection=d.get("box_box_detection"),
    )


def load_from_file(path: Path | str) -> Dict[str, Any]:
    """
    Load config from a YAML file; returns dataclass configs keyed by
    service, camera, sim_options, rigid_options.
    """
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {
        "service": _dict_to_service_config(raw.get("service")),
        "camera": _dict_to_camera_config(raw.get("camera")),
        "sim_options": _dict_to_sim_options_config(raw.get("sim_options")),
        "rigid_options": _dict_to_rigid_options_config(raw.get("rigid_options")),
    }


def load_default() -> Dict[str, Any]:
    """
    Load default config: from path in UNISIS_CONFIG if set, else from package unisis/config.yaml.

    ``Unisis()`` loads ``service`` from here when the ``service`` argument is omitted.
    Set ``UNISIS_DISABLE_UNITY=1`` to skip loading Unity service in that case.
    """
    env_path = os.environ.get("UNISIS_CONFIG")
    if env_path and Path(env_path).exists():
        return load_from_file(env_path)
    try:
        from importlib import resources
        # Python 3.8's importlib.resources has no `files()`. Fall back to pkgutil.
        if hasattr(resources, "files"):
            # NOTE: Keep syntax compatible with Python < 3.10 (no parenthesized `with` statement).
            with resources.files("unisis").joinpath("config.yaml").open(encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
        else:
            import pkgutil

            data = pkgutil.get_data("unisis", "config.yaml")
            if data is None:
                raise FileNotFoundError("unisis/config.yaml not found in package data")
            raw = yaml.safe_load(data.decode("utf-8")) or {}
    except FileNotFoundError:
        # Fallback when package not installed (e.g. dev)
        return {
            "service": ServiceConfig(),
            "camera": CameraConfig(),
            "sim_options": SimOptionsConfig(),
            "rigid_options": RigidOptionsConfig(),
        }
    return {
        "service": _dict_to_service_config(raw.get("service")),
        "camera": _dict_to_camera_config(raw.get("camera")),
        "sim_options": _dict_to_sim_options_config(raw.get("sim_options")),
        "rigid_options": _dict_to_rigid_options_config(raw.get("rigid_options")),
    }
