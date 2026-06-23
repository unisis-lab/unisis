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


def resolve_mesh_url_host(
    mesh_url_host: Optional[str],
    *,
    bind_host: str = "127.0.0.1",
) -> str:
    """Host name Unity/clients use in mesh+texture HTTP URLs (never 0.0.0.0)."""
    host = (mesh_url_host or bind_host or "127.0.0.1").strip()
    lower = host.lower()
    if lower in ("0.0.0.0", "::", "[::]"):
        return "127.0.0.1"
    return host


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
    substeps_local: Optional[int] = None
    floor_height: Optional[float] = None
    requires_grad: Optional[bool] = None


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
    gravity: Optional[Tuple[float, float, float]] = None
    integrator: Optional[str] = None  # e.g. "approximate_implicitfast"
    IK_max_targets: Optional[int] = None
    constraint_solver: Optional[str] = None  # e.g. "Newton"
    enable_collision: Optional[bool] = None
    enable_joint_limit: Optional[bool] = None
    enable_self_collision: Optional[bool] = None
    enable_neutral_collision: Optional[bool] = None
    enable_adjacent_collision: Optional[bool] = None
    disable_constraint: Optional[bool] = None
    max_collision_pairs: Optional[int] = None
    multiplier_collision_broad_phase: Optional[int] = None
    batch_links_info: Optional[bool] = None
    batch_joints_info: Optional[bool] = None
    batch_dofs_info: Optional[bool] = None
    ls_tolerance: Optional[float] = None
    noslip_tolerance: Optional[float] = None
    sparse_solve: Optional[bool] = None
    use_contact_island: Optional[bool] = None
    # Genesis RigidOptions: GJK is slower but more stable than MPR (esp. thin meshes / small dt).
    use_gjk_collision: Optional[bool] = None
    # Genesis RigidOptions: box-box contact (see Genesis examples/rigid/franka_cube.py).
    box_box_detection: Optional[bool] = None
    use_hibernation: Optional[bool] = None
    hibernation_thresh_vel: Optional[float] = None
    hibernation_thresh_acc: Optional[float] = None
    max_dynamic_constraints: Optional[int] = None
    enable_multi_contact: Optional[bool] = None
    enable_mujoco_compatibility: Optional[bool] = None
    prefer_parallel_linesearch: Optional[bool] = None
    broadphase_traversal: Optional[str] = None  # e.g. "SAP" / "ALL_VS_ALL"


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
        substeps=int(d["substeps"]) if d.get("substeps") is not None else None,
        substeps_local=int(d["substeps_local"])
        if d.get("substeps_local") is not None
        else None,
        floor_height=float(d["floor_height"])
        if d.get("floor_height") is not None
        else None,
        requires_grad=bool(d["requires_grad"])
        if d.get("requires_grad") is not None
        else None,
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
        dt=float(d["dt"]) if d.get("dt") is not None else None,
        gravity=tuple(d["gravity"])[:3] if d.get("gravity") is not None else None,
        integrator=d.get("integrator"),
        IK_max_targets=int(d["IK_max_targets"])
        if d.get("IK_max_targets") is not None
        else None,
        constraint_solver=d.get("constraint_solver"),
        enable_collision=bool(d["enable_collision"])
        if d.get("enable_collision") is not None
        else None,
        enable_joint_limit=bool(d["enable_joint_limit"])
        if d.get("enable_joint_limit") is not None
        else None,
        enable_self_collision=bool(d["enable_self_collision"])
        if d.get("enable_self_collision") is not None
        else None,
        enable_neutral_collision=bool(d["enable_neutral_collision"])
        if d.get("enable_neutral_collision") is not None
        else None,
        enable_adjacent_collision=bool(d["enable_adjacent_collision"])
        if d.get("enable_adjacent_collision") is not None
        else None,
        disable_constraint=bool(d["disable_constraint"])
        if d.get("disable_constraint") is not None
        else None,
        max_collision_pairs=int(d["max_collision_pairs"])
        if d.get("max_collision_pairs") is not None
        else None,
        multiplier_collision_broad_phase=int(d["multiplier_collision_broad_phase"])
        if d.get("multiplier_collision_broad_phase") is not None
        else None,
        batch_links_info=bool(d["batch_links_info"])
        if d.get("batch_links_info") is not None
        else None,
        batch_joints_info=bool(d["batch_joints_info"])
        if d.get("batch_joints_info") is not None
        else None,
        batch_dofs_info=bool(d["batch_dofs_info"])
        if d.get("batch_dofs_info") is not None
        else None,
        ls_tolerance=float(d["ls_tolerance"])
        if d.get("ls_tolerance") is not None
        else None,
        noslip_tolerance=float(d["noslip_tolerance"])
        if d.get("noslip_tolerance") is not None
        else None,
        sparse_solve=bool(d["sparse_solve"])
        if d.get("sparse_solve") is not None
        else None,
        use_contact_island=bool(d["use_contact_island"])
        if d.get("use_contact_island") is not None
        else None,
        box_box_detection=d.get("box_box_detection"),
        use_gjk_collision=bool(d["use_gjk_collision"])
        if d.get("use_gjk_collision") is not None
        else None,
        use_hibernation=bool(d["use_hibernation"])
        if d.get("use_hibernation") is not None
        else None,
        hibernation_thresh_vel=float(d["hibernation_thresh_vel"])
        if d.get("hibernation_thresh_vel") is not None
        else None,
        hibernation_thresh_acc=float(d["hibernation_thresh_acc"])
        if d.get("hibernation_thresh_acc") is not None
        else None,
        max_dynamic_constraints=int(d["max_dynamic_constraints"])
        if d.get("max_dynamic_constraints") is not None
        else None,
        enable_multi_contact=bool(d["enable_multi_contact"])
        if d.get("enable_multi_contact") is not None
        else None,
        enable_mujoco_compatibility=bool(d["enable_mujoco_compatibility"])
        if d.get("enable_mujoco_compatibility") is not None
        else None,
        prefer_parallel_linesearch=bool(d["prefer_parallel_linesearch"])
        if d.get("prefer_parallel_linesearch") is not None
        else None,
        broadphase_traversal=d.get("broadphase_traversal"),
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
            with (
                resources.files("unisis")
                .joinpath("config.yaml")
                .open(encoding="utf-8") as f
            ):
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
