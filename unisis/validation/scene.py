"""
Materialize a scene description (YAML `scene:` block) on an Unisis instance.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from unisis import Unisis
from unisis.engine.config import (
    _dict_to_camera_config,
    _dict_to_rigid_options_config,
    _dict_to_sim_options_config,
)
from unisis.scene.entities import BaseEntity
from unisis.utils import resolve_asset_path_preset
from unisis.validation.load_timing import SceneLoadTimingReport, log_scene_load
from unisis.validation.scene_cache import (
    try_export_offline_scene_manifest_after_materialize,
)
from unisis.validation.scene_position import resolve_position_in_entity_config
from unisis.validation.spec import SceneSpec
from unisis.validation.unity_scene_client import apply_unity_scene_client_settings


def _resolve_entity_mesh_file(bundle_dir: Path, rel: str) -> Path | None:
    """
    Resolve ``file:`` relative to the bundle YAML directory when it exists.

    Bundles may live under ``bundles/<tag>/foo.yaml`` while mesh paths stay the legacy form
    ``../assets/name.glb`` (valid for ``bundles/foo.yaml``). If the naive join misses, walk
    upward until ``<root>/assets/<basename>`` exists (e.g. ``tactile_benchmark_mini/assets``).
    """
    first = (bundle_dir / rel).resolve()
    if first.is_file():
        return first
    norm = rel.replace("\\", "/")
    if norm.startswith("mesh/"):
        stripped = (bundle_dir / norm[5:]).resolve()
        if stripped.is_file():
            return stripped
    name = Path(rel).name
    if not name:
        return first
    cur = bundle_dir.resolve()
    for _ in range(24):
        cand = (cur / "assets" / name).resolve()
        if cand.is_file():
            return cand
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


_SURFACE_TEXTURE_FIELDS = (
    "surface_texture",
    "surface_normal_texture",
    "surface_roughness_texture",
    "surface_specular_texture",
)


def _resolve_entity_surface_texture_files(
    bundle_dir: Path,
    entity_config: dict[str, Any],
) -> None:
    """Resolve relative entity surface-texture paths against the scene YAML."""
    for field in _SURFACE_TEXTURE_FIELDS:
        texture_path = entity_config.get(field)
        if not isinstance(texture_path, str):
            continue
        candidate = Path(texture_path).expanduser()
        if not candidate.is_absolute():
            entity_config[field] = str((bundle_dir / candidate).resolve())


def materialize_scene(
    sim: Unisis,
    scene: SceneSpec,
    *,
    project_root: Optional[str] = None,
    bundle_path: Optional[Union[str, Path]] = None,
    show_viewer: Optional[bool] = None,
    enable_unity_sync: Optional[bool] = None,
    tactile_fallback: bool = True,
    log_timing: bool = False,
) -> Tuple[Dict[str, BaseEntity], Dict[str, str]]:
    """
    Add entities, create_scene, add sensors, build_scene.

    Args:
        show_viewer: If set, overrides YAML ``create_scene.show_viewer`` (e.g. CLI ``-v``).
        enable_unity_sync: If set, overrides YAML ``create_scene.enable_unity_sync``.
        tactile_fallback: If True, skip tactile sensors when this Genesis build has no
            ElastomerDisplacement, still call ``build_scene`` so the demo runs like ``franka_demo``.
        log_timing: If True, print green-highlighted phase timings to stderr (excludes render/Unity).
        bundle_path: Path to the loaded YAML file (e.g. ``ValidationEngine.source_path``).
            Non-absolute entity mesh and surface-texture paths are resolved relative to this file's
            parent directory.
        Optional ``scene.offset: [x, y, z]`` is applied only on the Unity sync client (root transform),
            not in the physics backend.

    Returns:
        (entities_by_id, tactile_handle_aliases) — aliases from sensor entry `alias: left` etc.
    """
    raw = scene.raw
    pr = project_root or raw.get("project_root")
    bundle_dir: Optional[Path] = None
    if bundle_path is not None:
        bundle_dir = Path(bundle_path).expanduser().resolve().parent

    entities_out: Dict[str, BaseEntity] = {}
    tactile_aliases: Dict[str, str] = {}
    entity_list = raw.get("entities", [])
    sensor_list = raw.get("sensors", [])
    timing: Optional[SceneLoadTimingReport] = None
    mat_t0 = time.perf_counter()
    if log_timing:
        label = str(bundle_path) if bundle_path is not None else ""
        timing = SceneLoadTimingReport(
            yaml_path=label,
            entity_count=len(entity_list),
            sensor_count=len(sensor_list),
        )

    t_phase = time.perf_counter()
    for ent in entity_list:
        cfg = dict(ent)
        preset = cfg.pop("file_preset", None)
        if preset:
            cfg["file"] = resolve_asset_path_preset(str(preset), project_root=pr)
        fp = cfg.get("file")
        if isinstance(fp, str) and bundle_dir is not None:
            candidate = Path(fp).expanduser()
            if not candidate.is_absolute():
                resolved_file = _resolve_entity_mesh_file(bundle_dir, fp)
                if resolved_file is not None:
                    cfg["file"] = str(resolved_file)
        if bundle_dir is not None:
            _resolve_entity_surface_texture_files(bundle_dir, cfg)
        et = str(cfg.get("type", "")).lower()
        if et in ("mjcf", "urdf") and "file" not in cfg and preset is None:
            raise ValueError(f"Entity {cfg.get('id')}: {et} needs file or file_preset")
        eid = str(cfg.get("id") or cfg.get("name") or "")
        resolve_position_in_entity_config(cfg, entity_id=eid, episode_index=0)
        e = sim.add_entity(cfg)
        entities_out[e.id] = e
    if timing is not None:
        timing.add_entities_s = time.perf_counter() - t_phase

    t_phase = time.perf_counter()
    cam_cfg = _dict_to_camera_config(raw.get("camera"))
    sim_opt = _dict_to_sim_options_config(raw.get("sim_options"))
    rigid_opt = _dict_to_rigid_options_config(raw.get("rigid_options"))

    create_kwargs = dict(raw.get("create_scene") or {})
    show_viewer_flag = bool(create_kwargs.pop("show_viewer", False))
    if show_viewer is not None:
        show_viewer_flag = bool(show_viewer)
    enable_unity_flag = bool(create_kwargs.pop("enable_unity_sync", True))
    if enable_unity_sync is not None:
        enable_unity_flag = bool(enable_unity_sync)
    auto_build = bool(create_kwargs.pop("auto_build", False))

    apply_unity_scene_client_settings(
        sim,
        raw,
        scene_yaml_path=str(bundle_path) if bundle_path is not None else None,
    )

    sim.create_scene(
        auto_build=False,
        camera=cam_cfg,
        sim_options=sim_opt,
        rigid_options=rigid_opt,
        show_viewer=show_viewer_flag,
        enable_unity_sync=enable_unity_flag,
        **create_kwargs,
    )
    if timing is not None:
        timing.create_scene_s = time.perf_counter() - t_phase

    t_phase = time.perf_counter()
    for sensor in sensor_list:
        entity_id = sensor["entity_id"]
        cfg = dict(sensor["config"])
        alias = sensor.get("alias")
        ent = sim.get_entity(entity_id)
        if ent is None:
            raise ValueError(f"Sensor references unknown entity_id {entity_id!r}")
        try:
            hid = sim.add_entity_sensor(ent, cfg)
            if alias:
                tactile_aliases[str(alias)] = hid
        except RuntimeError as e:
            err = str(e)
            el = err.lower()
            if (
                tactile_fallback
                and cfg.get("type") == "tactile"
                and (
                    "Tactile" in err
                    or "Elastomer" in err
                    or "newton backend: tactile" in el
                    or "tactile sensors are not implemented" in el
                )
            ):
                warnings.warn(
                    "Tactile sensors skipped (Genesis: no ElastomerDisplacement in build, or Newton: tactile not implemented). "
                    "Scene still builds; use backend='genesis' with tactile support for full tactile validation.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            raise
    if timing is not None:
        timing.add_sensors_s = time.perf_counter() - t_phase

    t_phase = time.perf_counter()
    sim.build_scene(sync_entity_pose=bool(raw.get("sync_entity_pose", True)))
    if timing is not None:
        timing.build_scene_s = time.perf_counter() - t_phase
        timing.materialize_total_s = time.perf_counter() - mat_t0
        timing.emit_summary()

    try_export_offline_scene_manifest_after_materialize(
        sim, raw, entities_out, bundle_path=bundle_path
    )
    return entities_out, tactile_aliases
