"""
Materialize a scene description (YAML `scene:` block) on an Unisis instance.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

from unisis.engine.config import (
    dict_to_camera_config,
    dict_to_rigid_options_config,
    dict_to_sim_options_config,
)
from unisis.scene.entities import BaseEntity
from unisis.scene.position import resolve_position_in_entity_config
from unisis.utils import resolve_asset_path_preset
from unisis.utils.paths import resolve_project_root
from unisis.validation.load_timing import SceneLoadTimingReport
from unisis.validation.scene_cache import (
    try_export_offline_scene_manifest_after_materialize,
)
from unisis.validation.spec import SceneSpec
from unisis.validation.unity_scene_client import apply_unity_scene_client_settings

if TYPE_CHECKING:
    from unisis import Unisis


def resolve_entity_mesh_file(bundle_dir: Path, rel: str) -> Path | None:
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
    repo_cand = (Path(resolve_project_root()) / rel).resolve()
    if repo_cand.is_file():
        return repo_cand
    return None


_SURFACE_TEXTURE_FIELDS = (
    "surface_texture",
    "surface_normal_texture",
    "surface_roughness_texture",
    "surface_specular_texture",
)


def normalize_scene_sensor_entry(
    sensor: Any, index: int
) -> tuple[str, Optional[str], Optional[str], Dict[str, Any]]:
    """Validate and normalize one YAML ``scene.sensors`` entry.

    Returns ``(scope, entity_id, alias, config)`` where ``scope`` is either
    ``"scene"`` (world-space camera via ``sim.add_scene_camera``) or ``"entity"``
    (link-attached sensor via ``sim.add_entity_sensor``).
    """
    if not isinstance(sensor, dict):
        raise ValueError(f"scene.sensors[{index}] must be a mapping")
    raw_cfg = sensor.get("config")
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"scene.sensors[{index}].config must be a mapping")
    cfg = dict(raw_cfg)

    raw_scope = sensor.get("scope")
    if raw_scope is None:
        scope = "entity"
    else:
        scope = str(raw_scope).strip().lower()
    if scope not in ("entity", "scene"):
        raise ValueError(
            f"scene.sensors[{index}].scope must be 'entity' or 'scene', got {raw_scope!r}"
        )

    raw_alias = sensor.get("alias")
    alias = str(raw_alias).strip() if raw_alias is not None and str(raw_alias).strip() else None

    raw_entity_id = sensor.get("entity_id")
    entity_id = (
        str(raw_entity_id).strip()
        if raw_entity_id is not None and str(raw_entity_id).strip()
        else None
    )

    if scope == "scene":
        if entity_id is not None:
            raise ValueError(
                f"scene.sensors[{index}] with scope='scene' must not set entity_id ({entity_id!r})"
            )
        sensor_type = str(cfg.get("type", "camera")).strip().lower()
        if sensor_type != "camera":
            raise ValueError(
                f"scene.sensors[{index}] with scope='scene' only supports config.type='camera', got {sensor_type!r}"
            )
        cfg["type"] = "camera"
        return "scene", None, alias, cfg

    if entity_id is None:
        raise ValueError(
            f"scene.sensors[{index}] requires entity_id (or set scope: scene for world-space cameras)"
        )
    return "entity", entity_id, alias, cfg


def resolve_entity_surface_texture_files(
    bundle_dir: Path,
    entity_config: dict[str, Any],
) -> None:
    """Resolve relative entity surface-texture paths against the scene YAML or repo root."""
    repo_root = Path(resolve_project_root())
    for field in _SURFACE_TEXTURE_FIELDS:
        texture_path = entity_config.get(field)
        if not isinstance(texture_path, str):
            continue
        candidate = Path(texture_path).expanduser()
        if not candidate.is_absolute():
            rel_bundle = (bundle_dir / candidate).resolve()
            if rel_bundle.is_file():
                entity_config[field] = str(rel_bundle)
            else:
                rel_repo = (repo_root / candidate).resolve()
                if rel_repo.is_file():
                    entity_config[field] = str(rel_repo)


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
        tactile_fallback: If True, skip tactile sensors when the active backend does not
            support tactile probes, still calling ``build_scene``.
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
    entity_list = raw.get("entities") or []
    sensor_list = raw.get("sensors") or []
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
                resolved_file = resolve_entity_mesh_file(bundle_dir, fp)
                if resolved_file is not None:
                    cfg["file"] = str(resolved_file)
        if bundle_dir is not None:
            resolve_entity_surface_texture_files(bundle_dir, cfg)
            flex = cfg.get("flex")
            if isinstance(flex, dict):
                flex_fp = flex.get("file")
                if isinstance(flex_fp, str) and not Path(flex_fp).expanduser().is_absolute():
                    resolved_flex = resolve_entity_mesh_file(bundle_dir, flex_fp)
                    if resolved_flex is not None:
                        flex = dict(flex)
                        flex["file"] = str(resolved_flex)
                        cfg["flex"] = flex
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
    cam_cfg = dict_to_camera_config(raw.get("camera"))
    sim_opt = dict_to_sim_options_config(raw.get("sim_options"))
    rigid_opt = dict_to_rigid_options_config(raw.get("rigid_options"))

    create_kwargs = dict(raw.get("create_scene") or {})
    show_viewer_flag = bool(create_kwargs.pop("show_viewer", False))
    if show_viewer is not None:
        show_viewer_flag = bool(show_viewer)
    enable_unity_flag = bool(create_kwargs.pop("enable_unity_sync", True))
    if enable_unity_sync is not None:
        enable_unity_flag = bool(enable_unity_sync)
    create_kwargs.pop("auto_build", None)

    if enable_unity_flag:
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
    seen_aliases: set[str] = set()
    for idx, sensor in enumerate(sensor_list):
        scope, entity_id, alias, cfg = normalize_scene_sensor_entry(sensor, idx)
        if alias is not None:
            if alias in seen_aliases:
                raise ValueError(f"Duplicate sensor alias {alias!r} in scene.sensors")
            seen_aliases.add(alias)
        if scope == "scene":
            hid = sim.add_scene_camera(cfg)
            if alias is not None:
                tactile_aliases[alias] = hid
            continue
        assert entity_id is not None
        ent = sim.get_entity(entity_id)
        if ent is None:
            raise ValueError(f"Sensor references unknown entity_id {entity_id!r}")
        try:
            hid = sim.add_entity_sensor(ent, cfg)
            if alias is not None:
                tactile_aliases[alias] = hid
        except RuntimeError as e:
            err_lower = str(e).lower()
            if (
                tactile_fallback
                and cfg.get("type") == "tactile"
                and ("tactile" in err_lower or "elastomer" in err_lower)
            ):
                backend_label = (
                    getattr(sim, "backend_name", None)
                    or getattr(sim, "_backend_name", None)
                    or "active backend"
                )
                warnings.warn(
                    f"Tactile sensors skipped on backend {backend_label!r} ({e}). "
                    "Scene still builds without tactile sensing.",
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

    if enable_unity_flag:
        try_export_offline_scene_manifest_after_materialize(
            sim, raw, entities_out, bundle_path=bundle_path
        )
    return entities_out, tactile_aliases
