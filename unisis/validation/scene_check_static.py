"""Static scene validation, asset resolution, mesh geometry checks, and SHA-256 digests."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from unisis.utils import resolve_asset_path_preset
from unisis.utils.paths import resolve_project_root
from unisis.validation.scene import resolve_entity_mesh_file
from unisis.validation.scene_contract_general import (
    make_scene_error,
    validate_general_scene,
)
from unisis.validation.spec import load_bundle

MESH_SUFFIXES = frozenset({".glb", ".gltf", ".obj", ".stl", ".ply", ".dae"})

_TEXTURE_FIELDS = (
    "surface_texture",
    "surface_normal_texture",
    "surface_roughness_texture",
    "surface_specular_texture",
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_git_lfs_pointer(path: Path) -> bool:
    """Return True if a file is an unmaterialized Git LFS pointer stub."""
    try:
        with path.open("rb") as handle:
            prefix = handle.read(64)
    except OSError:
        return False
    return prefix.startswith(b"version https://git-lfs.github.com/spec/v1")


def resolve_scene_asset_file(
    raw_ref: str,
    *,
    scene_dir: Path,
    project_root: str | None = None,
) -> Path | None:
    """Resolve a scene asset reference against the bundle directory, repo root, or CWD."""
    candidate = Path(raw_ref).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
        return resolved if resolved.is_file() else None
    rel_scene = (scene_dir / candidate).resolve()
    if rel_scene.is_file():
        return rel_scene
    try:
        mesh_found = resolve_entity_mesh_file(scene_dir, raw_ref)
    except OSError:
        mesh_found = None
    if mesh_found is not None and mesh_found.is_file():
        return mesh_found
    root = Path(project_root or resolve_project_root()).resolve()
    rel_root = (root / candidate).resolve()
    if rel_root.is_file():
        return rel_root
    rel_cwd = (Path.cwd() / candidate).resolve()
    if rel_cwd.is_file():
        return rel_cwd
    return None


def inspect_mesh_geometry(mesh_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Validate mesh vertices/bounds using trimesh when installed.

    Returns ``(summary_dict, error_message)``. When trimesh is unavailable,
    returns ``(None, None)``.
    """
    if mesh_path.suffix.lower() not in MESH_SUFFIXES:
        return None, None
    try:
        import numpy as np
        import trimesh
    except ImportError:
        return None, None

    try:
        loaded = trimesh.load(str(mesh_path), force="scene", process=False)
    except Exception as exc:
        return None, f"Failed to parse mesh {mesh_path.name}: {exc}"

    geometries = (
        list(loaded.geometry.values())
        if isinstance(loaded, trimesh.Scene)
        else [loaded]
    )
    if not geometries:
        return None, f"Mesh {mesh_path.name} contains zero geometry nodes."

    total_vertices = 0
    total_faces = 0
    min_pt: list[float] | None = None
    max_pt: list[float] | None = None
    for geom in geometries:
        verts = getattr(geom, "vertices", None)
        if verts is None or len(verts) == 0:
            continue
        arr = np.asarray(verts, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
            return None, f"Mesh {mesh_path.name} contains non-finite or malformed vertices."
        total_vertices += int(arr.shape[0])
        faces = getattr(geom, "faces", None)
        if faces is not None:
            total_faces += int(len(faces))
        lo = np.min(arr, axis=0)
        hi = np.max(arr, axis=0)
        if min_pt is None or max_pt is None:
            min_pt = [float(x) for x in lo]
            max_pt = [float(x) for x in hi]
        else:
            min_pt = [min(min_pt[k], float(lo[k])) for k in range(3)]
            max_pt = [max(max_pt[k], float(hi[k])) for k in range(3)]

    if total_vertices == 0 or min_pt is None or max_pt is None:
        return None, f"Mesh {mesh_path.name} has zero vertices."

    extents = [max_pt[k] - min_pt[k] for k in range(3)]
    if not all(math.isfinite(v) for v in extents) or max(extents) <= 0.0:
        return None, f"Mesh {mesh_path.name} has degenerate bounding box extents {extents}."

    return (
        {
            "vertex_count": total_vertices,
            "face_count": total_faces,
            "bounds_min": [round(v, 6) for v in min_pt],
            "bounds_max": [round(v, 6) for v in max_pt],
            "extents": [round(v, 6) for v in extents],
        },
        None,
    )


def _iter_entity_asset_refs(entity: dict[str, Any]) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    fp = entity.get("file")
    if isinstance(fp, str) and fp.strip():
        refs.append(("file", fp.strip()))
    flex = entity.get("flex")
    if isinstance(flex, dict):
        flex_fp = flex.get("file")
        if isinstance(flex_fp, str) and flex_fp.strip():
            refs.append(("flex.file", flex_fp.strip()))
    for field in _TEXTURE_FIELDS:
        tex = entity.get(field)
        if isinstance(tex, str) and tex.strip():
            refs.append((field, tex.strip()))
    return refs


def run_static_scene_validation(
    scene_path: Path,
    *,
    project_root: str | None = None,
    require_cameras: bool = False,
) -> dict[str, Any]:
    """Run static schema, path portability, asset, LFS, mesh, and SHA-256 validation."""
    resolved_yaml = Path(scene_path).expanduser().resolve()
    if not resolved_yaml.is_file():
        raise FileNotFoundError(f"Scene YAML not found: {resolved_yaml}")

    scene_spec, _task = load_bundle(resolved_yaml)
    if scene_spec is None:
        raise ValueError(f"YAML does not define a scene block or entities: {resolved_yaml}")

    scene_raw = scene_spec.raw
    errors, warnings_out = validate_general_scene(scene_raw, require_cameras=require_cameras)
    digests: dict[str, str] = {"scene.yaml": sha256_file(resolved_yaml)}
    mesh_summaries: dict[str, dict[str, Any]] = {}
    resolved_assets: dict[str, str] = {}
    asset_references: list[dict[str, Any]] = []

    scene_dir = resolved_yaml.parent
    repo_root = Path(project_root or resolve_project_root()).resolve()
    entity_ids: list[str] = []
    camera_aliases: list[str] = []

    for sensor in scene_raw.get("sensors") or []:
        if isinstance(sensor, dict) and str(sensor.get("scope", "")).lower() == "scene":
            alias = sensor.get("alias")
            if alias is not None and str(alias).strip():
                camera_aliases.append(str(alias).strip())

    for ent in scene_raw.get("entities") or []:
        if not isinstance(ent, dict):
            continue
        eid = str(ent.get("id") or ent.get("name") or "")
        if eid:
            entity_ids.append(eid)

        preset = ent.get("file_preset")
        if isinstance(preset, str) and preset.strip():
            try:
                preset_path = Path(
                    resolve_asset_path_preset(preset.strip(), project_root=project_root)
                ).resolve()
                digest_key = f"preset:{preset.strip()}"
                digests[digest_key] = sha256_file(preset_path)
                resolved_assets[digest_key] = str(preset_path)
            except (ValueError, FileNotFoundError) as exc:
                errors.append(
                    make_scene_error(
                        category="missing_asset",
                        entities=[eid] if eid else [],
                        description=f"Entity {eid or '<unknown>'!r} failed to resolve file_preset {preset!r}: {exc}",
                        suggested_fix="Choose a valid preset from `unisis scene catalog --kind robots`.",
                    )
                )

        for field_name, raw_ref in _iter_entity_asset_refs(ent):
            raw_path = Path(raw_ref).expanduser()
            resolved = resolve_scene_asset_file(
                raw_ref, scene_dir=scene_dir, project_root=project_root
            )
            if resolved is None:
                errors.append(
                    make_scene_error(
                        category="missing_asset",
                        entities=[eid] if eid else [],
                        description=f"Entity {eid or '<unknown>'!r} {field_name}={raw_ref!r} could not be resolved.",
                        evidence={"field": field_name, "ref": raw_ref},
                        suggested_fix="Set a valid path relative to the scene YAML or repository root.",
                    )
                )
                continue

            if raw_path.is_absolute():
                in_scene = resolved.is_relative_to(scene_dir)
                in_repo = resolved.is_relative_to(repo_root)
                if not in_scene and not in_repo:
                    warnings_out.append(
                        make_scene_error(
                            category="non_portable_path",
                            severity="warning",
                            entities=[eid] if eid else [],
                            description=f"Entity {eid or '<unknown>'!r} {field_name} uses an external absolute path {raw_ref!r}.",
                            suggested_fix="Prefer paths relative to scene.yaml or repo assets/ for portability.",
                        )
                    )

            digest_key = f"asset:{raw_ref}"
            resolved_assets[digest_key] = str(resolved)
            asset_references.append(
                {
                    "entity_id": eid,
                    "field": field_name,
                    "ref": raw_ref,
                    "digest_key": digest_key,
                }
            )
            if is_git_lfs_pointer(resolved):
                errors.append(
                    make_scene_error(
                        category="lfs_pointer",
                        entities=[eid] if eid else [],
                        description=f"Referenced asset {raw_ref!r} is an unpulled Git LFS pointer stub.",
                        evidence={"resolved_path": str(resolved)},
                        suggested_fix="Run `git lfs pull` inside the assets submodule or provide a materialized mesh.",
                    )
                )
                continue

            digests[digest_key] = sha256_file(resolved)
            if field_name in ("file", "flex.file"):
                summary, mesh_err = inspect_mesh_geometry(resolved)
                if mesh_err is not None:
                    errors.append(
                        make_scene_error(
                            category="invalid_mesh",
                            entities=[eid] if eid else [],
                            description=mesh_err,
                            evidence={"field": field_name, "ref": raw_ref},
                            suggested_fix="Export a valid non-empty triangle mesh (.glb/.obj/.stl) with finite vertices.",
                        )
                    )
                elif summary is not None and eid:
                    mesh_summaries[eid] = summary

    return {
        "schema": "unisis.scene_validation/v1",
        "passed": len(errors) == 0,
        "scene_path": str(resolved_yaml),
        "entity_count": len(entity_ids),
        "entity_ids": entity_ids,
        "camera_aliases": camera_aliases,
        "digests": digests,
        "asset_references": asset_references,
        "mesh_summaries": mesh_summaries,
        "errors": errors,
        "warnings": warnings_out,
        "_resolved_assets": resolved_assets,
        "_scene_raw": scene_raw,
    }
