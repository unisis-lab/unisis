"""Local robot preset and scene asset catalog for Unisis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from unisis.utils.paths import (
    list_asset_presets,
    resolve_asset_path_preset,
    resolve_project_root,
)
from unisis.validation.scene_check_static import (
    inspect_mesh_geometry,
    is_git_lfs_pointer,
)

CATALOG_SCHEMA = "unisis.scene_catalog/v1"

_ROBOT_METADATA: dict[str, dict[str, Any]] = {
    "franka": {
        "category": "manipulator",
        "format": "mjcf",
        "robot_adapter": "franka",
        "supported_backends": ["genesis", "mujoco"],
        "default_qpos": [0.0, -0.161, 0.0, -2.444, 0.0, 2.227, 0.785, 0.04, 0.04],
        "tags": ["arm", "manipulator", "panda", "franka", "mjcf", "gripper"],
    },
    "franka_emika_urdf": {
        "category": "manipulator",
        "format": "urdf",
        "robot_adapter": "franka",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "default_qpos": [0.0, -0.161, 0.0, -2.444, 0.0, 2.227, 0.785, 0.04, 0.04],
        "tags": ["arm", "manipulator", "fr3", "franka", "urdf", "newton"],
    },
    "franka_urdf": {
        "category": "manipulator",
        "format": "urdf",
        "robot_adapter": "franka",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["arm", "manipulator", "panda", "franka", "urdf"],
    },
    "g1": {
        "category": "humanoid",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["humanoid", "unitree", "g1", "29dof", "urdf"],
    },
    "g1_dual_arm": {
        "category": "humanoid",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["humanoid", "unitree", "g1", "dual_arm", "urdf"],
    },
    "h1": {
        "category": "humanoid",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["humanoid", "unitree", "h1", "urdf"],
    },
    "atlas": {
        "category": "humanoid",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["humanoid", "atlas", "urdf"],
    },
    "icub": {
        "category": "humanoid",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["humanoid", "icub", "urdf"],
    },
    "r1": {
        "category": "humanoid",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["humanoid", "r1", "urdf"],
    },
    "r2": {
        "category": "upper_body",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["upper_body", "r2", "urdf"],
    },
    "go2": {
        "category": "quadruped",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["quadruped", "unitree", "go2", "urdf"],
    },
    "ur5": {
        "category": "manipulator",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["arm", "manipulator", "ur5", "urdf"],
    },
    "shadow_hand": {
        "category": "hand",
        "format": "urdf",
        "supported_backends": ["genesis", "mujoco", "newton"],
        "tags": ["hand", "dexterous", "shadow", "urdf"],
    },
}

_EXTRA_ROBOT_GLOBS: tuple[tuple[str, str, str, list[str]], ...] = (
    ("so101", "manipulator", "urdf", ["assets/SO101/*.urdf", "assets/SO101/**/*.urdf"]),
    ("r5a", "manipulator", "urdf", ["assets/R5a/*.urdf", "assets/R5a/**/*.urdf"]),
    ("rizon4", "manipulator", "urdf", ["assets/rizon4/*.urdf", "assets/rizon4/**/*.urdf"]),
    ("talos", "humanoid", "urdf", ["assets/talos_description/**/*.urdf"]),
)

_REPO_OBJECT_SUBDIRS: tuple[str, ...] = (
    "libero/assets/stable_hope_objects",
    "libero/assets/stable_scanned_objects",
    "libero/assets/turbosquid_objects",
    "mesh_resource",
    "pcb",
    "GPT6",
)
_OBJECT_SUFFIXES = frozenset({".glb", ".gltf", ".obj", ".stl", ".ply", ".dae", ".xml"})
_CUSTOM_DIR_SUFFIXES = frozenset({".glb", ".gltf", ".obj", ".stl", ".ply", ".dae", ".urdf", ".xml"})


def _matches_query(entry: dict[str, Any], tokens: list[str]) -> bool:
    if not tokens:
        return True
    haystack = " ".join(
        [
            str(entry.get("id", "")),
            str(entry.get("name", "")),
            str(entry.get("category", "")),
            str(entry.get("format", "")),
            str(entry.get("relative_path", "")),
            " ".join(str(t) for t in entry.get("tags", ())),
        ]
    ).lower()
    return all(tok in haystack for tok in tokens)


def _discover_robots(repo_root: Path, *, check_lfs: bool = True) -> list[dict[str, Any]]:
    robots: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    presets = list_asset_presets()
    for preset_name in sorted(presets):
        spec = presets[preset_name]
        meta = _ROBOT_METADATA.get(preset_name, {})
        resolved_path: str | None = None
        source = "preset"
        available = False
        lfs_pointer = False
        try:
            resolved = Path(resolve_asset_path_preset(preset_name, project_root=str(repo_root))).resolve()
            if resolved.is_file():
                available = True
                lfs_pointer = check_lfs and is_git_lfs_pointer(resolved)
                try:
                    rel = resolved.relative_to(repo_root).as_posix()
                    if rel.startswith(".venv/") or "site-packages" in rel:
                        source = "package"
                        resolved_path = None
                    else:
                        source = "repo"
                        resolved_path = rel
                except ValueError:
                    source = "package" if "site-packages" in str(resolved) else "external"
                    resolved_path = None
        except (ValueError, FileNotFoundError):
            resolved_path = (spec.get("relative_paths") or [spec.get("genesis_subpath")])[0]  # type: ignore[index]

        entry: dict[str, Any] = {
            "id": preset_name,
            "name": preset_name,
            "kind": "robot",
            "category": meta.get("category", "robot"),
            "format": meta.get("format", "urdf"),
            "source": source,
            "file_preset": preset_name,
            "relative_path": resolved_path,
            "available": available,
            "is_lfs_pointer": lfs_pointer,
            "supported_backends": list(meta.get("supported_backends", ["genesis", "mujoco", "newton"])),
            "tags": list(meta.get("tags", [preset_name])),
        }
        if "robot_adapter" in meta:
            entry["robot_adapter"] = meta["robot_adapter"]
        if "default_qpos" in meta:
            entry["default_qpos"] = list(meta["default_qpos"])
        robots.append(entry)
        seen_ids.add(preset_name)

    for rid, category, fmt, patterns in _EXTRA_ROBOT_GLOBS:
        matches: list[Path] = []
        for pattern in patterns:
            matches.extend(sorted(repo_root.glob(pattern)))
        for match in matches:
            if not match.is_file():
                continue
            entry_id = f"{rid}_{match.stem}" if len(matches) > 1 else rid
            if entry_id in seen_ids:
                continue
            seen_ids.add(entry_id)
            rel = match.relative_to(repo_root).as_posix()
            robots.append(
                {
                    "id": entry_id,
                    "name": match.stem,
                    "kind": "robot",
                    "category": category,
                    "format": fmt,
                    "source": "repo",
                    "relative_path": rel,
                    "available": True,
                    "is_lfs_pointer": check_lfs and is_git_lfs_pointer(match),
                    "supported_backends": ["genesis", "mujoco", "newton"],
                    "tags": [rid, category, fmt, match.stem],
                }
            )
    return robots


def _discover_objects(
    repo_root: Path,
    *,
    assets_dir: Path | None,
    with_bounds: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    objects: list[dict[str, Any]] = []
    scanned_dirs: list[str] = []
    seen_paths: set[str] = set()

    if assets_dir is not None:
        base = Path(assets_dir).expanduser().resolve()
        roots = [base] if base.is_dir() else []
        rel_anchor = base if base.is_dir() else repo_root
        allowed_suffixes = _CUSTOM_DIR_SUFFIXES
    else:
        repo_assets = (repo_root / "assets").resolve()
        roots = [repo_assets / sub for sub in _REPO_OBJECT_SUBDIRS if (repo_assets / sub).is_dir()]
        rel_anchor = repo_root
        allowed_suffixes = _OBJECT_SUFFIXES

    for scan_root in roots:
        scanned_dirs.append(str(scan_root))
        xml_dirs: set[Path] = set()
        if assets_dir is None:
            for xml_path in scan_root.rglob("*.xml"):
                if xml_path.is_file() and xml_path.parent.name not in {"meshes", "visual", "collision"}:
                    xml_dirs.add(xml_path.parent)
        for candidate in sorted(scan_root.rglob("*")):
            if not candidate.is_file():
                continue
            suffix = candidate.suffix.lower()
            if suffix not in allowed_suffixes:
                continue
            if suffix == ".xml" and candidate.parent.name in {"meshes", "visual", "collision"}:
                continue
            if assets_dir is None and suffix in {".obj", ".stl"} and candidate.parent in xml_dirs:
                continue
            try:
                rel_posix = candidate.relative_to(rel_anchor).as_posix()
            except ValueError:
                rel_posix = str(candidate)
            if rel_posix in seen_paths:
                continue
            seen_paths.add(rel_posix)

            lfs = is_git_lfs_pointer(candidate)
            parts = Path(rel_posix).parts
            if assets_dir is not None:
                category = parts[0] if len(parts) > 1 else "asset"
            elif len(parts) >= 4 and parts[0] == "assets" and parts[1] == "libero" and parts[2] == "assets":
                category = parts[3]
            elif len(parts) >= 3 and parts[0] == "assets":
                category = parts[1]
            else:
                category = parts[0] if len(parts) > 1 else "asset"
            entry: dict[str, Any] = {
                "id": candidate.stem,
                "name": candidate.stem,
                "kind": "object",
                "category": category,
                "format": suffix.lstrip("."),
                "relative_path": rel_posix,
                "available": True,
                "is_lfs_pointer": lfs,
                "tags": sorted({candidate.stem.lower(), category.lower(), suffix.lstrip(".")}),
            }
            if with_bounds and not lfs:
                summary, _err = inspect_mesh_geometry(candidate)
                if summary is not None:
                    entry["bounds_extents"] = summary["extents"]
                    entry["bounds_min"] = summary["bounds_min"]
                    entry["bounds_max"] = summary["bounds_max"]
            objects.append(entry)

    return objects, scanned_dirs


def build_scene_catalog(
    *,
    kind: str = "all",
    query: str | None = None,
    assets_dir: Path | str | None = None,
    with_bounds: bool = False,
    limit: int = 200,
    project_root: str | None = None,
) -> dict[str, Any]:
    """Build a structured JSON catalog of local Unisis robots and scene assets."""
    norm_kind = str(kind).strip().lower()
    if norm_kind not in ("all", "robots", "objects"):
        raise ValueError(f"catalog kind must be 'all', 'robots', or 'objects', got {kind!r}")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    repo_root = Path(project_root or resolve_project_root()).resolve()
    tokens = [t.strip().lower() for t in (query or "").split() if t.strip()]

    robots = _discover_robots(repo_root) if norm_kind in ("all", "robots") else []
    custom_dir = Path(assets_dir) if assets_dir is not None else None
    objects, scanned_dirs = (
        _discover_objects(repo_root, assets_dir=custom_dir, with_bounds=with_bounds)
        if norm_kind in ("all", "objects")
        else ([], [])
    )

    filtered_robots = [r for r in robots if _matches_query(r, tokens)]
    filtered_objects = [o for o in objects if _matches_query(o, tokens)]

    robot_slice = filtered_robots[:limit]
    remaining = max(0, limit - len(robot_slice))
    object_slice = filtered_objects[:remaining] if norm_kind == "all" else filtered_objects[:limit]
    total_matched = len(filtered_robots) + len(filtered_objects)
    returned = len(robot_slice) + len(object_slice)

    return {
        "schema": CATALOG_SCHEMA,
        "kind": norm_kind,
        "query": query,
        "repo_root": str(repo_root),
        "scanned_asset_dirs": scanned_dirs,
        "total_matched": total_matched,
        "returned": returned,
        "truncated": total_matched > returned,
        "robots": robot_slice,
        "objects": object_slice,
    }
