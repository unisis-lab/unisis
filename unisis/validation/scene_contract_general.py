"""General structural contract validation for Unisis YAML scenes."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from unisis.scene.position import parse_position_spec
from unisis.validation.scene import normalize_scene_sensor_entry

_ROBOT_TOKENS: tuple[str, ...] = (
    "franka",
    "panda",
    "r5a",
    "realbot29",
    "realbots29",
    "rizon",
    "umi",
    "g1",
    "h1",
    "go2",
    "ur5",
    "atlas",
    "icub",
    "shadow_hand",
    "so101",
    "r1",
    "r2",
    "talos",
)


def make_scene_error(
    *,
    category: str,
    description: str,
    severity: str = "error",
    entities: list[str] | None = None,
    evidence: dict[str, Any] | None = None,
    suggested_fix: str | None = None,
) -> dict[str, Any]:
    """Build a structured scene check or validation issue dictionary."""
    return {
        "category": category,
        "severity": severity,
        "entities": list(entities or ()),
        "description": description,
        "evidence": dict(evidence or {}),
        "suggested_fix": suggested_fix or "",
    }


def _file_robot_marker(raw_file: Any) -> str:
    """Extract basename (plus relative path under ``robots/`` when present) for token matching."""
    text = str(raw_file or "").strip()
    if not text:
        return ""
    path = Path(text.replace("\\", "/"))
    parts_lower = [p.lower() for p in path.parts]
    if "robots" in parts_lower:
        idx = len(parts_lower) - 1 - parts_lower[::-1].index("robots")
        return "/".join(parts_lower[idx + 1 :])
    return path.name.lower()


@lru_cache(maxsize=8)
def _robot_token_pattern(tokens: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in tokens) + r")(?![a-z0-9])"
    )


def matches_robot_tokens(
    entity_cfg: Mapping[str, Any],
    tokens: Sequence[str] = _ROBOT_TOKENS,
    *,
    allowed_types: frozenset[str] = frozenset({"urdf", "mjcf", "usd"}),
) -> bool:
    """Return True if an articulated entity config matches any robot token on word boundaries."""
    if entity_cfg.get("robot") is False:
        return False
    if bool(entity_cfg.get("robot", False)) or entity_cfg.get("robot_adapter") is not None:
        return True
    entity_type = str(entity_cfg.get("type", "")).strip().lower()
    if entity_type not in allowed_types:
        return False
    marker = " ".join(
        part
        for part in (
            str(entity_cfg.get("id", "") or "").lower(),
            str(entity_cfg.get("name", "") or "").lower(),
            str(entity_cfg.get("file_preset", "") or "").lower(),
            _file_robot_marker(entity_cfg.get("file")),
        )
        if part
    )
    if not marker:
        return False
    return _robot_token_pattern(tuple(tokens)).search(marker) is not None


def is_robot_like_entity(entity_cfg: Mapping[str, Any]) -> bool:
    """Return True if an entity config represents a robot or articulated manipulator."""
    return matches_robot_tokens(entity_cfg, _ROBOT_TOKENS)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_vec(val: Any, length: int) -> list[float] | None:
    if not isinstance(val, (list, tuple)) or len(val) != length:
        return None
    if not all(_is_real_number(x) for x in val):
        return None
    return [float(x) for x in val]


def _validate_top_level_blocks(
    scene_raw: Mapping[str, Any], errors: list[dict[str, Any]]
) -> None:
    cs = scene_raw.get("create_scene")
    if cs is not None:
        if isinstance(cs, bool) or not isinstance(cs, Mapping):
            errors.append(
                make_scene_error(
                    category="schema_error",
                    description="scene.create_scene must be a mapping (never a bare boolean).",
                    evidence={"value": cs},
                    suggested_fix="Replace create_scene with {show_viewer: false, enable_unity_sync: false, auto_build: false}.",
                )
            )

    cam = scene_raw.get("camera")
    if cam is not None:
        if not isinstance(cam, Mapping):
            errors.append(
                make_scene_error(
                    category="schema_error",
                    description="scene.camera must be a mapping.",
                    suggested_fix="Provide scene.camera as {camera_pos: [...], camera_lookat: [...], camera_fov: 45, max_FPS: 60}.",
                )
            )
        elif "pos" in cam and "camera_pos" not in cam:
            errors.append(
                make_scene_error(
                    category="schema_error",
                    description="scene.camera uses 'pos' instead of 'camera_pos'.",
                    suggested_fix="Rename camera.pos/lookat/fov to camera_pos/camera_lookat/camera_fov.",
                )
            )

    sim_opt = scene_raw.get("sim_options")
    if sim_opt is not None:
        if not isinstance(sim_opt, Mapping):
            errors.append(
                make_scene_error(
                    category="schema_error",
                    description="scene.sim_options must be a mapping.",
                )
            )
        else:
            if "timestep" in sim_opt and "dt" not in sim_opt:
                errors.append(
                    make_scene_error(
                        category="schema_error",
                        description="scene.sim_options must use key 'dt' (seconds), not 'timestep'.",
                        suggested_fix="Rename sim_options.timestep to sim_options.dt.",
                    )
                )
            dt = sim_opt.get("dt")
            if dt is not None and (not _is_real_number(dt) or float(dt) <= 0.0):
                errors.append(
                    make_scene_error(
                        category="schema_error",
                        description=f"scene.sim_options.dt must be a positive finite number, got {dt!r}.",
                        suggested_fix="Set sim_options.dt to a positive step size such as 0.002.",
                    )
                )
            grav = sim_opt.get("gravity")
            if grav is not None and _check_vec(grav, 3) is None:
                errors.append(
                    make_scene_error(
                        category="schema_error",
                        description=f"scene.sim_options.gravity must be 3 finite numbers, got {grav!r}.",
                        suggested_fix="Set sim_options.gravity to [0.0, 0.0, -9.81].",
                    )
                )

    rigid = scene_raw.get("rigid_options")
    if rigid is not None and not isinstance(rigid, Mapping):
        errors.append(
            make_scene_error(
                category="schema_error",
                description="scene.rigid_options must be a mapping.",
            )
        )


def _validate_entity_pose_and_scale(
    ent: Mapping[str, Any], eid: str, errors: list[dict[str, Any]]
) -> None:
    if "pos" in ent and "position" not in ent:
        errors.append(
            make_scene_error(
                category="schema_error",
                entities=[eid],
                description=f"Entity {eid!r} uses 'pos' instead of 'position'.",
                suggested_fix="Rename entity key 'pos' to 'position'.",
            )
        )

    if "position" in ent and ent["position"] is not None:
        pos = ent["position"]
        try:
            spec = parse_position_spec(pos)
            for axis in (spec.x, spec.y, spec.z):
                if not (_is_real_number(axis.low) and _is_real_number(axis.high)):
                    raise ValueError("position coordinates must be finite numbers")
        except (ValueError, TypeError) as exc:
            errors.append(
                make_scene_error(
                    category="schema_error",
                    entities=[eid],
                    description=f"Entity {eid!r} has invalid position: {exc}",
                    evidence={"position": pos},
                    suggested_fix="Set position to [x, y, z] finite floats or {x, y, z} / {min, max} spec.",
                )
            )

    has_quat = ent.get("rotation") is not None or ent.get("quat") is not None
    has_euler = ent.get("euler") is not None
    if has_quat and has_euler:
        errors.append(
            make_scene_error(
                category="schema_error",
                entities=[eid],
                description=f"Entity {eid!r} specifies both quaternion (rotation/quat) and euler.",
                suggested_fix="Specify only one orientation field: either rotation [w, x, y, z] or euler [rx, ry, rz].",
            )
        )

    for qkey in ("rotation", "quat"):
        if ent.get(qkey) is not None:
            q = _check_vec(ent[qkey], 4)
            if q is None:
                errors.append(
                    make_scene_error(
                        category="schema_error",
                        entities=[eid],
                        description=f"Entity {eid!r} {qkey} must be a 4-element [w, x, y, z] finite vector.",
                        suggested_fix="Use normalized WXYZ quaternion such as [1.0, 0.0, 0.0, 0.0].",
                    )
                )
            else:
                norm = math.sqrt(sum(v * v for v in q))
                if norm < 1e-6:
                    errors.append(
                        make_scene_error(
                            category="invalid_quaternion",
                            entities=[eid],
                            description=f"Entity {eid!r} {qkey} has near-zero norm ({norm:.6g}).",
                            suggested_fix="Use identity quaternion [1.0, 0.0, 0.0, 0.0].",
                        )
                    )
                elif not (0.95 <= norm <= 1.05):
                    unit = [round(v / norm, 6) for v in q]
                    errors.append(
                        make_scene_error(
                            category="invalid_quaternion",
                            entities=[eid],
                            description=f"Entity {eid!r} {qkey} is not unit-normalized (norm={norm:.4f}).",
                            evidence={"norm": norm, qkey: q},
                            suggested_fix=f"Normalize {qkey} to {unit}.",
                        )
                    )

    if ent.get("euler") is not None and _check_vec(ent["euler"], 3) is None:
        errors.append(
            make_scene_error(
                category="schema_error",
                entities=[eid],
                description=f"Entity {eid!r} euler must be a 3-element finite vector [rx, ry, rz].",
            )
        )

    scale = ent.get("scale")
    if scale is not None:
        ok = (_is_real_number(scale) and float(scale) > 0.0) or (
            (vec := _check_vec(scale, 3)) is not None and all(v > 0.0 for v in vec)
        )
        if not ok:
            errors.append(
                make_scene_error(
                    category="schema_error",
                    entities=[eid],
                    description=f"Entity {eid!r} scale must be a positive float or [sx, sy, sz] positive floats.",
                    evidence={"scale": scale},
                )
            )


def _validate_entity_shape_fields(
    ent: Mapping[str, Any], eid: str, errors: list[dict[str, Any]]
) -> None:
    et = str(ent.get("type", "")).strip().lower()
    if not et:
        errors.append(
            make_scene_error(
                category="schema_error",
                entities=[eid],
                description=f"Entity {eid!r} is missing 'type'.",
                suggested_fix="Specify entity type (e.g. plane, box, sphere, cylinder, mesh, urdf, mjcf).",
            )
        )
        return
    if et == "box":
        sz = _check_vec(ent.get("size"), 3)
        if sz is None or any(v <= 0.0 for v in sz):
            errors.append(
                make_scene_error(
                    category="schema_error",
                    entities=[eid],
                    description=f"Box entity {eid!r} requires positive size [sx, sy, sz].",
                )
            )
    elif et == "sphere":
        rad = ent.get("radius")
        if not _is_real_number(rad) or float(rad) <= 0.0:
            errors.append(
                make_scene_error(
                    category="schema_error",
                    entities=[eid],
                    description=f"Sphere entity {eid!r} requires positive radius.",
                )
            )
    elif et in ("cylinder", "capsule"):
        rad = ent.get("radius")
        height = ent.get("height")
        if not _is_real_number(rad) or float(rad) <= 0.0 or not _is_real_number(height) or float(height) <= 0.0:
            errors.append(
                make_scene_error(
                    category="schema_error",
                    entities=[eid],
                    description=f"{et.capitalize()} entity {eid!r} requires positive radius and height.",
                )
            )
    elif et == "mesh":
        fp = ent.get("file")
        if not isinstance(fp, str) or not fp.strip():
            errors.append(
                make_scene_error(
                    category="schema_error",
                    entities=[eid],
                    description=f"Mesh entity {eid!r} requires non-empty 'file'.",
                )
            )
    elif et in ("urdf", "mjcf", "usd"):
        fp = ent.get("file")
        preset = ent.get("file_preset")
        has_file = isinstance(fp, str) and bool(fp.strip())
        has_preset = isinstance(preset, str) and bool(preset.strip())
        if not has_file and not has_preset:
            errors.append(
                make_scene_error(
                    category="schema_error",
                    entities=[eid],
                    description=f"Entity {eid!r} of type {et!r} requires 'file' or 'file_preset'.",
                )
            )


def _validate_scene_camera_config(
    cfg: Mapping[str, Any], index: int, alias: str | None, errors: list[dict[str, Any]]
) -> None:
    label = alias or f"scene.sensors[{index}]"
    pos = _check_vec(cfg.get("pos", (0.0, -2.0, 1.0)), 3)
    lookat = _check_vec(cfg.get("lookat", (0.0, 0.0, 0.5)), 3)
    up = _check_vec(cfg.get("up", (0.0, 0.0, 1.0)), 3)
    if pos is None or lookat is None or up is None:
        errors.append(
            make_scene_error(
                category="camera_config_error",
                description=f"Scene camera {label!r} requires finite 3D vectors for pos/lookat/up.",
                suggested_fix="Set pos, lookat, and up as 3-element finite float lists.",
            )
        )
    else:
        fwd = [lookat[k] - pos[k] for k in range(3)]
        fwd_norm = math.sqrt(sum(v * v for v in fwd))
        if fwd_norm < 1e-6:
            errors.append(
                make_scene_error(
                    category="camera_config_error",
                    description=f"Scene camera {label!r} pos and lookat are identical.",
                    suggested_fix="Separate camera pos and lookat by at least 0.05m.",
                )
            )
        else:
            cross = (
                fwd[1] * up[2] - fwd[2] * up[1],
                fwd[2] * up[0] - fwd[0] * up[2],
                fwd[0] * up[1] - fwd[1] * up[0],
            )
            if math.sqrt(sum(v * v for v in cross)) < 1e-6:
                errors.append(
                    make_scene_error(
                        category="camera_config_error",
                        description=f"Scene camera {label!r} 'up' vector is parallel to viewing direction.",
                        suggested_fix="Use an up vector not collinear with (lookat - pos), e.g. [0, 1, 0] for top-down.",
                    )
                )

    fov = cfg.get("fov", 60.0)
    if not _is_real_number(fov) or not (0.0 < float(fov) < 180.0):
        errors.append(
            make_scene_error(
                category="camera_config_error",
                description=f"Scene camera {label!r} fov must be in (0, 180), got {fov!r}.",
            )
        )
    res = cfg.get("res", (320, 240))
    if (
        not isinstance(res, (list, tuple))
        or len(res) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) <= 0 for v in res)
    ):
        errors.append(
            make_scene_error(
                category="camera_config_error",
                description=f"Scene camera {label!r} res must be [width, height] positive integers, got {res!r}.",
            )
        )
    near = cfg.get("near", 0.05)
    far = cfg.get("far", 100.0)
    if (
        not _is_real_number(near)
        or not _is_real_number(far)
        or float(near) <= 0.0
        or float(far) <= float(near)
    ):
        errors.append(
            make_scene_error(
                category="camera_config_error",
                description=f"Scene camera {label!r} clipping planes must satisfy 0 < near < far.",
            )
        )


def validate_general_scene(
    scene_raw: Mapping[str, Any], *, require_cameras: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate general Unisis scene structure across primitives, meshes, robots, and sensors.

    Returns ``(errors, warnings)`` as structured issue dictionaries.
    """
    errors: list[dict[str, Any]] = []
    warnings_out: list[dict[str, Any]] = []

    if not isinstance(scene_raw, Mapping):
        errors.append(
            make_scene_error(
                category="schema_error",
                description="Scene root must be a YAML mapping.",
            )
        )
        return errors, warnings_out

    _validate_top_level_blocks(scene_raw, errors)

    ents = scene_raw.get("entities")
    declared_ids: set[str] = set()
    if not isinstance(ents, list) or len(ents) == 0:
        errors.append(
            make_scene_error(
                category="schema_error",
                description="scene.entities must be a non-empty list of entity mappings.",
                suggested_fix="Add at least one entity under scene.entities.",
            )
        )
    else:
        for idx, ent in enumerate(ents):
            if not isinstance(ent, Mapping):
                errors.append(
                    make_scene_error(
                        category="schema_error",
                        description=f"scene.entities[{idx}] must be a mapping.",
                    )
                )
                continue
            raw_id = ent.get("id") if ent.get("id") is not None else ent.get("name")
            eid = str(raw_id).strip() if raw_id is not None else ""
            if not eid:
                errors.append(
                    make_scene_error(
                        category="schema_error",
                        description=f"scene.entities[{idx}] is missing a non-empty 'id'.",
                    )
                )
                eid = f"entities[{idx}]"
            elif eid in declared_ids:
                errors.append(
                    make_scene_error(
                        category="duplicate_entity_id",
                        entities=[eid],
                        description=f"Duplicate entity id {eid!r} in scene.entities.",
                        suggested_fix="Give each entity a unique id.",
                    )
                )
            else:
                declared_ids.add(eid)
            _validate_entity_shape_fields(ent, eid, errors)
            _validate_entity_pose_and_scale(ent, eid, errors)

    sensors = scene_raw.get("sensors")
    scene_camera_count = 0
    if sensors is not None:
        if not isinstance(sensors, list):
            errors.append(
                make_scene_error(
                    category="schema_error",
                    description="scene.sensors must be a list.",
                )
            )
        else:
            seen_aliases: set[str] = set()
            for idx, sensor in enumerate(sensors):
                try:
                    scope, entity_id, alias, cfg = normalize_scene_sensor_entry(sensor, idx)
                except ValueError as exc:
                    errors.append(
                        make_scene_error(
                            category="sensor_config_error",
                            description=str(exc),
                        )
                    )
                    continue
                if alias is not None:
                    if alias in seen_aliases:
                        errors.append(
                            make_scene_error(
                                category="duplicate_sensor_alias",
                                description=f"Duplicate sensor alias {alias!r} in scene.sensors.",
                            )
                        )
                    seen_aliases.add(alias)
                if scope == "scene":
                    scene_camera_count += 1
                    _validate_scene_camera_config(cfg, idx, alias, errors)
                elif entity_id is not None and entity_id not in declared_ids:
                    errors.append(
                        make_scene_error(
                            category="unknown_sensor_entity",
                            entities=[entity_id],
                            description=f"Sensor [{idx}] references unknown entity_id {entity_id!r}.",
                            suggested_fix="Set entity_id to an existing entity id or set scope: scene.",
                        )
                    )

    if require_cameras and scene_camera_count == 0:
        errors.append(
            make_scene_error(
                category="missing_camera",
                description="At least one scene-level camera (scope: scene) is required.",
                suggested_fix="Add a sensor entry with scope: scene and config: {type: camera, pos, lookat, res, fov}.",
            )
        )

    return errors, warnings_out
