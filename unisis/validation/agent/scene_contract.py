"""
Strict structural checks for LLM-generated `bundle.scene` before writing YAML.

These mirror what `materialize_scene` / engine config expect — fail fast with explicit errors
(no silent coercion). Hand-authored bundles in benchmarks should satisfy the same rules.
"""

from __future__ import annotations

from typing import Any


def validate_llm_scene_contract(scene: dict[str, Any]) -> None:
    """Raise ValueError if scene is not engine-compatible (Unisis validation mini bundles)."""
    if not isinstance(scene, dict):
        raise ValueError("scene must be a mapping")

    cs = scene.get("create_scene")
    if cs is None:
        raise ValueError("scene.create_scene is required (must be a mapping, not omitted).")
    if isinstance(cs, bool):
        raise ValueError(
            "scene.create_scene must be a mapping with show_viewer, enable_unity_sync, auto_build — "
            "never a bare boolean."
        )
    if not isinstance(cs, dict):
        raise ValueError("scene.create_scene must be a mapping.")
    for k in ("show_viewer", "enable_unity_sync", "auto_build"):
        if k not in cs:
            raise ValueError(f"scene.create_scene must include boolean key {k!r}.")

    cam = scene.get("camera")
    if not isinstance(cam, dict):
        raise ValueError("scene.camera must be a mapping.")
    if "pos" in cam and "camera_pos" not in cam:
        raise ValueError("Use camera_pos / camera_lookat / camera_fov / max_FPS — not pos/lookat.")
    for req in ("camera_pos", "camera_lookat", "camera_fov", "max_FPS"):
        if req not in cam:
            raise ValueError(f"scene.camera must include {req!r}.")

    sim = scene.get("sim_options")
    if not isinstance(sim, dict):
        raise ValueError("scene.sim_options must be a mapping.")
    if "timestep" in sim and "dt" not in sim:
        raise ValueError("scene.sim_options must use key dt (seconds), not timestep.")
    if "dt" not in sim:
        raise ValueError("scene.sim_options must include dt.")
    if "gravity" not in sim:
        raise ValueError("scene.sim_options must include gravity.")

    rigid = scene.get("rigid_options")
    if not isinstance(rigid, dict):
        raise ValueError("scene.rigid_options must be a mapping.")
    for req in ("iterations", "ls_iterations", "noslip_iterations", "constraint_timeconst", "tolerance"):
        if req not in rigid:
            raise ValueError(f"scene.rigid_options must include {req!r} (see existing franka bundles).")

    ents = scene.get("entities")
    if not isinstance(ents, list) or not ents:
        raise ValueError("scene.entities must be a non-empty list.")
    for i, e in enumerate(ents):
        if not isinstance(e, dict) or not e.get("id"):
            raise ValueError(f"scene.entities[{i}] must be a dict with id.")
        if "pos" in e and "position" not in e:
            raise ValueError(
                f"entity {e.get('id')!r}: use position / rotation / scale — not pos."
            )
        et = str(e.get("type", "")).lower()
        if et == "mesh" and not e.get("file"):
            raise ValueError(f"entity {e.get('id')!r}: type mesh requires file.")
        if et == "sphere" and e.get("radius") is None:
            raise ValueError(f"entity {e.get('id')!r}: type sphere requires radius.")
        if et == "box" and not e.get("size"):
            raise ValueError(f"entity {e.get('id')!r}: type box requires size [x,y,z].")
        if et == "cylinder" and (
            e.get("radius") is None or e.get("height") is None
        ):
            raise ValueError(
                f"entity {e.get('id')!r}: type cylinder requires radius and height."
            )

    sensors = scene.get("sensors")
    if not isinstance(sensors, list) or not sensors:
        raise ValueError("scene.sensors must be a non-empty list.")
    for i, s in enumerate(sensors):
        if not isinstance(s, dict):
            raise ValueError(f"scene.sensors[{i}] must be a mapping.")
        if "entity_id" not in s:
            raise ValueError(f"scene.sensors[{i}] must have entity_id.")
        cfg = s.get("config")
        if not isinstance(cfg, dict):
            raise ValueError(
                f"scene.sensors[{i}] must have config: {{ type: tactile, link: ..., layout: ... }} — "
                "never put grid layout keys at the top level of the sensor entry."
            )
        if cfg.get("type") != "tactile":
            raise ValueError(f"scene.sensors[{i}].config.type must be tactile for this benchmark.")
        for req2 in ("link", "layout", "grid_lo", "grid_hi", "normal", "nx", "ny", "probe_radius"):
            if req2 not in cfg:
                raise ValueError(f"scene.sensors[{i}].config must include {req2!r}.")
