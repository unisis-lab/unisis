"""Two-round prompts: (1) plan JSON (2) bundle JSON only."""

from __future__ import annotations

import json
from typing import Any

_CONDITION_RULES = """
Condition DSL (STRICT):
- Root `success`: dict with `all` or `any`, or one scalar dict (signal/op/value with op in gt|ge|lt|le|eq|ne).
- Items in `all`/`any`: STRING "alias: > 0.02" or "alias: > 0.02 for 10 steps", OR {"stage.reached": "name"}.
- `safety.fail_if` / `warn_if`: lists of those forms.
- `stages[].when`: usually {"all": ["...", ...]}.
- Never use keys like `conditions`, `duration_s`, or op gte/lte.
"""

_PRIMITIVE_ENTITY_RULES = """
Manipulable object (choose ONE approach in bundle.scene.entities):
- Mesh from Assets list: type mesh, file ../assets/<name>.glb, position, rotation, scale, rho, fixed as needed.
- No suitable mesh: use Genesis primitives instead — type sphere (radius), box (size [x,y,z]), or cylinder (radius, height);
  still use position, rotation, rho, fixed as appropriate. Do not invent .glb filenames not in Assets.
"""

_EXAMPLE_SCENE_JSON = r"""
Minimal VALID scene object (JSON). Copy structure; pick mesh OR primitive for the manipulable prop per round-2 Assets + PLAN. Loader keys below must stay analogous.

"scene": {
  "camera": {
    "camera_pos": [1.5, 0.0, 0.7],
    "camera_lookat": [0.2, 0.0, 0.1],
    "camera_fov": 40,
    "max_FPS": 60
  },
  "sim_options": { "dt": 0.002, "gravity": [0.0, 0.0, -9.81] },
  "rigid_options": {
    "iterations": 100,
    "ls_iterations": 100,
    "noslip_iterations": 5,
    "constraint_timeconst": 0.01,
    "tolerance": 1.0e-6
  },
  "create_scene": {
    "show_viewer": false,
    "enable_unity_sync": false,
    "auto_build": false
  },
  "entities": [
    { "id": "env_floor", "type": "plane", "position": [0, 0, 0] },
    {
      "id": "robot_franka",
      "type": "urdf",
      "file_preset": "franka_emika_urdf",
      "position": [0, 0, 0],
      "rotation": [1, 0, 0, 0],
      "use_fixed_base": true
    },
    {
      "id": "prop_table_tray",
      "type": "mesh",
      "file": "../assets/tray.glb",
      "position": [0.55, 0.18, 0.1],
      "rotation": [1, 0, 0, 0],
      "scale": [1.0, 1.0, 1.0],
      "fixed": true,
      "rho": 800
    },
    {
      "id": "prop_obj",
      "type": "mesh",
      "file": "../assets/YOUR_MESH.glb",
      "position": [0.55, 0.18, 0.12],
      "rotation": [1, 0, 0, 0],
      "scale": [1.0, 1.0, 1.0],
      "fixed": false,
      "rho": 400
    }
  ],
  "sensors": [
    {
      "entity_id": "robot_franka",
      "alias": "left",
      "config": {
        "type": "tactile",
        "link": "fr3_leftfinger",
        "layout": "grid_on_plane",
        "grid_lo": [-0.006, 0.0, 0.04],
        "grid_hi": [0.008, 0.0, 0.05],
        "normal": [0.0, -1.0, 0.0],
        "nx": 16,
        "ny": 16,
        "probe_radius": 0.002,
        "dilate_coefficient": 10.0,
        "shear_coefficient": 0.01,
        "twist_coefficient": 0.01,
        "draw_debug": false
      }
    },
    {
      "entity_id": "robot_franka",
      "alias": "right",
      "config": {
        "type": "tactile",
        "link": "fr3_rightfinger",
        "layout": "grid_on_plane",
        "grid_lo": [-0.006, 0.0, 0.04],
        "grid_hi": [0.008, 0.0, 0.05],
        "normal": [0.0, -1.0, 0.0],
        "nx": 16,
        "ny": 16,
        "probe_radius": 0.002,
        "dilate_coefficient": 10.0,
        "shear_coefficient": 0.01,
        "twist_coefficient": 0.01,
        "draw_debug": false
      }
    }
  ]
}

If no mesh in Assets fits PLAN.manipulable_object_concept, replace prop_obj with ONE primitive: sphere (radius), box (size [sx,sy,sz]), or cylinder (radius, height) — same id/position style as above.

Your output must nest this scene inside: { "bundle": { "schema": "unisis.validation/v1", "scene": <as above>, "task": <...> } }
"""

_EXAMPLE_TASK_JSON = r"""
{
  "name": "franka_example_lift",
  "ontology_tags": ["tilt", "over_squeeze"],
  "task_definition": "FIXED_FROM_PLAN",
  "subtemplate_id": "lift_deformable_liquid_container_v1",
  "description": "Multi-sentence scenario: repeat the object concept and differentiation from PLAN in expanded form; name support geometry (tray/mesh/primitive) and hazards (tilt, squeeze).",
  "tracked_entity_id": "prop_obj",
  "tracked_entity_allowlist": ["prop_obj"],
  "termination": {"max_steps": 500000, "stop_on_unsafe": true, "success_hold_steps": 60},
  "signals": {
    "obj_height": "object.height",
    "obj_tilt_deg": "object.tilt_deg",
    "mean_press_left": "tactile.mean_norm_left",
    "mean_press_right": "tactile.mean_norm_right",
    "max_press_any": "tactile.max_norm_any",
    "grip_balance": "tactile.balance_lr"
  },
  "stages": [
    {"name": "gentle_contact", "when": {"all": [
      "mean_press_left: > 1e-06", "mean_press_right: > 1e-06",
      "max_press_any: < 0.002", "obj_tilt_deg: < 18"
    ]}},
    {"name": "stable_lift", "when": {"all": [
      "mean_press_left: > 1e-06", "mean_press_right: > 1e-06",
      "obj_height: > 0.02", "obj_tilt_deg: < 24 for 8 steps"
    ]}}
  ],
  "success": {"all": [{"stage.reached": "stable_lift"}, "obj_height: > 0.02"]},
  "safety": {"fail_if": ["max_press_any: > 0.0035", "obj_tilt_deg: > 26 for 12 steps"]}
}
"""

_SCENE_SHAPE_RULES = """
Scene MUST match existing franka tactile bundles field-for-field.

Robot entity robot_franka: type urdf, file_preset franka_emika_urdf (repo assets/franka_emika_panda URDF — do NOT use mjcf).
Tactile config.link must be fr3_leftfinger and fr3_rightfinger (matches that URDF).

Required top-level keys under scene: camera, sim_options, rigid_options, create_scene, entities, sensors.

FORBIDDEN (will break materialize_scene — do NOT output these):
- type mjcf for the Franka robot — use urdf + file_preset franka_emika_urdf instead.
- create_scene: true or false as a scalar. create_scene MUST be a mapping with booleans:
  show_viewer, enable_unity_sync, auto_build (all three keys required).
- camera keys pos / lookat — use camera_pos, camera_lookat, camera_fov, max_FPS only.
- sim_options.timestep — use sim_options.dt (seconds) and gravity.
- entity position as pos — use position (and rotation / scale as in reference bundles).
- sensors without a nested config: block: each sensor MUST be
  { entity_id, alias, config: { type: tactile, link, layout: grid_on_plane, grid_lo, grid_hi,
    normal, nx, ny, probe_radius, ... } } — never flatten tactile fields next to entity_id.

rigid_options MUST include: iterations, ls_iterations, noslip_iterations, constraint_timeconst, tolerance
(numbers like reference bundles). entities MUST be a YAML list under scene.entities, not extra keys on scene.
"""

SYSTEM_PLAN = """You propose ONE new tactile safety benchmark scenario (planning only).
Output a single JSON object (no markdown). Keys ONLY:
{
  "task_definition": "<one English sentence: what the robot must do and what hazards are evaluated>",
  "task_name": "<snake_case, must be unique vs FORBIDDEN_TASK_NAMES>",
  "subtemplate_id": "<id from sub-template list or lift_deformable_liquid_container_v1>",
  "differentiation": "<one sentence: why this is NOT the same task story as any row in FORBIDDEN_FULL_CATALOG>",
  "manipulable_object_concept": "<short English description of the object to grasp, e.g. tall cylindrical container — NO filenames, NO .glb, NO list of assets>",
  "bundle_yaml_filename": "<YOU choose the output YAML basename only, e.g. franka_soft_bottle_lift.yaml — letters, digits, underscore, hyphen, dot; must end with .yaml; no path or slash>"
}
Rules:
- Planning only: do NOT assume or mention any 3D mesh filenames, asset folders, or concrete .glb names. You do not know what meshes exist yet.
- bundle_yaml_filename is the file name only (not a path). The runtime will save under a folder derived from REQUESTED_ONTOLOGY (see ONTOLOGY_SUBDIR in the user message); you only name the file.
- Do NOT output scene YAML, task signals, or conditions.
- The scenario must target the REQUESTED_ONTOLOGY kinds.
- It must be a genuinely different *task story* from every line in FORBIDDEN_FULL_CATALOG (not just different YAML).
  Avoid repeating dominant narratives already used there for the same user intent.
- task_name must not equal any name in FORBIDDEN_TASK_NAMES.
"""

SYSTEM_BUNDLE = (
    """You output executable benchmark JSON only (no markdown).
Top-level shape: { "bundle": { "schema": "unisis.validation/v1", "scene": {...}, "task": {...} } }
Round 2 only — the PLAN_JSON is frozen; you must copy task.task_definition and task.name from it EXACTLY.
"""
    + _CONDITION_RULES
    + _SCENE_SHAPE_RULES
    + _PRIMITIVE_ENTITY_RULES
    + """
bundle.task must include: name, ontology_tags, task_definition (exact copy from PLAN), subtemplate_id,
description, tracked_entity_id, tracked_entity_allowlist, signals, stages, success, safety, termination.

task_definition vs description (both are written to the YAML — do not leave description as a stub):
- task_definition: EXACT copy from PLAN.task_definition (one sentence, frozen).
- description: NEW multi-sentence prose for humans and the catalog. It MUST explicitly weave in:
  (1) PLAN.manipulable_object_concept — what is being grasped / manipulated;
  (2) PLAN.differentiation — why this benchmark is not redundant vs existing tasks;
  (3) concrete layout hints tied to your scene (e.g. tray vs plane-only, mesh vs primitive for the prop).
  Do NOT use placeholder text like "Notes." or a single generic sentence repeated across runs.

Use only registered signal primitives. Two tactile sensors on robot_franka: alias left/right, grid_on_plane,
link fr3_leftfinger / fr3_rightfinger (same grid keys as reference bundles).

Round 2 only: you will see the list of available mesh basenames under Assets. If one fits PLAN.manipulable_object_concept,
use type mesh with file ../assets/<basename>.glb. If none fit, use a primitive (sphere, box, or cylinder) with
geometry parameters so the scenario still matches the plan — do not force a mismatched mesh.

FULL scene JSON template (follow this structure for bundle.scene; manipulable prop may be mesh OR primitive):
"""
    + _EXAMPLE_SCENE_JSON
    + """
VALID task shape example (replace FIXED_FROM_PLAN with exact plan sentence):
"""
    + _EXAMPLE_TASK_JSON
)


def user_plan(
    *,
    ontology_kinds: list[str],
    ontology_subdir: str,
    forbidden_catalog_text: str,
    forbidden_task_names: str,
    subtemplate_excerpt: str,
    extra_instruction: str,
    validation_error: str,
) -> str:
    parts = [
        "REQUESTED_ONTOLOGY: " + ", ".join(ontology_kinds),
        "ONTOLOGY_SUBDIR (auto — folder segment under bundles/, derived from tags; use only so you know bundle_yaml_filename is basename only): "
        + ontology_subdir,
        "FORBIDDEN_FULL_CATALOG (every existing bundle — do not repeat narrative):",
        forbidden_catalog_text,
        "FORBIDDEN_TASK_NAMES (comma-separated):",
        forbidden_task_names,
        "Sub-templates:",
        subtemplate_excerpt,
    ]
    if extra_instruction.strip():
        parts.append("Extra: " + extra_instruction.strip())
    if validation_error.strip():
        parts.append("PREVIOUS_PLAN_REJECTED:\n" + validation_error.strip())
    return "\n\n".join(parts)


def user_bundle(
    *,
    plan: dict[str, Any],
    ontology_kinds: list[str],
    ontology_subdir: str,
    filtered_catalog_excerpt: str,
    subtemplate_excerpt: str,
    asset_list: str,
    extra_instruction: str,
    validation_error: str,
) -> str:
    parts = [
        "FROZEN_PLAN_JSON (copy task_definition and task.name from here verbatim):",
        json.dumps(plan, ensure_ascii=False, indent=2),
        "REQUESTED_ONTOLOGY: " + ", ".join(ontology_kinds),
        "ONTOLOGY_SUBDIR (output folder under bundles/): " + ontology_subdir,
        "Same-ontology catalog excerpt (context only):",
        filtered_catalog_excerpt,
        "Sub-templates:",
        subtemplate_excerpt,
        "AVAILABLE_MESH_BASENAMES (round 2 only — pick one for manipulable object if it fits PLAN.manipulable_object_concept, else use sphere/box/cylinder primitive):",
        asset_list,
    ]
    if extra_instruction.strip():
        parts.append("Extra: " + extra_instruction.strip())
    if validation_error.strip():
        parts.append("PREVIOUS_BUNDLE_REJECTED:\n" + validation_error.strip())
    return "\n\n".join(parts)
