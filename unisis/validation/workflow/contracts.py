"""Pydantic schemas, prompts, and anti-bypass invariants for scene workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import yaml
from pydantic import BaseModel, Field, model_validator

from unisis.validation.scene_check_static import resolve_scene_asset_file
from unisis.validation.scene_contract_general import is_robot_like_entity

WORKFLOW_SCHEMA = "unisis.scene_workflow/v1"
REQUEST_SCHEMA = "unisis.scene_request/v1"

RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["request_id"],
    "properties": {
        "request_id": {"type": "string"},
        "scene": {"type": "object"},
        "scene_yaml": {"type": "string"},
        "rationale": {"type": "string"},
        "addressed_errors": {"type": "array", "items": {"type": "string"}},
    },
}

SYSTEM_PROMPT_GENERATE = """You are generating an Unisis scene YAML configuration.
Rules:
1. Return a single JSON object matching the response schema, containing `request_id` and `scene` (a mapping with `entities`, optional `sensors`, `sim_options`, `rigid_options`, `camera`, `create_scene`).
2. Entity coordinates MUST use `position: [x, y, z]`, `rotation: [w, x, y, z]` (normalized WXYZ) or `euler: [rx, ry, rz]`, `scale`. Never use `entity.pos` or `camera.pos` or `sim_options.timestep`.
3. Include a ground `plane` entity (`type: plane`, `fixed: true`, `position: [0, 0, 0]`) or fixed supporting surface unless the task specifies otherwise.
4. For world-space inspection cameras, use `sensors:` entries with `scope: scene`, `alias`, and `config: {type: camera, pos, lookat, up, res, fov, output: [rgb]}`.
5. Use only assets/presets from the provided catalog excerpt or procedural primitives (`plane`, `box`, `sphere`, `cylinder`, `capsule`)."""

SYSTEM_PROMPT_REPAIR = """You are repairing an Unisis scene YAML configuration that failed static or physics simulation verification.
Strict invariants (MUST NOT VIOLATE):
1. Return a single JSON object matching the response schema with the exact `request_id` from the request.
2. NEVER delete required entities listed in the task input.
3. NEVER fix physics instability by changing dynamic (`fixed: false`) entities to `fixed: true`, adding `gravity_compensation`, setting `robot: true` or `type: plane`, disabling collisions (`collision: false` or `rigid_options.enable_collision: false`), zeroing/weakening gravity, or shrinking `sim_options.dt`.
4. Fix stability physically by adjusting resting `position` heights/coordinates to eliminate air gaps or interpenetrations, adjusting orientation, or selecting proper support geometry.
5. Inspect the failed `scene_errors`, `entities` displacement/rotation evidence, and captured view image paths carefully."""


class SceneWorkflowError(ValueError):
    """Structured domain error for Unisis staged scene construction workflows."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        stage: str,
        details: dict[str, Any] | None = None,
        suggested_action: str | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.stage = stage
        self.details = details or {}
        self.suggested_action = suggested_action
        super().__init__(message)


class TaskInputSpec(BaseModel):
    """Immutable task specification frozen into `<output>/input/task.json`."""

    prompt: str = Field(min_length=1)
    required_entities: list[str] = Field(default_factory=list)
    robot: str | None = None
    sim_backend: Literal["genesis", "mujoco", "newton"] = "genesis"
    steps: int = Field(default=200, ge=1, le=50_000)
    tolerance_m: float = Field(default=0.05, gt=0.0, le=5.0)
    angle_tolerance_deg: float = Field(default=15.0, gt=0.0, le=180.0)
    require_cameras: bool = False
    extra_assets_dir: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResponsePayload(BaseModel):
    """Validated JSON response returned by either `api` or `agent` backend."""

    request_id: str = Field(min_length=1)
    scene: dict[str, Any] | None = None
    scene_yaml: str | None = None
    rationale: str = ""
    addressed_errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_scene_content(self) -> AgentResponsePayload:
        if self.scene is None and (self.scene_yaml is None or not self.scene_yaml.strip()):
            raise ValueError("Response must provide either 'scene' mapping or 'scene_yaml' text")
        return self

    def extract_scene_doc(self) -> tuple[dict[str, Any], dict[str, Any], str]:
        """Parse and return ``(full_doc, scene_raw, canonical_yaml_text)``."""
        if self.scene is not None:
            doc = dict(self.scene)
        else:
            assert self.scene_yaml is not None
            parsed = yaml.safe_load(self.scene_yaml)
            if not isinstance(parsed, dict):
                raise ValueError("scene_yaml must deserialize to a YAML mapping")
            doc = dict(parsed)

        if "scene" in doc and isinstance(doc["scene"], dict):
            scene_raw = dict(doc["scene"])
            full_doc = doc
        else:
            scene_raw = dict(doc)
            full_doc = doc
        yaml_text = yaml.safe_dump(full_doc, sort_keys=False, allow_unicode=True)
        return full_doc, scene_raw, yaml_text


def validate_required_entities(
    scene_raw: Mapping[str, Any], required_entities: Sequence[str]
) -> list[str]:
    """Ensure every required entity ID is declared in `scene.entities`."""
    if not required_entities:
        return []
    present = {
        str(ent.get("id") or ent.get("name") or "").strip()
        for ent in (scene_raw.get("entities") or [])
        if isinstance(ent, Mapping)
    }
    missing = [req for req in required_entities if req not in present]
    if missing:
        return [f"Missing required entity IDs: {', '.join(missing)}"]
    return []


def validate_scene_paths_safe(
    scene_raw: Mapping[str, Any],
    *,
    scene_dir: Path,
    allowed_roots: Sequence[Path],
) -> list[str]:
    """Reject path traversal (`..` escaping allowed roots) or arbitrary external paths."""
    resolved_roots = [Path(r).expanduser().resolve() for r in allowed_roots]
    violations: list[str] = []

    def _check_ref(eid: str, field: str, raw_ref: str) -> None:
        raw_path = Path(raw_ref).expanduser()
        if raw_path.is_absolute():
            candidate = raw_path.resolve()
        else:
            resolved = resolve_scene_asset_file(raw_ref, scene_dir=scene_dir)
            candidate = resolved.resolve() if resolved is not None else (scene_dir / raw_path).resolve()
        if not any(candidate.is_relative_to(root) for root in resolved_roots):
            violations.append(
                f"Entity {eid!r} {field}={raw_ref!r} resolves outside allowed roots ({candidate})."
            )

    for ent in scene_raw.get("entities") or []:
        if not isinstance(ent, Mapping):
            continue
        eid = str(ent.get("id") or ent.get("name") or "")
        for field in (
            "file",
            "surface_texture",
            "surface_normal_texture",
            "surface_roughness_texture",
            "surface_specular_texture",
        ):
            val = ent.get(field)
            if isinstance(val, str) and val.strip():
                _check_ref(eid, field, val.strip())
        flex = ent.get("flex")
        if isinstance(flex, Mapping) and isinstance(flex.get("file"), str) and flex["file"].strip():
            _check_ref(eid, "flex.file", flex["file"].strip())
    return violations


def validate_repair_invariants(
    prev_scene_raw: Mapping[str, Any],
    next_scene_raw: Mapping[str, Any],
    *,
    required_entities: Sequence[str] = (),
) -> list[str]:
    """Prevent repair rounds from cheating physics checks (fixing objects, disabling collisions)."""
    violations = validate_required_entities(next_scene_raw, required_entities)

    prev_entities: dict[str, Mapping[str, Any]] = {}
    for ent in prev_scene_raw.get("entities") or []:
        if isinstance(ent, Mapping):
            eid = str(ent.get("id") or ent.get("name") or "").strip()
            if eid:
                prev_entities[eid] = ent

    next_entities: dict[str, Mapping[str, Any]] = {}
    for ent in next_scene_raw.get("entities") or []:
        if isinstance(ent, Mapping):
            eid = str(ent.get("id") or ent.get("name") or "").strip()
            if eid:
                next_entities[eid] = ent

    for eid, prev_ent in prev_entities.items():
        next_ent = next_entities.get(eid)
        if next_ent is None:
            continue
        etype = str(prev_ent.get("type", "")).strip().lower()
        was_fixed = bool(prev_ent.get("fixed", False)) or etype == "plane"
        if not was_fixed and not is_robot_like_entity(prev_ent):
            if bool(next_ent.get("fixed", False)):
                violations.append(
                    f"Repair invariant violated: dynamic entity {eid!r} must not be changed to fixed=true."
                )
            next_type = str(next_ent.get("type", "")).strip().lower()
            if next_type == "plane":
                violations.append(
                    f"Repair invariant violated: dynamic entity {eid!r} must not change type to 'plane'."
                )
            if bool(next_ent.get("robot", False)) or next_ent.get("robot_adapter") is not None:
                violations.append(
                    f"Repair invariant violated: dynamic entity {eid!r} must not set robot=true or robot_adapter."
                )
            prev_gc = float(prev_ent.get("gravity_compensation") or 0.0)
            next_gc_raw = next_ent.get("gravity_compensation")
            if next_gc_raw is not None:
                try:
                    next_gc = float(next_gc_raw)
                except (TypeError, ValueError):
                    next_gc = 0.0
                if next_gc > prev_gc + 1e-9:
                    violations.append(
                        f"Repair invariant violated: dynamic entity {eid!r} must not add/increase gravity_compensation."
                    )
        prev_collision = prev_ent.get("collision", True)
        if prev_collision is not False and next_ent.get("collision") is False:
            violations.append(
                f"Repair invariant violated: entity {eid!r} must not disable collision=false."
            )

    prev_rigid = prev_scene_raw.get("rigid_options") or {}
    next_rigid = next_scene_raw.get("rigid_options") or {}
    if isinstance(prev_rigid, Mapping) and isinstance(next_rigid, Mapping):
        if prev_rigid.get("enable_collision", True) is not False and next_rigid.get("enable_collision") is False:
            violations.append(
                "Repair invariant violated: rigid_options.enable_collision must not be disabled."
            )
        if not bool(prev_rigid.get("disable_constraint", False)) and bool(next_rigid.get("disable_constraint", False)):
            violations.append(
                "Repair invariant violated: rigid_options.disable_constraint must not be enabled."
            )

    prev_sim = prev_scene_raw.get("sim_options") or {}
    next_sim = next_scene_raw.get("sim_options") or {}
    if isinstance(next_sim, Mapping):
        if "dt" in next_sim and next_sim["dt"] is not None:
            try:
                next_dt = float(next_sim["dt"])
            except (TypeError, ValueError):
                next_dt = None
            if next_dt is not None:
                try:
                    prev_dt_raw = prev_sim.get("dt", 0.002) if isinstance(prev_sim, Mapping) else 0.002
                    prev_dt = float(prev_dt_raw) if prev_dt_raw is not None else 0.002
                except (TypeError, ValueError):
                    prev_dt = 0.002
                min_allowed_dt = max(1e-4, 0.5 * prev_dt) if prev_dt > 0.0 else 1e-4
                if next_dt < min_allowed_dt:
                    violations.append(
                        f"Repair invariant violated: sim_options.dt ({next_dt:g}) cannot be shrunk below {min_allowed_dt:g}."
                    )
        if "gravity" in next_sim and next_sim["gravity"] is not None:
            grav = next_sim["gravity"]
            if isinstance(grav, (list, tuple)) and len(grav) == 3:
                try:
                    norm_g = sum(float(x) * float(x) for x in grav) ** 0.5
                    prev_grav = (
                        prev_sim.get("gravity", (0.0, 0.0, -9.81))
                        if isinstance(prev_sim, Mapping)
                        else (0.0, 0.0, -9.81)
                    )
                    prev_norm = (
                        sum(float(x) * float(x) for x in prev_grav) ** 0.5
                        if isinstance(prev_grav, (list, tuple)) and len(prev_grav) == 3
                        else 9.81
                    )
                except (TypeError, ValueError):
                    norm_g = None
                    prev_norm = 9.81
                if norm_g is not None and prev_norm > 0.1:
                    if norm_g < 0.5 * prev_norm:
                        violations.append(
                            f"Repair invariant violated: sim_options.gravity magnitude ({norm_g:.4f}) cannot be weakened below 50% of previous ({prev_norm:.4f})."
                        )
                    elif (
                        isinstance(prev_grav, (list, tuple))
                        and len(prev_grav) == 3
                        and float(prev_grav[2]) < -0.1
                        and float(grav[2]) > 0.0
                    ):
                        violations.append(
                            "Repair invariant violated: sim_options.gravity Z component must not invert upward."
                        )

    return violations
