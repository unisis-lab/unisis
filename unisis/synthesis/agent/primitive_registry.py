"""Primitive metadata shared by prompts and execution guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PrimitiveParamSpec:
    name: str
    description: str
    required: bool = True
    scope: str = "direct"
    target_path: tuple[str, ...] = ()
    expose_to_llm: bool = True

    def prompt_token(self) -> str:
        suffix = "" if self.required else "?"
        return f"{self.name}{suffix}"

    def catalog_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "description": self.description,
            "required": self.required,
            "scope": self.scope,
            "expose_to_llm": self.expose_to_llm,
        }
        if self.target_path:
            entry["target_path"] = ".".join(self.target_path)
        return entry


@dataclass(frozen=True, slots=True)
class PrimitiveEngineSpec:
    name: str
    description: str
    init_params: tuple[PrimitiveParamSpec, ...] = ()
    context_params: tuple[PrimitiveParamSpec, ...] = ()

    def prompt_params(self) -> tuple[PrimitiveParamSpec, ...]:
        return tuple(
            param
            for param in (*self.init_params, *self.context_params)
            if param.expose_to_llm
        )

    def prompt_param_pairs(self) -> tuple[tuple[PrimitiveParamSpec, str], ...]:
        return tuple((param, self.name) for param in self.prompt_params())

    def catalog_entry(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "init_params": {
                param.name: param.catalog_entry() for param in self.init_params
            },
            "context_params": {
                param.name: param.catalog_entry() for param in self.context_params
            },
        }


@dataclass(frozen=True, slots=True)
class PrimitiveSpec:
    name: str
    description: str
    params: tuple[PrimitiveParamSpec, ...]
    engines: dict[str, PrimitiveEngineSpec] | None = None
    default_engine: str | None = None
    engine_notes: tuple[str, ...] = ()

    def prompt_params(self) -> tuple[PrimitiveParamSpec, ...]:
        params = [param for param, _ in self.prompt_param_pairs()]
        return tuple(params)

    def prompt_param_pairs(self) -> tuple[tuple[PrimitiveParamSpec, str | None], ...]:
        params: list[tuple[PrimitiveParamSpec, str | None]] = [
            (param, None) for param in self.params if param.expose_to_llm
        ]
        if self.engines:
            for engine in self.engines.values():
                params.extend(engine.prompt_param_pairs())
        scope_order = {
            "direct": 0,
            "grasp_context": 1,
            "engine_context": 2,
            "primitive_kwargs": 3,
            "post_action": 4,
        }
        return tuple(
            sorted(params, key=lambda pair: scope_order.get(pair[0].scope, 99))
        )

    def prompt_schema(self) -> str:
        params = ",".join(param.prompt_token() for param in self.prompt_params())
        return f"{self.name}{{{params}}}"

    def catalog_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "params": {param.name: param.catalog_entry() for param in self.params},
        }
        if self.default_engine:
            entry["default_engine"] = self.default_engine
        if self.engines:
            entry["engines"] = {
                name: engine.catalog_entry() for name, engine in self.engines.items()
            }
        if self.engine_notes:
            entry["engine_notes"] = list(self.engine_notes)
        return entry


PRIMITIVE_SPECS: tuple[PrimitiveSpec, ...] = (
    PrimitiveSpec(
        name="open_gripper",
        description="Open the gripper before a new grasp.",
        params=(
            PrimitiveParamSpec(
                "settle_steps",
                "int sim steps after opening, default 80",
                required=False,
            ),
        ),
    ),
    PrimitiveSpec(
        name="close_gripper",
        description="Close the gripper after grasp_object.",
        params=(
            PrimitiveParamSpec(
                "pre_force_steps",
                "int sim steps before force application, default 500",
                required=False,
            ),
            PrimitiveParamSpec(
                "post_force_steps",
                "int sim steps after force application, default 200",
                required=False,
            ),
            PrimitiveParamSpec(
                "sustain_closed_steps",
                "int sim steps to sustain close command, default 400",
                required=False,
            ),
            PrimitiveParamSpec(
                "grasp_force",
                "optional gripper force tuple/list passed to close_gripper",
                required=False,
            ),
        ),
    ),
    PrimitiveSpec(
        name="settle",
        description="Advance simulation steps to let physics settle.",
        params=(
            PrimitiveParamSpec(
                "steps",
                "int sim steps; code default is 0, planner should set an explicit value",
            ),
        ),
    ),
    PrimitiveSpec(
        name="grasp_object",
        description=(
            "Move the open gripper to a grasp pose for the target object; the "
            "gripper is not closed by this primitive. The primitive first moves "
            "to a pregrasp pose, then advances gradually to the final grasp pose. "
            "The grasp pose is computed by the selected grasp engine."
        ),
        params=(
            PrimitiveParamSpec(
                "object_name",
                "string scene entity id to grasp",
                scope="direct",
                target_path=("object_name",),
            ),
            PrimitiveParamSpec(
                "grasp_engine",
                (
                    "optional grasp engine selector; default world_center_up. "
                    "world_center_up: top-down grasp from object center/top "
                    "geometry, suitable for simple grasps. local_aabb: "
                    "sample grasps from local AABB faces, suitable when the "
                    "grasp pose needs further adjustment."
                ),
                required=False,
                scope="direct",
                target_path=("grasp_kwargs", "grasp_engine"),
            ),
            PrimitiveParamSpec(
                "pregrasp_offset",
                "float meters above grasp; larger values avoid pregrasp contact",
                scope="grasp_context",
                target_path=("grasp_kwargs", "grasp_context", "pregrasp_offset"),
            ),
            PrimitiveParamSpec(
                "width_clearance",
                "float meters added to estimated grasp width",
                required=False,
                scope="grasp_context",
                target_path=("grasp_kwargs", "grasp_context", "width_clearance"),
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "max_gripper_width",
                "float meters, upper bound for gripper opening",
                required=False,
                scope="grasp_context",
                target_path=("grasp_kwargs", "grasp_context", "max_gripper_width"),
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "num_waypoints",
                "optional int pregrasp path waypoints, default 100",
                required=False,
                scope="primitive_kwargs",
                target_path=("grasp_kwargs", "num_waypoints"),
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "approach_step_size",
                "optional float cartesian grasp approach step, default 0.002",
                required=False,
                scope="primitive_kwargs",
                target_path=("grasp_kwargs", "approach_step_size"),
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "final_hold_ms",
                "optional float final hold after joint paths; omitted uses env default",
                required=False,
                scope="primitive_kwargs",
                target_path=("grasp_kwargs", "final_hold_ms"),
                expose_to_llm=False,
            ),
        ),
        engines={
            "world_center_up": PrimitiveEngineSpec(
                name="world_center_up",
                description=("Top-down grasp pose from object center/top geometry."),
                context_params=(
                    PrimitiveParamSpec(
                        "closing_axis",
                        (
                            "closing axis selector: world_x, world_y, object_x, "
                            "object_y, object_short_axis, or object_long_axis; "
                            "current wrapper defaults to object_short_axis"
                        ),
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "world_center_up",
                            "context",
                            "closing_axis",
                        ),
                        expose_to_llm=False,
                    ),
                    PrimitiveParamSpec(
                        "world_top_inset",
                        "float meters below object top for the grasp point",
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "world_center_up",
                            "context",
                            "world_top_inset",
                        ),
                    ),
                ),
            ),
            "local_aabb": PrimitiveEngineSpec(
                name="local_aabb",
                description=(
                    "Generate grasp candidates from the object's local axis-aligned "
                    "bounding box."
                ),
                context_params=(
                    PrimitiveParamSpec(
                        "approach_axis",
                        "optional approach axis override as '+x', '-x', '+y', '-y', '+z', '-z', or a 3-vector",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "local_aabb",
                            "context",
                            "approach_axis",
                        ),
                    ),
                    PrimitiveParamSpec(
                        "approach_axis_frame",
                        "frame for approach_axis, either 'object' or 'world'; default object",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "local_aabb",
                            "context",
                            "approach_axis_frame",
                        ),
                    ),
                    PrimitiveParamSpec(
                        "local_aabb_approach_rotation_deg",
                        "degrees to rotate the local closing axis about the approach axis; default 0",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "local_aabb",
                            "context",
                            "local_aabb_approach_rotation_deg",
                        ),
                    ),
                    PrimitiveParamSpec(
                        "local_aabb_center_offset",
                        "optional local xyz offset applied to the AABB center before candidate generation",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "local_aabb",
                            "context",
                            "local_aabb_center_offset",
                        ),
                    ),
                    PrimitiveParamSpec(
                        "local_aabb_direction",
                        "optional face selector: '+x', '-x', '+y', '-y', '+z', or '-z'",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "local_aabb",
                            "context",
                            "local_aabb_direction",
                        ),
                    ),
                    PrimitiveParamSpec(
                        "local_aabb_surface_offset",
                        "meters outside the selected AABB face for the grasp center; default 0.012",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "local_aabb",
                            "context",
                            "local_aabb_surface_offset",
                        ),
                    ),
                ),
            ),
        },
        default_engine="world_center_up",
        engine_notes=(
            "Default grasp engine is world_center_up.",
            "world_center_up closing_axis defaults to object_short_axis in execute_primitive.",
            "local_aabb can be selected with params.grasp_engine='local_aabb'.",
        ),
    ),
    PrimitiveSpec(
        name="move_relative_pose",
        description="Move the end-effector by a world-frame relative pose delta.",
        params=(
            PrimitiveParamSpec("dx", "float meters along world x"),
            PrimitiveParamSpec("dy", "float meters along world y"),
            PrimitiveParamSpec("dz", "float meters along world z"),
            PrimitiveParamSpec(
                "grasped_object_name",
                "optional string for collision-aware motion while carrying an object",
                required=False,
            ),
            PrimitiveParamSpec(
                "orientation_deg",
                "optional [roll, pitch, yaw] Euler degrees in world frame",
                required=False,
            ),
            PrimitiveParamSpec(
                "cartesian_step_size",
                "optional float cartesian step for cartesian_push, default 0.002",
                required=False,
            ),
            PrimitiveParamSpec(
                "num_waypoints",
                "optional int waypoints for planner='plan', default 100",
                required=False,
            ),
            PrimitiveParamSpec(
                "final_hold_ms",
                "optional float final hold after path; omitted uses env default",
                required=False,
            ),
        ),
    ),
    PrimitiveSpec(
        name="put_into_region",
        description=(
            "Move the grasped object into a target container region and release it."
        ),
        params=(
            PrimitiveParamSpec(
                "grasped_object_name", "string scene entity id being held"
            ),
            PrimitiveParamSpec(
                "target_object_name",
                "string target container entity id, e.g. basket_1",
            ),
            PrimitiveParamSpec(
                "region",
                "MJCF site name on target, e.g. contain_region (not wooden_tray_1_contain_region); default contain_region",
            ),
            PrimitiveParamSpec(
                "bottom_clearance",
                "float meters above target region bottom for placement",
            ),
            PrimitiveParamSpec(
                "preplace_offset",
                "float meters above placement point before descent",
            ),
            PrimitiveParamSpec(
                "approach_step_size",
                "optional float cartesian placement approach step, default 0.002",
                required=False,
            ),
            PrimitiveParamSpec(
                "num_waypoints",
                "optional int preplace path waypoints, default 100",
                required=False,
            ),
            PrimitiveParamSpec(
                "final_hold_ms",
                "optional float final hold after joint paths; omitted uses env default",
                required=False,
            ),
            PrimitiveParamSpec(
                "open_settle_steps",
                "optional int sim steps after auto-release, default 80",
                required=False,
            ),
        ),
        engines={
            "site": PrimitiveEngineSpec(
                name="site",
                description=(
                    "Use explicit MJCF sites such as contain_region or cook_region."
                ),
            ),
            "container_volume": PrimitiveEngineSpec(
                name="container_volume",
                description=(
                    "Approximate an accessible inner placement volume from target geometry."
                ),
            ),
        },
        engine_notes=(
            "Uses placement engine selected by relation='in' and region name.",
            "Approach axis is fixed to -z by execute_primitive.",
        ),
    ),
)

PRIMITIVE_SPECS_BY_NAME = {spec.name: spec for spec in PRIMITIVE_SPECS}
UNKNOWN_PRIMITIVE_SCHEMA = "unknown{params}"


def primitive_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in PRIMITIVE_SPECS)


def primitive_catalog() -> list[dict[str, Any]]:
    return [spec.catalog_entry() for spec in PRIMITIVE_SPECS]


def primitive_schema(tool: str) -> str:
    spec = PRIMITIVE_SPECS_BY_NAME.get(str(tool or ""))
    if spec is None:
        return UNKNOWN_PRIMITIVE_SCHEMA
    return spec.prompt_schema()


def primitive_param_details(tool: str) -> str:
    spec = PRIMITIVE_SPECS_BY_NAME.get(str(tool or ""))
    if spec is None:
        return UNKNOWN_PRIMITIVE_SCHEMA
    lines: list[str] = []
    for param, engine_name in spec.prompt_param_pairs():
        required = "required" if param.required else "optional"
        scope = param.scope
        if engine_name is not None:
            scope = f"{scope}, engine={engine_name}"
        lines.append(f"- {param.name} ({required}, {scope}): {param.description}")
    if not lines:
        return "(no exposed params)"
    return "\n".join(lines)


def primitive_description(tool: str) -> str:
    spec = PRIMITIVE_SPECS_BY_NAME.get(str(tool or ""))
    if spec is None:
        return "Unknown primitive."
    return spec.description


def compact_tool_schema() -> str:
    return "|".join(spec.prompt_schema() for spec in PRIMITIVE_SPECS)


def primitive_revision_prompt(tool: str) -> str:
    tool = str(tool or "")
    return (
        f"Current primitive: {tool} - {primitive_description(tool)}\n"
        f"Allowed params:\n{primitive_param_details(tool)}"
    )
