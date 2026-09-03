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
    revision_examples: tuple[str, ...] = ()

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


_PUT_INTO_REGION_REVISION_EXAMPLES = (
    (
        "Lower preplace_offset when preflight reports PREPLACE_POSE_UNREACHABLE:\n"
        '{"grasped_object_name":"alphabet_soup_1","target_object_name":"basket_1",'
        '"bottom_clearance":0.12,"preplace_offset":0.08}'
    ),
    (
        "Raise preplace_offset when descent collides with the container rim:\n"
        '{"grasped_object_name":"black_bowl_1","target_object_name":"wooden_cabinet_1",'
        '"region":"example_region","bottom_clearance":0.01,"preplace_offset":0.15}'
    ),
    (
        "When failure reason is XY_OFFSET, nudge placement in the target region "
        "horizontal plane with xy_offset [dx, dy]. Use when the default center is "
        "too far to reach (shift toward the robot) or a small region must fit "
        "multiple objects (shift to a free corner/slot):\n"
        '{"grasped_object_name":"tomato_sauce_1","target_object_name":"basket_1",'
        '"bottom_clearance":0.12,"preplace_offset":0.1,"xy_offset":[-0.03,0.02]}'
    ),
)


_PUT_ON_REGION_REVISION_EXAMPLES = (
    (
        "Place at an explicit world goal point on a support surface. Copy goal_point "
        "verbatim from resolved_hint; omit region:\n"
        '{"grasped_object_name":"remote_control","target_object_name":"coffee_table",'
        '"bottom_clearance":0.004,"preplace_offset":0.12,'
        '"placement_engine":{"point_goal":{"init":{"snap_goal_to_mesh":true},'
        '"context":{"goal_point":[-0.06,0.08,0.5413]}}}}'
    ),
    (
        "Place a bowl on a plate using the inferred support surface. Omit region "
        "when the plate has no MJCF site:\n"
        '{"grasped_object_name":"black_bowl_1","target_object_name":"plate_1",'
        '"bottom_clearance":0.01,"preplace_offset":0.1}'
    ),
    (
        "Place a moka pot on a stove cook region:\n"
        '{"grasped_object_name":"moka_pot_1","target_object_name":"flat_stove_1",'
        '"region":"cook_region","bottom_clearance":0.01,"preplace_offset":0.1}'
    ),
    (
        "Raise preplace_offset when the arm collides during descent onto a tall "
        "support surface:\n"
        '{"grasped_object_name":"wine_bottle_1","target_object_name":"wooden_cabinet_1",'
        '"bottom_clearance":0.01,"preplace_offset":0.15}'
    ),
    (
        "When failure reason is XY_OFFSET, nudge placement in the target region "
        "horizontal plane with xy_offset [dx, dy]. Use when the default center is "
        "too far to reach (shift toward the robot) or a small support area must "
        "fit multiple objects (shift to a free spot on the plate/tray):\n"
        '{"grasped_object_name":"black_bowl_1","target_object_name":"plate_1",'
        '"bottom_clearance":0.01,"preplace_offset":0.1,"xy_offset":[0.04,-0.02]}'
    ),
)


_PLACEMENT_EXTENDED_PARAMS: tuple[PrimitiveParamSpec, ...] = (
    PrimitiveParamSpec(
        "xy_offset",
        (
            "optional [dx, dy] meters in the target region horizontal plane; "
            "default [0, 0]. Nudge when XY_OFFSET: shift toward the robot if the "
            "default center is too far to reach, or shift to a free corner when a "
            "small region must fit multiple objects."
        ),
        required=False,
    ),
    PrimitiveParamSpec(
        "approach_axis",
        "optional placement approach axis such as -z; execute default is -z when omitted",
        required=False,
        expose_to_llm=False,
    ),
    PrimitiveParamSpec(
        "object_anchor",
        "optional object anchor on mesh, e.g. bottom_center; default bottom_center",
        required=False,
        expose_to_llm=False,
    ),
    PrimitiveParamSpec(
        "object_orientation",
        "optional orientation mapping for the placed object; usually omitted",
        required=False,
        expose_to_llm=False,
    ),
)


_GRASP_OBJECT_REVISION_EXAMPLES = (
    (
        "Simple top-down grasp for cans/boxes with easy top access. Use "
        "world_center_up when the object can be grasped from above and only "
        "needs a small downward top inset:\n"
        '{"object_name":"alphabet_soup_1","grasp_engine":"world_center_up",'
        '"pregrasp_offset":0.15,"world_top_inset":0.03}'
    ),
    # (
    #     "Side grasp for tall or rack-inserted objects. Use local_aabb with a "
    #     "side face when top-down grasping is unstable or would block later "
    #     "placement:\n"
    #     '{"object_name":"wine_bottle_1","grasp_engine":"local_aabb",'
    #     '"pregrasp_offset":0.08,"local_aabb_direction":"-y",'
    #     '"local_aabb_surface_offset":-0.04,'
    #     '"local_aabb_approach_rotation_deg":0.0}'
    # ),
    # (
    #     "Top local-AABB grasp with lateral offset for bowls, mugs, or objects "
    #     "where the geometric center is not the best grasp point. Offset the "
    #     "local AABB center toward the usable rim/body region:\n"
    #     '{"object_name":"black_bowl_1","grasp_engine":"local_aabb",'
    #     '"pregrasp_offset":0.08,"local_aabb_direction":"+z",'
    #     '"local_aabb_surface_offset":-0.006,'
    #     '"local_aabb_center_offset":[-0.05,0.0,0.0],'
    #     '"local_aabb_approach_rotation_deg":90.0}'
    # ),
    # (
    #     "Top local-AABB grasp with an offset and an angled object-frame "
    #     "approach, useful for moka pots or handled objects where straight "
    #     "vertical approach collides or misses the body:\n"
    #     '{"object_name":"moka_pot_1","grasp_engine":"local_aabb",'
    #     '"pregrasp_offset":0.08,"local_aabb_direction":"+z",'
    #     '"local_aabb_surface_offset":-0.035,'
    #     '"local_aabb_center_offset":[0.0,0.048,0.0],'
    #     '"approach_axis":[0.0,-1.0,-3.5],'
    #     '"approach_axis_frame":"object"}'
    # ),
)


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
    # PrimitiveSpec(
    #     name="settle",
    #     description="Advance simulation steps to let physics settle.",
    #     params=(
    #         PrimitiveParamSpec(
    #             "steps",
    #             "int sim steps; code default is 0, planner should set an explicit value",
    #         ),
    #     ),
    # ),
    PrimitiveSpec(
        name="grasp_object",
        description=(
            "# Purpose\n"
            "The purpose of `grasp_object` is to move the `robot arm` to a position "
            "suitable for grasping the target object. It handles `pre-grasp pose "
            "planning` and `approach motion`: first moving the `end effector` to a "
            "`pre-grasp pose` outside the object, then advancing along the `grasp "
            "direction` to the `final grasp pose`. It does not close the `gripper` "
            "itself; it only moves the arm to a position where `close_gripper` "
            "can be executed. The next primitive will directly call "
            "`close_gripper`.\n"
            "# Execution Process\n"
            "During execution, `grasp_object` first computes a `grasp pose` and "
            "the corresponding `pre-grasp pose` based on the target object. It "
            "then executes stage 1: the first path, moving from the `current pose` "
            "to the `pre-grasp pose`. After reaching the `pre-grasp pose`, it "
            "executes stage 2: a short `Cartesian approach`, moving from the "
            "`pre-grasp pose` to the `final grasp pose` along the `grasp "
            "direction`. After execution, the robot arm stops at the `grasp pose`, "
            "while the `gripper remains open` and waits for the subsequent "
            "`close_gripper` action to complete the actual grasp.\n"
            "# Notes\n"
            "The motion is split into `two stages` to separate `moving near the "
            "target` from `precisely approaching the object` and to `avoid "
            "end-effector link collisions`. Stage 1 moves from the current pose "
            "to the `pregrasp pose` outside the object, completing `long-range "
            "movement` and `end-effector alignment`. Stage 2 then advances in "
            "`small steps` along the grasp direction to the `final grasp pose`, "
            "reducing `lateral offset`, `sudden orientation changes`, and "
            "`unintended end-effector link collisions`. The primitive evaluator "
            "treats `GRASP_CONTACT` as the robot end-effector link touching the "
            "target object before `close_gripper`, not fingertip contact."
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
                    "optional grasp engine selector; default world_center_up. \n"
                    "grasp_engine analyzes the geometry of the target object and computes the grasp point and "
                    "gripper pose based on the engine parameters you provide. "
                    "Choose the appropriate engine according to the needs of the specific task. \n"
                    "world_center_up: top-down grasp from object center/top "
                    "geometry, suitable for simple grasps. \n rim: detect the "
                    "open rim of cup/bowl-like meshes and generate candidates "
                    "that pinch or approach the edge."
                ),
                required=False,
                scope="direct",
                target_path=("grasp_kwargs", "grasp_engine"),
            ),
            PrimitiveParamSpec(
                "pregrasp_offset",
                "float meters above grasp;\nControls the distance between the pre-grasp pose and the final grasp pose: "
                "the primitive first computes the final grasp point, then moves outward by pregrasp_offset to avoid the"
                " robot arm colliding with the target object during the first motion stage.",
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
                description=(
                    "World-frame top-down grasp from mesh geometry. Build a world AABB "
                    "from the object mesh, then cast a vertical ray along -Z through "
                    "the AABB horizontal center (starting 0.1 m above the AABB top). "
                    "Use the highest mesh hit as the contact point; if the ray misses, "
                    "use the nearest mesh-surface point to the AABB top-center. "
                    "Approach is fixed to world -Z; closing axis comes from closing_axis. "
                    "Gripper width uses the smaller horizontal AABB extent. For hollow "
                    "objects (e.g. cups), the center ray may pass through the opening "
                    "and contact an inner bottom surface instead of the rim."
                ),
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
                        "float meters. Downward offset applied after the mesh contact "
                        "point is found (vertical ray hit or nearest-surface fallback). "
                        "grasp_center_z = top_contact_z - world_top_inset along world -Z. "
                        "Larger values move the grasp target lower (deeper into the object); "
                        "smaller or negative values move it higher. If the ray contacts "
                        "an inner surface on a hollow object, reducing inset only nudges "
                        "the target along that inner surface and may not reach the rim. "
                        "If omitted, defaults to clamp(height * 0.1, 0.005, 0.02).",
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
            # "local_aabb": PrimitiveEngineSpec(
            #     name="local_aabb",
            #     description=(
            #         "Generate grasp candidates from the object's local axis-aligned "
            #         "bounding box."
            #     ),
            #     context_params=(
            #         PrimitiveParamSpec(
            #             "approach_axis",
            #             "optional approach axis override as '+x', '-x', '+y', '-y', '+z', '-z', or a 3-vector",
            #             required=False,
            #             scope="engine_context",
            #             target_path=(
            #                 "grasp_kwargs",
            #                 "grasp_engine",
            #                 "local_aabb",
            #                 "context",
            #                 "approach_axis",
            #             ),
            #         ),
            #         PrimitiveParamSpec(
            #             "approach_axis_frame",
            #             "frame for approach_axis, either 'object' or 'world'; default object",
            #             required=False,
            #             scope="engine_context",
            #             target_path=(
            #                 "grasp_kwargs",
            #                 "grasp_engine",
            #                 "local_aabb",
            #                 "context",
            #                 "approach_axis_frame",
            #             ),
            #         ),
            #         PrimitiveParamSpec(
            #             "local_aabb_approach_rotation_deg",
            #             "degrees to rotate the local closing axis about the approach axis; default 0",
            #             required=False,
            #             scope="engine_context",
            #             target_path=(
            #                 "grasp_kwargs",
            #                 "grasp_engine",
            #                 "local_aabb",
            #                 "context",
            #                 "local_aabb_approach_rotation_deg",
            #             ),
            #         ),
            #         PrimitiveParamSpec(
            #             "local_aabb_center_offset",
            #             "optional local xyz offset applied to the AABB center before candidate generation",
            #             required=False,
            #             scope="engine_context",
            #             target_path=(
            #                 "grasp_kwargs",
            #                 "grasp_engine",
            #                 "local_aabb",
            #                 "context",
            #                 "local_aabb_center_offset",
            #             ),
            #         ),
            #         PrimitiveParamSpec(
            #             "local_aabb_direction",
            #             "optional face selector: '+x', '-x', '+y', '-y', '+z', or '-z'",
            #             required=False,
            #             scope="engine_context",
            #             target_path=(
            #                 "grasp_kwargs",
            #                 "grasp_engine",
            #                 "local_aabb",
            #                 "context",
            #                 "local_aabb_direction",
            #             ),
            #         ),
            #         PrimitiveParamSpec(
            #             "local_aabb_surface_offset",
            #             "meters outside the selected AABB face for the grasp center; default 0.012",
            #             required=False,
            #             scope="engine_context",
            #             target_path=(
            #                 "grasp_kwargs",
            #                 "grasp_engine",
            #                 "local_aabb",
            #                 "context",
            #                 "local_aabb_surface_offset",
            #             ),
            #         ),
            #     ),
            # ),
            "rim": PrimitiveEngineSpec(
                name="rim",
                description=(
                    "Detect the open rim of a cup, bowl, or similar container by "
                    "estimating the container axis, slicing the mesh near the top, "
                    "selecting the highest large-radius outer contour, fitting a rim "
                    "circle, and generating edge grasp candidates around that ring."
                ),
                context_params=(
                    PrimitiveParamSpec(
                        "rim_approach_mode",
                        "rim grasp approach mode: top_down, side, or angled; default top_down",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "rim",
                            "context",
                            "rim_approach_mode",
                        ),
                        expose_to_llm=False,
                    ),
                    PrimitiveParamSpec(
                        "rim_axis",
                        "container main axis: auto, '+x', '-x', '+y', '-y', '+z', '-z', or a 3-vector; default auto",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "rim",
                            "context",
                            "rim_axis",
                        ),
                        expose_to_llm=False,
                    ),
                    PrimitiveParamSpec(
                        "rim_candidate_count",
                        "number of grasp candidates sampled around the detected rim; default 16",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "rim",
                            "context",
                            "rim_candidate_count",
                        ),
                        expose_to_llm=False,
                    ),
                    PrimitiveParamSpec(
                        "rim_depth",
                        "meters to move the final grasp point below the rim plane along the container axis; default 0.01",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "rim",
                            "context",
                            "rim_depth",
                        ),
                    ),
                    PrimitiveParamSpec(
                        "rim_outset",
                        "meters to move the final grasp point outward from the fitted rim radius; default 0.006",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "rim",
                            "context",
                            "rim_outset",
                        ),
                        expose_to_llm=False,
                    ),
                    PrimitiveParamSpec(
                        "rim_top_fraction",
                        "top fraction of the object searched for the rim; default 0.45",
                        required=False,
                        scope="engine_context",
                        target_path=(
                            "grasp_kwargs",
                            "grasp_engine",
                            "rim",
                            "context",
                            "rim_top_fraction",
                        ),
                        expose_to_llm=False,
                    ),
                ),
            ),
        },
        default_engine="world_center_up",
        engine_notes=(
            "Default grasp engine is world_center_up.",
            "world_center_up uses a vertical mesh ray through the AABB center, not the AABB top plane.",
            "world_center_up closing_axis defaults to object_short_axis in execute_primitive.",
            "For hollow objects, world_center_up may target an inner bottom; try rim for cup/bowl edges.",
            "rim can be selected with params.grasp_engine='rim'.",
            "Return flat params only; do not emit nested grasp_kwargs.",
        ),
        revision_examples=_GRASP_OBJECT_REVISION_EXAMPLES,
    ),
    PrimitiveSpec(
        name="grasp_object_link",
        description=(
            "Move the robot arm to grasp a named articulated object link, such as "
            "the button link on a stove. It only approaches the link; use "
            "close_gripper next to apply force."
        ),
        params=(
            PrimitiveParamSpec("object_name", "string scene entity id"),
            PrimitiveParamSpec("link_name", "string link id on the object"),
            PrimitiveParamSpec(
                "grasp_engine",
                "optional grasp engine selector; default world_center_up",
                required=False,
            ),
            PrimitiveParamSpec(
                "pregrasp_offset",
                "float meters between pregrasp and final link grasp pose",
            ),
            PrimitiveParamSpec(
                "world_top_inset",
                "float meters downward inset for world_center_up grasp",
            ),
            PrimitiveParamSpec(
                "closing_axis",
                "closing axis selector, e.g. world_y for stove button",
                required=False,
            ),
            PrimitiveParamSpec(
                "width_clearance",
                "optional float meters added to estimated grasp width",
                required=False,
            ),
            PrimitiveParamSpec(
                "max_gripper_width",
                "optional float meters upper bound for gripper opening",
                required=False,
            ),
            PrimitiveParamSpec(
                "num_waypoints",
                "optional int pregrasp path waypoints, default 100",
                required=False,
            ),
            PrimitiveParamSpec(
                "approach_step_size",
                "optional float cartesian grasp approach step, default 0.002",
                required=False,
            ),
            PrimitiveParamSpec(
                "final_hold_ms",
                "optional float final hold after joint paths; omitted uses env default",
                required=False,
            ),
        ),
        default_engine="world_center_up",
        engine_notes=(
            "For stove turn-state subtasks, use object_name=flat_stove_1 and "
            "link_name=button.",
            "First-try stove button params: pregrasp_offset=0.06, "
            "world_top_inset=0.01, closing_axis=world_y.",
        ),
    ),
    PrimitiveSpec(
        name="move_joint_relative_pose",
        description=(
            "Move one robot joint by a relative angle. For stove turn-state "
            "subtasks, rotate joint7 by -90 degrees for on or +90 degrees for off."
        ),
        params=(
            PrimitiveParamSpec("joint_name", "robot joint name, e.g. joint7"),
            PrimitiveParamSpec(
                "joint_delta_deg",
                "relative joint angle in degrees; -90 turns stove on, +90 turns it off",
            ),
            PrimitiveParamSpec(
                "joint_delta_rad",
                "optional relative joint angle in radians; overrides joint_delta_deg",
                required=False,
            ),
            PrimitiveParamSpec(
                "num_waypoints",
                "optional int joint path waypoints, default 20",
                required=False,
            ),
            PrimitiveParamSpec(
                "control_mode",
                "optional control mode, default position",
                required=False,
            ),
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
        description=("Move the grasped object into a target container region."),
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
                "optional MJCF site name on target. Fill only when the task specifies a target region and that exact site/region is provided by scene context, e.g. contain_region (not wooden_tray_1_contain_region). Leave omitted when unsure; never invent names such as top.",
                required=False,
            ),
            PrimitiveParamSpec(
                "bottom_clearance",
                "float meters above target region bottom for placement",
            ),
            PrimitiveParamSpec(
                "preplace_offset",
                "float meters above placement point before descent",
            ),
            *_PLACEMENT_EXTENDED_PARAMS,
            PrimitiveParamSpec(
                "approach_step_size",
                "optional float cartesian placement approach step, default 0.002",
                required=False,
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "num_waypoints",
                "optional int preplace path waypoints, default 100",
                required=False,
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "final_hold_ms",
                "optional float final hold after joint paths; omitted uses env default",
                required=False,
                expose_to_llm=False,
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
        revision_examples=_PUT_INTO_REGION_REVISION_EXAMPLES,
    ),
    PrimitiveSpec(
        name="put_on_region",
        description=("Move the grasped object onto a target support surface region."),
        params=(
            PrimitiveParamSpec(
                "grasped_object_name", "string scene entity id being held"
            ),
            PrimitiveParamSpec(
                "target_object_name",
                "string target support entity id, e.g. plate_1 or flat_stove_1",
            ),
            PrimitiveParamSpec(
                "region",
                "optional MJCF site name on target. Fill only when the task specifies a target region and that exact site/region is provided by scene context, e.g. cook_region. Leave omitted when unsure; never invent names such as top.",
                required=False,
            ),
            PrimitiveParamSpec(
                "placement_engine",
                (
                    "optional placement engine config: mapping from engine name to "
                    "{init, context}. Use point_goal when resolved_hint provides "
                    "goal_point; use region param instead when an MJCF site is known."
                ),
                required=False,
            ),
            PrimitiveParamSpec(
                "bottom_clearance",
                "float meters above target support surface for placement",
            ),
            PrimitiveParamSpec(
                "preplace_offset",
                "float meters above placement point before descent",
            ),
            *_PLACEMENT_EXTENDED_PARAMS,
            PrimitiveParamSpec(
                "approach_step_size",
                "optional float cartesian placement approach step, default 0.002",
                required=False,
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "num_waypoints",
                "optional int preplace path waypoints, default 100",
                required=False,
                expose_to_llm=False,
            ),
            PrimitiveParamSpec(
                "final_hold_ms",
                "optional float final hold after joint paths; omitted uses env default",
                required=False,
                expose_to_llm=False,
            ),
        ),
        engines={
            "site": PrimitiveEngineSpec(
                name="site",
                description=("Use explicit MJCF sites such as cook_region on a stove."),
            ),
            "support_surface": PrimitiveEngineSpec(
                name="support_surface",
                description=("Infer the upward support surface from target geometry."),
            ),
            "point_goal": PrimitiveEngineSpec(
                name="point_goal",
                description=(
                    "Place at an explicit world-space goal point on the support mesh."
                ),
                init_params=(
                    PrimitiveParamSpec(
                        "snap_goal_to_mesh",
                        "bool snap goal Z onto target support mesh, default true",
                        required=False,
                    ),
                ),
                context_params=(
                    PrimitiveParamSpec(
                        "goal_point",
                        "required [x,y,z] world goal copied from resolved_hint",
                    ),
                    PrimitiveParamSpec(
                        "goal_half_size",
                        "optional [hx,hy,hz] acceptance box half sizes",
                        required=False,
                    ),
                ),
            ),
        },
        engine_notes=(
            "Uses placement engine selected by params.placement_engine, else by "
            "relation='on' and region name.",
            "When resolved_hint.goal_point is present, set "
            "placement_engine.point_goal.context.goal_point verbatim; omit region.",
            "When target_region is present, set params.region; omit placement_engine.",
            "When neither, omit both to use support_surface.",
            "Approach axis is fixed to -z by execute_primitive.",
        ),
        revision_examples=_PUT_ON_REGION_REVISION_EXAMPLES,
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


def primitive_engine_details(tool: str) -> str:
    """Format Agent-visible engine choices for a primitive-planning prompt."""
    spec = PRIMITIVE_SPECS_BY_NAME.get(str(tool or ""))
    if spec is None or not spec.engines:
        return f"{tool}: no selectable engines."

    default_note = (
        f"; default={spec.default_engine}" if spec.default_engine is not None else ""
    )
    lines = [f"{tool} engines{default_note}:"]
    for engine in spec.engines.values():
        lines.append(f"- {engine.name}: {engine.description}")
        params = engine.prompt_params()
        if params:
            lines.extend(
                f"  - {param.name} ({'required' if param.required else 'optional'}): "
                f"{param.description}"
                for param in params
            )
    return "\n".join(lines)


def compact_tool_schema() -> str:
    return "|".join(spec.prompt_schema() for spec in PRIMITIVE_SPECS)


def primitive_revision_prompt(tool: str) -> str:
    tool = str(tool or "")
    spec = PRIMITIVE_SPECS_BY_NAME.get(tool)
    examples = ""
    if spec is not None and spec.revision_examples:
        examples = "\nExamples:\n" + "\n".join(
            f"{i}. {example}"
            for i, example in enumerate(spec.revision_examples, start=1)
        )
    return (
        f"Current primitive: {tool} - {primitive_description(tool)}\n"
        f"Allowed params:\n{primitive_param_details(tool)}"
        f"{examples}"
    )
