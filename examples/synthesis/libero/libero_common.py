from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    approach_articulation,
    close_gripper,
    execute_articulation,
    grasp_object,
    grasp_object_link,
    move_joint_relative_pose,
    move_relative_pose,
    open_gripper,
    put_into_region,
    put_on_region,
)
from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker
from unisis.synthesis.utils.robot_telemetry_ui import install_unity_robot_telemetry

_PREDICATE_PATTERN = re.compile(r"\((On|In|Open|Close|Turnon|Turnoff)\s+([^()]+?)\)")
_DRAWER_LINK_BY_REGION = {
    "top_region": "cabinet_top",
    "middle_region": "cabinet_middle",
    "bottom_region": "cabinet_bottom",
}
_DRAWER_JOINT_BY_REGION = {
    "top_region": "top_level",
    "middle_region": "middle_level",
    "bottom_region": "bottom_level",
}
_DRAWER_OPEN_QPOS = -0.14
_DRAWER_CLOSED_QPOS = 0.0
_DRAWER_MOTION_STEPS = 24
_DRAWER_HAND_STEP = 0.006
_MICROWAVE_DOOR_LINK = "microdoorroot"
_MICROWAVE_DOOR_JOINT = "microjoint"
_MICROWAVE_OPEN_QPOS = -1.57
_MICROWAVE_CLOSED_QPOS = 0.0

_GENERIC_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.02,
                "closing_axis": "world_x",
            },
        }
    },
}

_BOWL_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+z",
                "local_aabb_surface_offset": -0.006,
                "local_aabb_center_offset": (-0.05, 0.0, 0.0),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}

_MUG_GRASP_KWARGS = {
    "num_waypoints": 150,
    "grasp_context": {
        "pregrasp_offset": 0.02,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+x",
                "local_aabb_surface_offset": -0.0,
                "local_aabb_center_offset": (0.0, 0.0, 0.01),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}

_MOKA_POT_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.01,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_surface_offset": -0.012,
                "local_aabb_direction": "+z",
                "local_aabb_center_offset": (0, 0.05, 0),
            },
        }
    },
}

_DEFAULT_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "clearance": 0.005,
    "bottom_clearance": 0.01,
    "settle_steps": 80,
}

_CONTAINER_PLACEMENT_KWARGS = {
    **_DEFAULT_PLACEMENT_KWARGS,
    "bottom_clearance": 0.15,
}


@dataclass(frozen=True)
class LiberoPredicate:
    name: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class LiberoSceneSpec:
    path: Path
    language: str
    goal: str
    entity_ids: tuple[str, ...]
    predicates: tuple[LiberoPredicate, ...]
    camera: dict[str, Any]
    pre_task_settle_steps: int


def load_libero_scene_spec(scene_yaml_path: str | Path) -> LiberoSceneSpec:
    path = Path(scene_yaml_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        scene_config = yaml.safe_load(f)

    metadata = scene_config.get("metadata", {})
    goal = str(metadata.get("goal", ""))
    predicates = tuple(
        LiberoPredicate(name=name, args=tuple(args.split()))
        for name, args in _PREDICATE_PATTERN.findall(goal)
    )
    entity_ids = tuple(
        entity["id"]
        for entity in scene_config.get("entities", [])
        if isinstance(entity, dict) and "id" in entity
    )
    return LiberoSceneSpec(
        path=path,
        language=str(metadata.get("language", "")),
        goal=goal,
        entity_ids=entity_ids,
        predicates=predicates,
        camera=scene_config.get("camera", {}),
        pre_task_settle_steps=int(metadata.get("pre_task_settle_steps", 200)),
    )


def execute_libero_task(env: UnisisBaseEnv, scene_yaml_path: str | Path) -> None:
    spec = load_libero_scene_spec(scene_yaml_path)
    if not spec.predicates:
        raise ValueError(f"No supported predicates found in {spec.path}: {spec.goal}")

    for predicate in spec.predicates:
        if predicate.name in {"On", "In"}:
            _execute_placement_predicate(env, spec, predicate)
        elif predicate.name == "Open":
            _execute_drawer_predicate(env, spec, predicate, open_drawer=True)
        elif predicate.name == "Close":
            _execute_drawer_predicate(env, spec, predicate, open_drawer=False)
        elif predicate.name == "Turnon":
            _set_stove_state(env, predicate.args[0], turn_on=True)
        elif predicate.name == "Turnoff":
            _set_stove_state(env, predicate.args[0], turn_on=False)
        else:
            raise ValueError(f"Unsupported Libero predicate: {predicate}")


def print_libero_goal_evaluation(
    env: UnisisBaseEnv,
    scene_yaml_path: str | Path,
) -> None:
    checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)
    result = checker.evaluate(env)
    print("[libero goal] ===== evaluation =====")
    print(f"[libero goal] goal: {checker.problem.goal}")
    print(f"[libero goal] success: {result.success}")
    for predicate_result in result.predicate_results:
        print(
            "[libero goal] "
            f"{predicate_result.expression}: {predicate_result.success}"
        )
    print("[libero goal] ======================")


def apply_unity_port(env: UnisisBaseEnv, port: int | None) -> None:
    if port is None:
        return
    cfg = load_default()
    base = cfg.get("service") or ServiceConfig()
    env.sim._service = ServiceConfig(
        host=str(getattr(base, "host", "127.0.0.1")),
        port=int(port),
        mesh_http_port=int(port) + 200,
        mesh_url_host=getattr(base, "mesh_url_host", None),
    )


def run_libero_scene(
    scene_yaml_path: str | Path,
    *,
    show_viewer: bool = False,
    record: bool = False,
    output: str | Path | None = None,
    port: int | None = None,
) -> None:
    spec = load_libero_scene_spec(scene_yaml_path)
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=show_viewer,
            enable_unity_sync=True,
            auto_add_ground=False,
            recording_camera_pos=spec.camera.get("camera_pos", (2.0, 0.0, 2.5)),
            recording_camera_lookat=spec.camera.get("camera_lookat", (0.0, 0.0, 0.8)),
            recording_camera_fov=spec.camera.get("camera_fov", 40),
        )
    )
    apply_unity_port(env, port)

    try:
        env.load_scene_from_yaml(spec.path, auto_build=True)
        install_unity_robot_telemetry(env, log_prefix="libero")
        if port is not None:
            print(f"[libero] Unity sync port: {port}")

        def run_episode() -> None:
            if spec.pre_task_settle_steps > 0:
                env.step(spec.pre_task_settle_steps)
            if record:
                env.start_recording()
            execute_libero_task(env, spec.path)
            print_libero_goal_evaluation(env, spec.path)
            if record:
                output_path = (
                    Path(output) if output is not None else _default_output_path(spec)
                )
                env.stop_recording(str(output_path))
            env.step(1000)

        if record:
            run_episode()
            return

        run_count = 0
        while True:
            run_count += 1
            print(f"[libero episode] start: {run_count}")
            run_episode()
            print(f"[libero episode] done: {run_count}; resetting scene.")
            env.sim.reset_scene()
    finally:
        env.close()


def main(scene_yaml_path: str | Path | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run a migrated LIBERO synthesis task."
    )
    parser.add_argument("scene_yaml", nargs="?", default=str(scene_yaml_path or ""))
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.scene_yaml:
        parser.error("scene_yaml is required.")
    run_libero_scene(
        args.scene_yaml,
        show_viewer=args.viewer,
        record=args.record,
        output=args.output,
        port=args.port,
    )


def _execute_placement_predicate(
    env: UnisisBaseEnv,
    spec: LiberoSceneSpec,
    predicate: LiberoPredicate,
) -> None:
    object_name, target_term = predicate.args
    target_object_name, region = _split_target_term(target_term, spec.entity_ids)
    placement_region = _placement_region_for(target_object_name, region)

    _pick_object(env, object_name)
    target_link_name = _drawer_link_for_region(target_object_name, region)
    placement_kwargs = _placement_kwargs_for(
        predicate.name, target_object_name, placement_region
    )
    if predicate.name == "In":
        put_into_region(
            env,
            grasped_object_name=object_name,
            target_object_name=target_object_name,
            region=None if target_link_name else placement_region,
            target_link_name=target_link_name,
            placement_kwargs=placement_kwargs,
        )
    else:
        put_on_region(
            env,
            grasped_object_name=object_name,
            target_object_name=target_object_name,
            region=placement_region,
            placement_kwargs=placement_kwargs,
        )
    open_gripper(env, bound_object=object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def _pick_object(env: UnisisBaseEnv, object_name: str) -> None:
    grasp_object(env, object_name, grasp_kwargs=_grasp_kwargs_for(object_name))
    close_gripper(env, bound_object=object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.05), planner="cartesian_push")


def _execute_drawer_predicate(
    env: UnisisBaseEnv,
    spec: LiberoSceneSpec,
    predicate: LiberoPredicate,
    *,
    open_drawer: bool,
) -> None:
    target_object_name, region = _split_target_term(predicate.args[0], spec.entity_ids)
    if "microwave" in target_object_name:
        _execute_microwave_predicate(env, target_object_name, open_door=open_drawer)
        return

    link_name = _drawer_link_for_region(target_object_name, region)
    if link_name is None:
        raise ValueError(f"Could not resolve drawer link for {predicate.args[0]!r}.")

    open_gripper(env)
    approach_articulation(
        env,
        target_object_name,
        link=link_name,
        articulation_kwargs=_drawer_approach_kwargs(open_drawer=open_drawer),
    )
    _drive_drawer_joint(env, target_object_name, region, open_drawer=open_drawer)


def _execute_microwave_predicate(
    env: UnisisBaseEnv,
    microwave_name: str,
    *,
    open_door: bool,
) -> None:
    open_gripper(env)
    approach_articulation(
        env,
        microwave_name,
        link=_MICROWAVE_DOOR_LINK,
        articulation_kwargs=_microwave_approach_kwargs(),
    )
    execute_articulation(
        env,
        microwave_name,
        link=_MICROWAVE_DOOR_LINK,
        articulation_kwargs=_microwave_execute_kwargs(open_door=open_door),
    )
    move_relative_pose(env, position=(0.0, -0.1, 0.1), planner="cartesian_push")


def _set_stove_state(env: UnisisBaseEnv, stove_name: str, *, turn_on: bool) -> None:
    grasp_object_link(
        env,
        stove_name,
        "button",
        grasp_kwargs={
            "grasp_context": {
                "pregrasp_offset": 0.06,
                "width_clearance": 0.01,
                "max_gripper_width": 0.08,
            },
            "grasp_engine": {
                "world_center_up": {
                    "init": {},
                    "context": {
                        "world_top_inset": 0.01,
                        "closing_axis": "world_y",
                    },
                }
            },
        },
    )
    close_gripper(env, gripper_width=0.015, grasp_force=(-200, -200))
    delta = -90.0 if turn_on else 90.0
    move_joint_relative_pose(env, {"joint7": np.deg2rad(delta)}, num_waypoints=90)
    open_gripper(env)


def _split_target_term(
    target_term: str, entity_ids: tuple[str, ...]
) -> tuple[str, str | None]:
    for entity_id in sorted(entity_ids, key=len, reverse=True):
        if target_term == entity_id:
            return entity_id, None
        prefix = f"{entity_id}_"
        if target_term.startswith(prefix):
            return entity_id, target_term.removeprefix(prefix)
    return target_term, None


def _placement_region_for(target_object_name: str, region: str | None) -> str | None:
    if region is None:
        return None
    if "desk_caddy" not in target_object_name:
        return region
    return {
        "left_contain_region": "right_contain_region",
        "right_contain_region": "left_contain_region",
    }.get(region, region)


def _drawer_link_for_region(target_object_name: str, region: str | None) -> str | None:
    if region is None:
        return None
    if "cabinet" not in target_object_name:
        return None
    return _DRAWER_LINK_BY_REGION.get(region)


def _drive_drawer_joint(
    env: UnisisBaseEnv,
    target_object_name: str,
    region: str | None,
    *,
    open_drawer: bool,
) -> None:
    joint_name = _drawer_joint_for_region(target_object_name, region)
    if joint_name is None:
        raise ValueError(
            f"Could not resolve drawer joint for {target_object_name}_{region}."
        )

    drawer = env.entities_by_name[target_object_name]
    backend = drawer._backend_entity
    if backend is None:
        raise ValueError(f"Drawer entity is not built: {target_object_name}")

    joint = backend.get_joint(name=joint_name)
    dof_idx = int(joint.dofs_idx_local[0])
    target_qpos = _DRAWER_OPEN_QPOS if open_drawer else _DRAWER_CLOSED_QPOS
    current_qpos = float(backend.get_qpos()[joint.qs_idx_local[0]])
    hand_delta = _drawer_hand_delta(open_drawer=open_drawer)
    for qpos in _drawer_motion_targets(
        current_qpos=current_qpos, target_qpos=target_qpos
    ):
        drawer.set_dofs_position([qpos], [dof_idx])
        drawer.control_joint_positions([qpos], [dof_idx])
        move_relative_pose(env, position=hand_delta, planner="cartesian_push")
    open_gripper(env)
    retreat_y = -0.06 if open_drawer else 0.06
    move_relative_pose(env, position=(0.0, retreat_y, 0.06), planner="cartesian_push")


def _drawer_motion_targets(
    *,
    current_qpos: float,
    target_qpos: float,
    steps: int = _DRAWER_MOTION_STEPS,
) -> list[float]:
    if steps <= 1 or abs(current_qpos - target_qpos) < 1e-8:
        return [target_qpos]
    return [
        float(value) for value in np.linspace(current_qpos, target_qpos, steps + 1)[1:]
    ]


def _drawer_hand_delta(*, open_drawer: bool) -> tuple[float, float, float]:
    direction = -1.0 if open_drawer else 1.0
    return (0.0, direction * _DRAWER_HAND_STEP, 0.0)


def _drawer_joint_for_region(target_object_name: str, region: str | None) -> str | None:
    if region is None:
        return None
    if "cabinet" not in target_object_name:
        return None
    return _DRAWER_JOINT_BY_REGION.get(region)


def _placement_kwargs_for(
    predicate_name: str,
    target_object_name: str,
    region: str | None,
) -> dict[str, Any]:
    if predicate_name == "In":
        if region == "contain_region":
            return _CONTAINER_PLACEMENT_KWARGS
        return _DEFAULT_PLACEMENT_KWARGS
    if target_object_name == "flat_stove_1" and region == "cook_region":
        return {"preplace_offset": 0.1}
    return _DEFAULT_PLACEMENT_KWARGS


def _grasp_kwargs_for(object_name: str) -> dict[str, Any]:
    if "akita_black_bowl" in object_name or "white_bowl" in object_name:
        return _BOWL_GRASP_KWARGS
    if "mug" in object_name:
        return _MUG_GRASP_KWARGS
    if "moka_pot" in object_name:
        return _MOKA_POT_GRASP_KWARGS
    return _GENERIC_GRASP_KWARGS


def _drawer_approach_kwargs(*, open_drawer: bool) -> dict[str, Any]:
    direction = (0.0, 1.0, 0.0) if open_drawer else (0.0, -1.0, 0.0)
    return {
        "articulation_engine": {
            "push": {
                "init": {},
                "context": {
                    "direction": direction,
                    "frame": "world",
                    "offset": 0.10,
                    "approach_direction": (0.0, direction[1], -1.0),
                    "closing_axis": (1.0, 0.0, 0.0),
                    "closing_axis_frame": "world",
                    "step_size": 0.002,
                },
            },
        },
    }


def _drawer_execute_kwargs(*, open_drawer: bool) -> dict[str, Any]:
    direction = (0.0, 1.0, 0.0) if open_drawer else (0.0, -1.0, 0.0)
    return {
        "articulation_engine": {
            "push": {
                "init": {},
                "context": {
                    "direction": direction,
                    "frame": "world",
                    "distance": 0.15,
                    "step_size": 0.002,
                },
            },
        },
    }


def _microwave_approach_kwargs() -> dict[str, Any]:
    return {
        "articulation_context": {
            "num_waypoints": 120,
        },
        "articulation_engine": {
            "push": {
                "init": {},
                "context": {
                    "direction": (0.939, -0.343, 0.0),
                    "frame": "world",
                    "offset": 0.1,
                    "face_percentile": 10.0,
                    "approach_direction": "-z",
                    "step_size": 0.002,
                },
            },
        },
    }


def _microwave_execute_kwargs(*, open_door: bool) -> dict[str, Any]:
    target_qpos = _MICROWAVE_OPEN_QPOS if open_door else _MICROWAVE_CLOSED_QPOS
    return {
        "articulation_context": {
            "num_waypoints": 80,
        },
        "articulation_engine": {
            "hinge": {
                "init": {},
                "context": {
                    "joint": _MICROWAVE_DOOR_JOINT,
                    "target_joint_position": target_qpos,
                    "step_size": 0.002,
                },
            },
        },
    }


def _default_output_path(spec: LiberoSceneSpec) -> Path:
    return Path("output") / f"{spec.path.stem}.mp4"
