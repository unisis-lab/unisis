from __future__ import annotations

import argparse
import ctypes
import gc
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)
from unisis.synthesis.env.robot_telemetry_ui import install_unity_robot_telemetry
from unisis.synthesis.env.tactile_live_plot import (
    install_tactile_live_plots,
    patch_env_step_for_tactile_plots,
)

BASKET_NAME = "basket_1"
BASKET_CONTAIN_REGION = "contain_region"
DEFAULT_SCENE_YAML = "franka_alphabet_soup_basket.yaml"
PRE_TASK_STEPS = 200
SETTLE_STEPS = 1000


@dataclass(frozen=True)
class LiberoBasketTask:
    scene_yaml: str
    object_name: str
    grasp_kwargs: dict[str, Any]
    placement_kwargs: dict[str, Any]


def _world_center_up_grasp(
    *,
    world_top_inset: float,
    closing_axis: str,
) -> dict[str, Any]:
    return {
        "grasp_context": {
            "pregrasp_offset": 0.08,
            "width_clearance": 0.005,
            "max_gripper_width": 0.078,
        },
        "grasp_engine": {
            "world_center_up": {
                "init": {},
                "context": {
                    "world_top_inset": world_top_inset,
                    "closing_axis": closing_axis,
                },
            }
        },
    }


def _basket_placement(
    *,
    bottom_clearance: float,
    object_orientation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    placement_kwargs: dict[str, Any] = {
        "preplace_offset": 0.1,
        "approach_axis": "-z",
        "clearance": 0.005,
        "bottom_clearance": bottom_clearance,
        "settle_steps": 80,
    }
    if object_orientation is not None:
        placement_kwargs["object_orientation"] = object_orientation
    return placement_kwargs


LIBERO_BASKET_TASKS: tuple[LiberoBasketTask, ...] = (
    LiberoBasketTask(
        scene_yaml="franka_alphabet_soup_basket.yaml",
        object_name="alphabet_soup_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.03,
            closing_axis="world_x",
        ),
        placement_kwargs=_basket_placement(bottom_clearance=0.15),
    ),
    LiberoBasketTask(
        scene_yaml="franka_bbq_sauce_basket.yaml",
        object_name="bbq_sauce_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.03,
            closing_axis="world_y",
        ),
        placement_kwargs=_basket_placement(bottom_clearance=0.15),
    ),
    LiberoBasketTask(
        scene_yaml="franka_butter_basket.yaml",
        object_name="butter_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.005,
            closing_axis="world_y",
        ),
        placement_kwargs=_basket_placement(bottom_clearance=0.15),
    ),
    LiberoBasketTask(
        scene_yaml="franka_chocolate_pudding_basket.yaml",
        object_name="chocolate_pudding_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.01,
            closing_axis="world_y",
        ),
        placement_kwargs=_basket_placement(bottom_clearance=0.15),
    ),
    LiberoBasketTask(
        scene_yaml="franka_cream_cheese_basket.yaml",
        object_name="cream_cheese_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.005,
            closing_axis="world_y",
        ),
        placement_kwargs=_basket_placement(bottom_clearance=0.15),
    ),
    LiberoBasketTask(
        scene_yaml="franka_ketchup_basket.yaml",
        object_name="ketchup_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.015,
            closing_axis="object_short_axis",
        ),
        placement_kwargs=_basket_placement(
            bottom_clearance=0.2,
            object_orientation={
                "object_axis": "+y",
                "target_axis": "+region_z",
                "secondary_object_axis": "+x",
                "secondary_target_axis": "-world_y",
            },
        ),
    ),
    LiberoBasketTask(
        scene_yaml="franka_milk_basket.yaml",
        object_name="milk_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.02,
            closing_axis="world_x",
        ),
        placement_kwargs=_basket_placement(
            bottom_clearance=0.2,
            object_orientation={
                "object_axis": "+y",
                "target_axis": "+region_z",
                "secondary_object_axis": "+x",
                "secondary_target_axis": "-world_y",
            },
        ),
    ),
    LiberoBasketTask(
        scene_yaml="franka_orange_juice_basket.yaml",
        object_name="orange_juice_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.02,
            closing_axis="world_x",
        ),
        placement_kwargs=_basket_placement(
            bottom_clearance=0.2,
            object_orientation={
                "object_axis": "+y",
                "target_axis": "+region_z",
                "secondary_object_axis": "+x",
                "secondary_target_axis": "-world_y",
            },
        ),
    ),
    LiberoBasketTask(
        scene_yaml="franka_salad_dressing_basket.yaml",
        object_name="salad_dressing_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.015,
            closing_axis="world_x",
        ),
        placement_kwargs=_basket_placement(
            bottom_clearance=0.2,
            object_orientation={
                "object_axis": "+y",
                "target_axis": "+region_z",
                "secondary_object_axis": "+x",
                "secondary_target_axis": "-world_y",
            },
        ),
    ),
    LiberoBasketTask(
        scene_yaml="franka_tomato_sauce_basket.yaml",
        object_name="tomato_sauce_1",
        grasp_kwargs=_world_center_up_grasp(
            world_top_inset=0.015,
            closing_axis="world_x",
        ),
        placement_kwargs=_basket_placement(
            bottom_clearance=0.15,
            object_orientation={
                "object_axis": "+y",
                "target_axis": "+region_z",
                "secondary_object_axis": "+x",
                "secondary_target_axis": "-world_y",
            },
        ),
    ),
)

_TASKS_BY_SCENE_YAML = {task.scene_yaml: task for task in LIBERO_BASKET_TASKS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a lab Franka LIBERO basket task.")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "--scene-yaml",
        default=DEFAULT_SCENE_YAML,
        help="LIBERO scene YAML under examples/lab/libero, or a full path.",
    )
    parser.add_argument(
        "--scene-offset",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=None,
        help="Override scene.offset from YAML for the Unity visual scene.",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show Genesis viewer (Unisis physics backend window).",
    )
    parser.add_argument(
        "--show-fps-console",
        action="store_true",
        help="Show Genesis FPS logs in the console.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of basket episodes to run before exiting. Omit to loop forever.",
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str | Path) -> Path:
    path = Path(scene_yaml).expanduser()
    if path.is_file():
        return path.resolve()

    repo_root = Path(__file__).resolve().parents[3]
    if len(path.parts) == 1:
        lab_libero_path = (
            repo_root / "examples" / "lab" / "libero" / path.name
        ).resolve()
        if lab_libero_path.is_file():
            return lab_libero_path

        lab_path = (repo_root / "examples" / "lab" / path.name).resolve()
        if lab_path.is_file():
            return lab_path

    resolved = path.resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"Scene YAML not found: {str(scene_yaml)!r} "
        f"(tried examples/lab/libero, examples/lab, and {resolved})"
    )


def resolve_libero_basket_task(scene_yaml: str | Path) -> LiberoBasketTask:
    scene_name = Path(scene_yaml).name
    task = _TASKS_BY_SCENE_YAML.get(scene_name)
    if task is None:
        known_scenes = ", ".join(sorted(_TASKS_BY_SCENE_YAML))
        raise KeyError(
            f"No LIBERO basket task parameters registered for {scene_name!r}. "
            f"Known scene YAMLs: {known_scenes}"
        )
    return task


def apply_unity_port(env: UnisisBaseEnv, port: int | None) -> None:
    cfg = load_default()
    base = cfg.get("service") or ServiceConfig()
    sync_port = int(port) if port is not None else int(base.port)
    mesh_http_port = int(port) + 200 if port is not None else base.mesh_http_port
    env.sim._service = ServiceConfig(
        host=getattr(base, "host", "127.0.0.1"),
        port=sync_port,
        mesh_http_port=mesh_http_port,
        mesh_url_host=getattr(base, "mesh_url_host", None),
    )


def release_episode_memory() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (AttributeError, OSError):
            pass


def put_libero_object_in_basket(
    env: UnisisBaseEnv,
    task: LiberoBasketTask,
) -> None:
    grasp_object(env, task.object_name, grasp_kwargs=deepcopy(task.grasp_kwargs))
    close_gripper(env, bound_object=task.object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.2))
    put_into_region(
        env,
        grasped_object_name=task.object_name,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=deepcopy(task.placement_kwargs),
    )
    open_gripper(env, bound_object=task.object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_libero_basket_episode(
    env: UnisisBaseEnv,
    task: LiberoBasketTask,
    *,
    pre_task_steps: int = PRE_TASK_STEPS,
    settle_steps: int = SETTLE_STEPS,
) -> None:
    open_gripper(env)
    env.step(pre_task_steps)
    put_libero_object_in_basket(env, task)
    env.step(settle_steps)


def main() -> None:
    args = parse_args()
    if args.episodes is not None and args.episodes < 0:
        raise ValueError("--episodes must be non-negative.")

    scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)
    task = resolve_libero_basket_task(scene_yaml_path)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_fps_console=args.show_fps_console,
            show_viewer=args.vis,
            enable_unity_sync=True,
        )
    )
    apply_unity_port(env, args.port)

    plot_session = None
    try:
        print(scene_yaml_path)
        print(f"task object: {task.object_name}")
        if args.port is not None:
            print(f"Unity sync port: {args.port}")
        env.load_scene_from_yaml(scene_yaml_path, scene_offset=args.scene_offset)
        install_unity_robot_telemetry(env, log_prefix="libero_basket")
        plot_session = install_tactile_live_plots(env, enabled=args.vis)
        patch_env_step_for_tactile_plots(env, plot_session)

        episode_idx = 0
        while args.episodes is None or episode_idx < args.episodes:
            run_libero_basket_episode(env, task)
            episode_idx += 1
            env.sim.reset_scene()
            release_episode_memory()
    finally:
        if plot_session is not None:
            plot_session.close()
        env.close()


if __name__ == "__main__":
    main()
