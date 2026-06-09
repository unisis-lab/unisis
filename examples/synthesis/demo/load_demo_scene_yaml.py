import argparse
from pathlib import Path

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)
from unisis.synthesis.utils.robot_telemetry_ui import RobotTelemetryUiLogger

# lab3 bundle YAMLs use cube_*; examples/lab uses object_*
STACK_STEPS_PRESETS: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        ("cube_red", "flat_yellow_block"),
        ("cube_green", "cube_red"),
        ("cube_blue", "cube_green"),
    ),
    (
        ("object_red", "object_yellow"),
        ("object_green", "object_red"),
        ("object_blue", "object_green"),
    ),
)

GRASP_WAYPOINTS = 120
CONTACT_WAYPOINTS = 120
GRIPPER_WIDTH = 0.028

SCENE_BUNDLE_DIR = Path("benchmarks/tactile_benchmark_mini/bundles/lab3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the demo scene YAML stack task.")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "--scene-yaml",
        default="franka_0_cylinder.yaml",
        help=(
            "Scene YAML under lab3 bundle, examples/lab, or a full path. "
            "Examples: franka_0_cube.yaml, rizon4_0_cylinder.yaml"
        ),
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show Genesis viewer (Unisis physics backend window).",
    )
    parser.add_argument(
        "--idle",
        action="store_true",
        help=(
            "Only run physics + Unity sync (no stack task). "
            "Use this to test Unity spring-drag without the arm executing scripted motion."
        ),
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    path = Path(scene_yaml).expanduser()
    if path.is_file():
        return path.resolve()

    repo_root = Path(__file__).resolve().parents[3]
    if len(path.parts) == 1:
        bundle_path = (repo_root / SCENE_BUNDLE_DIR / path.name).resolve()
        if bundle_path.is_file():
            return bundle_path
        lab_path = (repo_root / "examples" / "lab" / path.name).resolve()
        if lab_path.is_file():
            return lab_path

    resolved = path.resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"Scene YAML not found: {scene_yaml!r} "
        f"(tried lab3 bundle, examples/lab, and {resolved})"
    )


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


def install_unity_robot_telemetry(env: UnisisBaseEnv) -> RobotTelemetryUiLogger | None:
    """Push end-effector curves to UnisisRobotTimelineUi over Unity TCP."""
    if not env.config.enable_unity_sync:
        return None
    adapters = dict(env.robot_adapters_by_name)
    if not adapters:
        print(
            "[load_demo] robot telemetry skipped: no robot adapters on env "
            f"(entities={list(env.entities_by_name.keys())})"
        )
        return None
    telemetry = RobotTelemetryUiLogger(env.sim, adapters, enabled=True)
    telemetry.wait_until_unity_ready()
    telemetry.publish_schema()
    telemetry.install_step_hook()
    print(f"[load_demo] robot telemetry adapters: {sorted(adapters.keys())}")
    return telemetry


def resolve_stack_steps(env: UnisisBaseEnv) -> tuple[tuple[str, str], ...]:
    """Pick cube_* (lab3) or object_* (examples/lab) based on loaded scene entities."""
    for preset in STACK_STEPS_PRESETS:
        names = {name for pair in preset for name in pair}
        if all(env.get_entity(name) is not None for name in names):
            return preset
    raise KeyError(
        "No known stack object set found in scene. "
        f"Expected one of: {[list({n for p in pr for n in p}) for pr in STACK_STEPS_PRESETS]}"
    )


def stack_object_on_target(
    env: UnisisBaseEnv,
    object_name: str,
    target_name: str,
) -> None:
    open_gripper(env)
    grasp_object(
        env,
        object_name,
        grasp_kwargs={"num_waypoints": GRASP_WAYPOINTS},
    )
    close_gripper(env, gripper_width=GRIPPER_WIDTH)

    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.08],
        planner="cartesian_push",
        grasped_object_name=object_name,
    )
    # return
    move_to_contact(
        env,
        grasped_object_name=object_name,
        target_object_name=target_name,
        max_approach_distance=0.25,
        grasped_shape_engine={"z_aligned": {}},
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
        contact_kwargs={
            "approach_step_size": 0.0015,
            "num_waypoints": CONTACT_WAYPOINTS,
            "precontact_offset": 0.05,
        },
    )
    open_gripper(env)
    env.step(80)
    move_relative_pose(env, position=[0.0, 0.0, 0.05], planner="cartesian_push")


if __name__ == "__main__":
    args = parse_args()

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=args.vis,
            enable_unity_sync=True,
        )
    )
    apply_unity_port(env, args.port)

    try:
        scene_path = resolve_scene_yaml_path(args.scene_yaml)
        print(scene_path)
        if args.port is not None:
            print(f"Unity sync port: {args.port}")
        env.load_scene_from_yaml(scene_path)
        install_unity_robot_telemetry(env)
        if args.idle:
            print(
                "Idle mode: only stepping physics (no stack task). "
                "Drag cubes in Unity; arm holds last pose."
            )
            while True:
                env.step()
        else:
            stack_steps = resolve_stack_steps(env)
            print(f"stack steps: {stack_steps}")
            while True:  # run multiple episodes in the same scene
                open_gripper(env)
                move_relative_pose(
                    env,
                    position=[0.0, 0.0, 0.05],
                    planner="cartesian_push",
                )
                for object_name, target_name in stack_steps:
                    stack_object_on_target(
                        env,
                        object_name,
                        target_name,
                    )

                env.step(1000)
                env.sim.reset_scene()
        # while True:
        #     env.step()
    finally:
        env.close()
