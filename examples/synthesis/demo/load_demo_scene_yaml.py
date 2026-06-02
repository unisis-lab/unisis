import argparse
import os.path
import time
from datetime import datetime
from pathlib import Path

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    is_on_top_of,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)
from unisis.synthesis.utils.robot_telemetry_ui import RobotTelemetryUiLogger

STACK_STEPS = (
    ("cube_red", "flat_yellow_block"),
    ("cube_green", "cube_red"),
    ("cube_blue", "cube_green"),
)
LIFT_HEIGHT = 0.08
DEFAULT_SCENE_YAML = "dual_0_cube.yaml"
SCENE_BUNDLE_DIR = Path("benchmarks/tactile_benchmark_mini/bundles/lab3")

# Unity log colors (optional; default white when omitted)
LOG_SUCCESS = "green"
LOG_FAILURE = "red"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a lab3 scene YAML and run the cube-stacking demo."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "--scene-yaml",
        type=str,
        default=None,
        help=(
            "Scene YAML filename under lab3 bundle, or a full path "
            f"(default: {DEFAULT_SCENE_YAML})."
        ),
    )
    return parser.parse_args()


def _resolve_scene_yaml(scene_yaml: str | None) -> Path:
    name = scene_yaml or DEFAULT_SCENE_YAML
    path = Path(name)
    if path.is_file():
        return path.resolve()
    bundle_path = (SCENE_BUNDLE_DIR / name).resolve()
    if bundle_path.is_file():
        return bundle_path
    raise FileNotFoundError(
        f"Scene YAML not found: {name!r} (also tried {bundle_path})"
    )


def _apply_unity_port(env: UnisisBaseEnv, port: int | None) -> None:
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


def _unity_is_connected(env: UnisisBaseEnv) -> bool:
    plugin = getattr(env.sim, "_unity_plugin", None)
    return bool(
        plugin
        and getattr(plugin, "server", None)
        and plugin.server.transport.is_connected()
    )


def _ui_log(env: UnisisBaseEnv, text: str, *, color: str | None = None) -> None:
    if not env.config.enable_unity_sync:
        return
    env.sim.send_ui_log(
        text,
        time=datetime.now().strftime("%H:%M:%S"),
        color=color,
    )


def _send_ui_log_when_ready(env: UnisisBaseEnv, text: str, *, wait_s: float = 15.0) -> None:
    """Send once Unity TCP is up (or queue until connect)."""
    if not env.config.enable_unity_sync:
        return
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline and not _unity_is_connected(env):
        time.sleep(0.2)
    _ui_log(env, text)


def check_stack(env: UnisisBaseEnv) -> bool:
    results = [
        (cube_name, target_name, is_on_top_of(env, cube_name, target_name))
        for cube_name, target_name in STACK_STEPS
    ]
    for cube_name, target_name, is_stacked in results:
        print(f"[stack-check] {cube_name} on {target_name}: {is_stacked}")
    success = all(is_stacked for _, _, is_stacked in results)
    print(f"[stack-check] success: {success}")
    return success


def stack_cube_on_target(env: UnisisBaseEnv, cube_name: str, target_name: str) -> None:
    _ui_log(env, f"stack begin: {cube_name} -> {target_name}")

    _ui_log(env, "open_gripper (before)")
    open_gripper(env)
    _ui_log(env, "open_gripper (done)", color=LOG_SUCCESS)

    _ui_log(env, f"grasp_object {cube_name} (before)")
    grasp_object(env, cube_name, grasp_kwargs={"num_waypoints": 250})
    _ui_log(env, f"grasp_object {cube_name} (done)", color=LOG_SUCCESS)

    _ui_log(env, f"close_gripper on {cube_name} (before)")
    close_gripper(env, gripper_width=0.03)
    _ui_log(env, f"close_gripper on {cube_name} (done)", color=LOG_SUCCESS)

    _ui_log(env, f"lift {cube_name} +{LIFT_HEIGHT}m (before)")
    move_relative_pose(
        env,
        position=[0.0, 0.0, LIFT_HEIGHT],
        planner="cartesian_push",
        grasped_object_name=cube_name,
    )
    _ui_log(env, f"lift {cube_name} (done)", color=LOG_SUCCESS)

    _ui_log(env, f"move_to_contact {cube_name} -> {target_name} (before)")
    contact = move_to_contact(
        env,
        grasped_object_name=cube_name,
        target_object_name=target_name,
        max_approach_distance=0.25,
        grasped_shape_engine={"z_aligned": {}},
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
        contact_kwargs={
            "approach_step_size": 0.0015,
            "num_waypoints": 250,
            "precontact_offset": 0.05,
        },
    )
    if contact.get("target_contact_detected"):
        _ui_log(env, "move_to_contact (done, contact detected)", color=LOG_SUCCESS)
    else:
        _ui_log(env, "move_to_contact (done, contact not detected)", color=LOG_FAILURE)

    _ui_log(env, f"open_gripper release on {target_name} (before)")
    open_gripper(env)
    _ui_log(env, "open_gripper release (done)", color=LOG_SUCCESS)

    _ui_log(env, "settle after release (before)")
    env.step(80)
    _ui_log(env, "settle after release (done)", color=LOG_SUCCESS)

    _ui_log(env, f"retreat +{LIFT_HEIGHT}m (before)")
    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.05],
        planner="cartesian_push",
    )
    _ui_log(env, "retreat (done)", color=LOG_SUCCESS)

    _ui_log(env, f"stack end: {cube_name} on {target_name}", color=LOG_SUCCESS)


def main() -> None:
    args = _parse_args()
    scene_yaml_path = _resolve_scene_yaml(args.scene_yaml)
    scene_yaml_name = scene_yaml_path.name
    print(scene_yaml_name)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=False,
            enable_unity_sync=True,
        )
    )
    _apply_unity_port(env, args.port)

    try:
        env.load_scene_from_yaml(str(scene_yaml_path))
        _send_ui_log_when_ready(env, "Demo started")
        telemetry_ui = RobotTelemetryUiLogger(
            env.sim,
            env.robot_adapters_by_name,
            enabled=env.config.enable_unity_sync,
        )
        telemetry_ui.wait_until_unity_ready()
        telemetry_ui.publish_schema()
        telemetry_ui.install_step_hook()

        # env.start_recording()
        while True:  # run multiple episodes in the same scene
            _ui_log(env, "episode begin")

            _ui_log(env, "open_gripper initial (before)")
            open_gripper(env)
            _ui_log(env, "open_gripper initial (done)", color=LOG_SUCCESS)

            _ui_log(env, f"move_relative_pose warmup +{LIFT_HEIGHT}m (before)")
            move_relative_pose(
                env,
                position=[0.0, 0.0, LIFT_HEIGHT],
                planner="cartesian_push",
            )
            _ui_log(env, "move_relative_pose warmup (done)", color=LOG_SUCCESS)

            for cube_name, target_name in STACK_STEPS:
                stack_cube_on_target(env, cube_name, target_name)

            output_file = os.path.join(
                "output", scene_yaml_name.replace(".yaml", ".mp4")
            )
            # env.stop_recording(output_file)
            env.step(1000)

            if not check_stack(env):
                input()

            env.sim.reset_scene()
            _ui_log(env, "scene reset, next episode", color=LOG_SUCCESS)
    finally:
        env.close()


if __name__ == "__main__":
    main()
