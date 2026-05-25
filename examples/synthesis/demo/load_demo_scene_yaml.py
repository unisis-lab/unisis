import time
from datetime import datetime

from unisis.engine.config import Device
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

STACK_STEPS = (
    ("cube_red", "flat_yellow_block"),
    ("cube_green", "cube_red"),
    ("cube_blue", "cube_green"),
)
LIFT_HEIGHT = 0.08

# Unity log colors (optional; default white when omitted)
LOG_SUCCESS = "green"
LOG_FAILURE = "red"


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


def stack_cube_on_target(env: UnisisBaseEnv, cube_name: str, target_name: str) -> None:
    _ui_log(env, f"stack begin: {cube_name} -> {target_name}")

    _ui_log(env, "open_gripper (before)")
    open_gripper(env)
    _ui_log(env, "open_gripper (done)", color=LOG_SUCCESS)

    _ui_log(env, f"grasp_object {cube_name} (before)")
    grasp_object(env, cube_name)
    _ui_log(env, f"grasp_object {cube_name} (done)", color=LOG_SUCCESS)

    _ui_log(env, f"close_gripper on {cube_name} (before)")
    close_gripper(env)
    _ui_log(env, f"close_gripper on {cube_name} (done)", color=LOG_SUCCESS)

    _ui_log(env, f"lift {cube_name} +{LIFT_HEIGHT}m (before)")
    move_relative_pose(
        env,
        position=[0.0, 0.0, LIFT_HEIGHT],
        planner="plan",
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
        contact_kwargs={"approach_step_size": 0.0015},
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
    move_relative_pose(env, position=[0.0, 0.0, LIFT_HEIGHT], planner="plan")
    _ui_log(env, "retreat (done)", color=LOG_SUCCESS)

    _ui_log(env, f"stack end: {cube_name} on {target_name}", color=LOG_SUCCESS)


env = UnisisBaseEnv(
    BaseEnvConfig(
        device=Device.CPU,
        genesis_precision="32",
        show_viewer=False,
        enable_unity_sync=True,
    )
)

try:
    env.load_scene_from_yaml(
        "benchmarks/tactile_benchmark_mini/bundles/lab3/franka_0_cube.yaml"
    )
    _send_ui_log_when_ready(env, "Demo started")
    telemetry_ui = RobotTelemetryUiLogger(
        env.sim,
        env.robot_adapters_by_name,
        enabled=env.config.enable_unity_sync,
    )
    telemetry_ui.wait_until_unity_ready()
    telemetry_ui.publish_schema()
    telemetry_ui.install_step_hook()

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

    while True:
        env.step()
finally:
    env.close()
