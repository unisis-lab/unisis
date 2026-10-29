from pathlib import Path

from examples.synthesis.demo.load_demo_scene_yaml import (
    parse_args,
    resolve_scene_yaml_path,
    resolve_stack_steps,
    stack_object_on_target,
)
from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    is_on_top_of,
    move_relative_pose,
    open_gripper,
)
from unisis.synthesis.utils.robot_telemetry_ui import install_unity_robot_telemetry

FAILED_VIDEO_DIR = Path("output") / "failed_stack_videos"
SUCCESS_DISCARD_VIDEO = FAILED_VIDEO_DIR / ".success_discard.mp4"


def check_stack(env: UnisisBaseEnv) -> bool:
    results = [
        (object_name, target_name, is_on_top_of(env, object_name, target_name))
        for object_name, target_name in resolve_stack_steps(env)
    ]
    for object_name, target_name, is_stacked in results:
        print(f"[stack-check] {object_name} on {target_name}: {is_stacked}")
    success = all(is_stacked for _, _, is_stacked in results)
    print(f"[stack-check] success: {success}")
    return success


def stop_episode_recording(
    env: UnisisBaseEnv,
    *,
    scene_yaml: str,
    run_count: int,
    episode_success: bool,
) -> None:
    if episode_success:
        env.stop_recording(SUCCESS_DISCARD_VIDEO)
        if SUCCESS_DISCARD_VIDEO.exists():
            SUCCESS_DISCARD_VIDEO.unlink()
        return

    scene_name = Path(scene_yaml).stem
    output_file = FAILED_VIDEO_DIR / f"{scene_name}_failed_run_{run_count:04d}.mp4"
    env.stop_recording(output_file)
    print(f"[recording] saved failed episode video: {output_file}")


if __name__ == "__main__":
    args = parse_args()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
        )
    )

    try:
        scene_yaml = args.scene_yaml
        print(scene_yaml)
        env.load_scene_from_yaml(
            resolve_scene_yaml_path(scene_yaml), create_recording_camera=True
        )
        install_unity_robot_telemetry(env, log_prefix="load_demo_test")
        run_count = 0
        success_count = 0
        while True:  # run multiple episodes in the same scene
            run_count += 1
            episode_success = True
            print(f"[episode] start: {run_count}")

            env.start_recording()
            open_gripper(env)
            move_relative_pose(
                env,
                position=[0.0, 0.0, 0.05],
                planner="cartesian_push",
            )
            for object_name, target_name in resolve_stack_steps(env):
                stack_object_on_target(
                    env,
                    object_name,
                    target_name,
                )
                is_stacked = is_on_top_of(env, object_name, target_name)
                print(f"[stack-check] {object_name} on {target_name}: {is_stacked}")
                if not is_stacked:
                    episode_success = False
                    print(
                        f"[episode] failed after {object_name} -> {target_name}; resetting scene."
                    )
                    break

            if episode_success:
                env.step(1000)
                episode_success = check_stack(env)
                if episode_success:
                    success_count += 1
                else:
                    print("[episode] final stack check failed; resetting scene.")

            success_rate = success_count / run_count if run_count else 0.0
            print(
                f"[stats] runs={run_count}, successes={success_count}, success_rate={success_rate:.2%}"
            )

            stop_episode_recording(
                env,
                scene_yaml=scene_yaml,
                run_count=run_count,
                episode_success=episode_success,
            )
            env.sim.reset_scene()
    finally:
        env.close()
