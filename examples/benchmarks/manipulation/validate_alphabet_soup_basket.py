from __future__ import annotations

from pathlib import Path

import numpy as np

from examples.synthesis.demo.franka_alphabet_soup_basket_demo import (
    ALPHABET_SOUP_NAME,
    BASKET_CONTAIN_REGION,
    BASKET_NAME,
    apply_unity_port,
    parse_args,
    put_alphabet_soup_in_basket,
    resolve_scene_yaml_path,
)
from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv, open_gripper
from unisis.synthesis.utils.engines.grasp.geometry import (
    invert_transform,
    make_transform,
    to_numpy,
)
from unisis.synthesis.utils.engines.placement.site_engine import _load_mjcf_sites
from unisis.synthesis.utils.robot_telemetry_ui import install_unity_robot_telemetry

FAILED_VIDEO_DIR = Path("output") / "failed_alphabet_soup_basket_videos"
SUCCESS_VIDEO = Path("output") / "franka_alphabet_soup_basket_success.mp4"


def check_alphabet_soup_in_basket(env: UnisisBaseEnv) -> bool:
    soup_entity = env.require_entity(ALPHABET_SOUP_NAME)
    basket_entity = env.require_entity(BASKET_NAME)
    sites = _load_mjcf_sites(basket_entity)
    site = sites.get(BASKET_CONTAIN_REGION)
    if site is None:
        raise KeyError(
            f"Basket site {BASKET_CONTAIN_REGION!r} was not found on {BASKET_NAME!r}."
        )

    half_size = site["half_size"]
    if half_size is None:
        raise ValueError(f"Basket site {BASKET_CONTAIN_REGION!r} has no size.")

    soup_pos, _ = soup_entity.get_pose()
    basket_pos, basket_quat = basket_entity.get_pose()
    region_tf = make_transform(basket_pos, basket_quat) @ site["transform"]
    soup_pos_h = np.append(to_numpy(soup_pos).reshape(3), 1.0)
    soup_local = (invert_transform(region_tf) @ soup_pos_h)[:3]

    tolerance = np.array([0.02, 0.02, 0.08], dtype=np.float64)
    inside = bool(np.all(np.abs(soup_local) <= to_numpy(half_size) + tolerance))
    print(
        "[basket-check] "
        f"{ALPHABET_SOUP_NAME} local_pos={np.round(soup_local, 4).tolist()} "
        f"half_size={np.round(half_size, 4).tolist()} inside={inside}"
    )
    return inside


def stop_episode_recording(
    env: UnisisBaseEnv,
    *,
    run_count: int,
    episode_success: bool,
) -> None:
    if episode_success:
        SUCCESS_VIDEO.parent.mkdir(parents=True, exist_ok=True)
        if SUCCESS_VIDEO.exists():
            SUCCESS_VIDEO.unlink()
        env.stop_recording(SUCCESS_VIDEO)
        print(f"[recording] saved latest successful episode video: {SUCCESS_VIDEO}")
        return

    FAILED_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    output_file = (
        FAILED_VIDEO_DIR / f"alphabet_soup_basket_failed_run_{run_count:04d}.mp4"
    )
    env.stop_recording(output_file)
    print(f"[recording] saved failed episode video: {output_file}")


def main() -> None:
    args = parse_args()
    scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)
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
        print(scene_yaml_path)
        if args.port is not None:
            print(f"Unity sync port: {args.port}")
        env.load_scene_from_yaml(scene_yaml_path)
        install_unity_robot_telemetry(env, log_prefix="alphabet_soup_test")

        run_count = 0
        success_count = 0
        while True:
            run_count += 1
            episode_success = False
            print(f"[episode] start: {run_count}")
            env.start_recording()

            open_gripper(env)
            env.step(200)
            put_alphabet_soup_in_basket(env)
            env.step(1000)
            episode_success = check_alphabet_soup_in_basket(env)

            if episode_success:
                success_count += 1
            success_rate = success_count / run_count
            print(
                f"[stats] runs={run_count}, successes={success_count}, "
                f"success_rate={success_rate:.2%}"
            )

            stop_episode_recording(
                env,
                run_count=run_count,
                episode_success=episode_success,
            )
            env.sim.reset_scene()
    finally:
        env.close()


if __name__ == "__main__":
    main()
