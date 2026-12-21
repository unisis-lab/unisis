import argparse
from pathlib import Path

import numpy as np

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
from unisis.synthesis.engines.grasp.geometry import (
    invert_transform,
    make_transform,
    to_numpy,
)
from unisis.synthesis.engines.placement.site_engine import _load_mjcf_sites
from unisis.synthesis.env.robot_telemetry_ui import install_unity_robot_telemetry

ALPHABET_SOUP_NAME = "alphabet_soup_1"
BASKET_NAME = "basket_1"
BASKET_CONTAIN_REGION = "contain_region"

DEFAULT_SCENE_YAML = "franka_0_alphabet_soup_basket.yaml"

ALPHABET_SOUP_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.03,
                "closing_axis": "world_x",
            },
        }
    },
}

BASKET_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "approach_axis": "-z",
    "clearance": 0.005,
    "bottom_clearance": 0.15,
    "settle_steps": 80,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lab Franka alphabet soup basket task."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "--scene-yaml",
        default=DEFAULT_SCENE_YAML,
        help="Scene YAML under examples/lab, or a full path.",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show Genesis viewer (Unisis physics backend window).",
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    path = Path(scene_yaml).expanduser()
    if path.is_file():
        return path.resolve()

    repo_root = Path(__file__).resolve().parents[3]
    if len(path.parts) == 1:
        lab_path = (repo_root / "examples" / "lab" / path.name).resolve()
        if lab_path.is_file():
            return lab_path

    resolved = path.resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"Scene YAML not found: {scene_yaml!r} (tried examples/lab and {resolved})"
    )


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


def put_alphabet_soup_in_basket(env: UnisisBaseEnv) -> None:
    grasp_object(env, ALPHABET_SOUP_NAME, grasp_kwargs=ALPHABET_SOUP_GRASP_KWARGS)
    close_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.2))
    put_into_region(
        env,
        grasped_object_name=ALPHABET_SOUP_NAME,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=BASKET_PLACEMENT_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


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
        scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)
        print(scene_yaml_path)
        if args.port is not None:
            print(f"Unity sync port: {args.port}")
        env.load_scene_from_yaml(scene_yaml_path)
        install_unity_robot_telemetry(env, log_prefix="alphabet_soup")

        while True:
            open_gripper(env)
            env.step(200)
            put_alphabet_soup_in_basket(env)
            env.step(1000)
            env.sim.reset_scene()
    finally:
        env.close()
