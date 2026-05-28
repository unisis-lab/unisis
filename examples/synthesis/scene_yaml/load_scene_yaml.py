from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview a synthesis scene YAML.")
    parser.add_argument(
        "--scene-yaml",
        required=True,
        type=str,
        help="Path to the scene YAML file to load.",
    )
    args = parser.parse_args()

    scene_yaml_path = Path(args.scene_yaml).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            auto_add_ground=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
