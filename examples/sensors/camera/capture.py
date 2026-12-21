"""Capture one or three synchronized scene-camera views of falling cubes."""

import argparse
from pathlib import Path

import numpy as np

VIEWS = {
    "front": (0.8, -0.8, 0.6),
    "side": (0.8, 0.8, 0.6),
    "top": (0.01, 0.0, 1.2),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", choices=("single", "multi"), default="single")
    parser.add_argument("-b", "--backend", choices=("g", "m", "n"), default="g")
    parser.add_argument("--newton-solver", choices=("auto", "xpbd", "mujoco", "steel"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("outputs/cameras"))
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--source", choices=("physics", "unity"), default="physics")
    parser.add_argument(
        "--client",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable UnisisRender synchronization",
    )
    args = parser.parse_args()
    if args.source == "unity" and not args.client:
        parser.error("--source unity requires --client and a connected UnisisRender")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.newton_solver is not None and args.backend != "n":
        parser.error("--newton-solver requires --backend n")
    scene_kwargs = {"newton_solver": args.newton_solver} if args.newton_solver else {}

    from unisis import Unisis
    from unisis.engine.config import Device, FrameSource, SimOptionsConfig, load_default

    sim = Unisis(
        backend={"g": "genesis", "m": "mujoco", "n": "newton"}[args.backend],
        device=Device.GPU if args.gpu else Device.CPU,
        service=load_default()["service"] if args.client else None,
    )
    sim.initialize()
    sim.start_sync()
    frames = {}
    try:
        sim.add_entity({"type": "plane"})
        for i, color in enumerate(((0.9, 0.2, 0.2), (0.2, 0.8, 0.3))):
            sim.add_entity(
                {
                    "type": "box",
                    "size": (0.1, 0.1, 0.1),
                    "position": [-0.09 + 0.18 * i, 0, 0.1 + i * 0.2],
                    "surface_color": color,
                }
            )
        sim.create_scene(
            auto_build=False,
            show_viewer=args.vis,
            enable_unity_sync=args.client,
            sim_options=SimOptionsConfig(dt=0.01),
            add_default_ground=False,
            **scene_kwargs,
        )
        names = ("front",) if args.views == "single" else tuple(VIEWS)
        cameras = {
            name: sim.add_scene_camera(
                {
                    "pos": VIEWS[name],
                    "lookat": (0, 0, 0.1),
                    "res": (1280, 960),
                    "fov": 42,
                    "GUI": False,
                    "output": ("rgb",),
                }
            )
            for name in names
        }
        sim.build_scene()
        for _ in range(args.steps):
            sim.step()
        # Read all cameras without stepping: every image represents the same state.
        for name, camera in cameras.items():
            rgb = np.asarray(
                sim.get_sensor_output(
                    camera, source=FrameSource(args.source), timeout_s=30
                )["rgb"]
            )
            if rgb.shape != (960, 1280, 3) or not np.isfinite(rgb).all():
                raise RuntimeError(f"Invalid {name} frame: {rgb.shape}")
            if rgb.dtype != np.uint8:
                rgb = (rgb.clip(0, 1) * 255).astype(np.uint8)
            if rgb.max() == rgb.min():
                raise RuntimeError(f"Camera {name} produced a uniform image")
            frames[name] = rgb
    finally:
        sim.stop_sync()
        sim.close_scene()
    from PIL import Image

    args.output.mkdir(parents=True, exist_ok=True)
    for name, rgb in frames.items():
        path = args.output / f"{name}.png"
        Image.fromarray(rgb).save(path)
        print(f"Saved {path} at simulation time {args.steps * 0.01:.2f}s")


if __name__ == "__main__":
    main()
