"""SO101 and an elastic MPM block in native Genesis.

Run: uv run python -m examples.basic.so101_soft_contact_g --cpu --frames 300
Model: assets/SO101/so101_new_calib.xml (TheRobotStudio/SO-ARM100).
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="SO101 soft-contact scene in Genesis")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("output/so101.mp4"))
    args = parser.parse_args()
    if args.frames <= 0:
        parser.error("--frames must be positive")
    model = Path(__file__).resolve().parents[2] / "assets/SO101/so101_new_calib.xml"
    if not model.is_file():
        parser.error(f"SO101 MJCF not found: {model}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    import genesis as gs

    gs.init(backend=gs.cpu if args.cpu else gs.gpu)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01, substeps=33),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-1.5, -1.5, -0.5), upper_bound=(1.5, 1.5, 1.5)
        ),
        vis_options=gs.options.VisOptions(visualize_mpm_boundary=True),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1, 1, 1),
            camera_lookat=(0.0, 0.0, 0.0),
            camera_fov=30,
            refresh_rate=30,
        ),
        show_viewer=not args.headless,
    )
    camera = scene.add_camera(
        res=(1280, 960), pos=(1, 1, 1), lookat=(0.0, 0.0, 0.0), fov=30, GUI=False
    )
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(gs.morphs.MJCF(file=str(model), pos=(0.0, 0.0, 0.0)))
    scene.add_entity(
        material=gs.materials.MPM.Elastic(),
        morph=gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=(0.15, 0.15, 0.1)),
        surface=gs.surfaces.Default(color=(1.0, 0.4, 0.4), vis_mode="visual"),
    )
    try:
        scene.build()
        camera.start_recording(save_to_filename=str(args.output), fps=100)
        try:
            for _ in range(args.frames):
                camera.render()
                scene.step()
        finally:
            camera.stop_recording()
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
