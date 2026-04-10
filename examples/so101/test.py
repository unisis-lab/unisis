import os

import genesis as gs

_has_display = bool(os.environ.get("DISPLAY", ""))

_assets_root = os.path.abspath(
    os.path.join(os.getcwd(), "assets", "SO101", "so101_new_calib.xml")
)
if not os.path.exists(_assets_root):
    _assets_root = "/mnt/ssd/assets/SO101/so101_new_calib.xml"

if not os.path.exists(_assets_root):
    raise FileNotFoundError(f"SO101 MJCF not found: {_assets_root}")

print(f"assets_root: {_assets_root}")

gs.init(backend=gs.gpu)

scene = gs.Scene(
    sim_options=gs.options.SimOptions(
        dt=1e-2,
        substeps=33,
    ),
    mpm_options=gs.options.MPMOptions(
        lower_bound=(-1.5, -1.5, -0.5),
        upper_bound=(1.5, 1.5, 1.5),
    ),
    rigid_options=gs.options.RigidOptions(
        box_box_detection=True,
    ),
    vis_options=gs.options.VisOptions(
        visualize_mpm_boundary=True,
    ),
    viewer_options=gs.options.ViewerOptions(
        camera_pos=(1, 1, 1),
        camera_lookat=(0.0, 0.0, 0.0),
        camera_fov=30,
        max_FPS=30,
    ),
    show_viewer=_has_display,
)

cam = scene.add_camera(
    res=(1280, 960), pos=(1, 1, 1), lookat=(0.0, 0.0, 0.0), fov=30, GUI=False
)


plane = scene.add_entity(
    gs.morphs.Plane(),
)

so101 = scene.add_entity(
    gs.morphs.MJCF(
        file=_assets_root,
        pos=(0.0, 0.0, 0.0),
        euler=(0, 0, 0),
    ),
)

sponge = scene.add_entity(
    material=gs.materials.MPM.Elastic(),
    morph=gs.morphs.Box(
        size=(0.04, 0.04, 0.04),
        pos=(0.15, 0.15, 0.1),
        euler=(0, 0, 0),
    ),
    surface=gs.surfaces.Default(
        color=(1.0, 0.4, 0.4),
        vis_mode="visual",
    ),
)


scene.build()

cam.start_recording()

try:
    while True:
        cam.render()
        scene.step()
except Exception as e:
    print(f"Error: {e}")
finally:
    cam.stop_recording("./outputs/so101.mp4")
