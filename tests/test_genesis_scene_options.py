"""Exercise configuration translation through real Genesis scene creation."""

import pytest

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device
from unisis.synthesis.utils.base_env import BaseEnvConfig, UnisisBaseEnv


@pytest.fixture(scope="module", autouse=True)
def initialize_genesis():
    gs = pytest.importorskip("genesis")
    if not gs._initialized:
        gs.init(backend=gs.cpu, logging_level="warning")


@pytest.mark.parametrize("fps", [60, 37])
def test_public_scene_preserves_camera_options(fps):
    simulation = Unisis(backend="genesis", device=Device.CPU, service=None)
    simulation.initialize()
    camera = CameraConfig(
        max_FPS=fps,
        camera_pos=(2.0, -4.0, 3.0),
        camera_lookat=(0.0, 0.0, 1.0),
        camera_fov=55.0,
        res=(160, 120),
    )
    try:
        scene = simulation.create_scene(
            auto_build=False,
            camera=camera,
            show_viewer=False,
            enable_unity_sync=False,
        )
        options = scene.options.viewer
        assert options.refresh_rate == fps
        assert options.camera_pos == camera.camera_pos
        assert options.camera_lookat == camera.camera_lookat
        assert options.camera_fov == camera.camera_fov
        assert options.res == camera.res
    finally:
        simulation.close_scene()


def test_base_env_creates_scene_with_configured_frame_rate():
    env = UnisisBaseEnv(
        BaseEnvConfig(
            backend="genesis",
            device=Device.CPU,
            enable_unity_sync=False,
            show_viewer=False,
            max_fps=29,
        )
    )
    try:
        env.create_scene(auto_build=False)
        assert env.sim.get_scene().options.viewer.refresh_rate == 29
    finally:
        env.sim.close_scene()


def test_native_viewer_options_pass_through_without_camera_config():
    import genesis as gs

    simulation = Unisis(backend="genesis", device=Device.CPU, service=None)
    simulation.initialize()
    try:
        scene = simulation.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(refresh_rate=23),
            show_viewer=False,
            enable_unity_sync=False,
        )
        assert scene.options.viewer.refresh_rate == 23
    finally:
        simulation.close_scene()
