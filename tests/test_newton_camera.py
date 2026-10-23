"""Exercise headless Newton cameras through the public Unisis API."""

from types import SimpleNamespace

import numpy as np
import pytest

from unisis import Unisis
from unisis.engine.config import Device
from unisis.engine.newton_camera import NewtonSceneCamera


@pytest.fixture
def sim(monkeypatch):
    pytest.importorskip("newton")
    monkeypatch.setenv("UNISIS_DISABLE_UNITY", "1")
    simulation = Unisis(backend="newton", device=Device.CPU, service=None)
    simulation.initialize()
    simulation.add_entity(
        {"id": "box", "type": "box", "size": [1, 1, 1], "position": [0, 0, 1]}
    )
    simulation.create_scene(
        auto_build=False,
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
    )
    try:
        yield simulation
    finally:
        simulation.close_scene()


def camera_config(**overrides):
    return {
        "pos": [0, -3, 1],
        "lookat": [0, 0, 1],
        "res": [48, 32],
        "output": ["rgb", "depth"],
        **overrides,
    }


def test_frames_follow_step_and_reset(sim):
    camera = sim.add_scene_camera(camera_config())
    rgb_camera = sim.add_scene_camera(camera_config(res=[24, 16], output=["rgb"]))
    with pytest.raises(RuntimeError, match="must be built"):
        sim.get_sensor_output(camera)
    sim.build_scene()
    initial = sim.get_sensor_output(camera)
    assert initial["rgb"].shape == (32, 48, 3)
    assert initial["rgb"].dtype == np.uint8
    assert np.ptp(initial["rgb"]) > 0
    assert initial["depth"].shape == (32, 48)
    assert initial["depth"].dtype == np.float32
    assert np.isfinite(initial["depth"]).all()
    # Front face lies at y=-0.5: axial depth is 2.5 m, including off-axis pixels.
    np.testing.assert_allclose(initial["depth"][14:18, 22:26], 2.5, atol=1e-5)
    rgb = sim.get_sensor_output(rgb_camera)
    assert rgb["rgb"].shape == (16, 24, 3)
    assert rgb["depth"] is None
    saved = initial["rgb"].copy()
    for _ in range(30):
        sim.step()
    moved = sim.get_sensor_output(camera)
    assert not np.array_equal(moved["depth"], initial["depth"])
    assert not np.array_equal(moved["rgb"], initial["rgb"])
    np.testing.assert_array_equal(initial["rgb"], saved)
    sim.reset_scene()
    reset = sim.get_sensor_output(camera)
    np.testing.assert_allclose(reset["depth"], initial["depth"], atol=1e-5)
    np.testing.assert_array_equal(reset["rgb"], initial["rgb"])
    sim.close_scene()
    with pytest.raises(KeyError, match="Unknown sensor handle"):
        sim.get_sensor_output(camera)


def test_clip_planes_and_camera_orientation(sim):
    far_camera = sim.add_scene_camera(camera_config(far=2.0))
    # Beyond the box's back face, center rays see only the background.
    near_camera = sim.add_scene_camera(camera_config(near=3.6))
    reverse = sim.add_scene_camera(camera_config(lookat=[0, -4, 1]))
    rolled = sim.add_scene_camera(camera_config(up=[0, 0, -1]))
    normal = sim.add_scene_camera(camera_config())
    sim.build_scene()
    for handle, far in [(far_camera, 2.0), (near_camera, 100.0), (reverse, 100.0)]:
        output = sim.get_sensor_output(handle)
        # The pixel just above the horizon cannot hit the default ground plane.
        assert output["depth"][15, 24] == far
        np.testing.assert_array_equal(output["rgb"][15, 24], [0, 0, 0])
    normal_depth = sim.get_sensor_output(normal)["depth"]
    rolled_depth = sim.get_sensor_output(rolled)["depth"]
    # Single-precision rotation error is amplified for ground rays near the horizon.
    np.testing.assert_allclose(rolled_depth, normal_depth[::-1, ::-1], rtol=1e-5)


@pytest.mark.parametrize(
    "config",
    [
        {"res": [0, 24]},
        {"res": [12.5, 24]},
        {"fov": 180},
        {"fov": float("nan")},
        {"near": 0},
        {"near": 2, "far": 1},
        {"far": float("inf")},
        {"pos": [0, 0, 0], "lookat": [0, 0, 0]},
        {"up": [0, 0, 0]},
        {"pos": [float("nan"), 0, 0]},
        {"lookat": [1, 2]},
    ],
)
def test_invalid_camera_config(config):
    with pytest.raises(ValueError, match="Newton camera"):
        NewtonSceneCamera(SimpleNamespace(), config)


def test_preview_channels_and_cleanup(monkeypatch):
    import cv2

    shown = {}
    closed = []
    monkeypatch.setattr(cv2, "currentUIFramework", lambda: "TEST")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(
        cv2, "imshow", lambda title, frame: shown.update({title: frame})
    )
    monkeypatch.setattr(cv2, "waitKey", lambda _: -1)
    monkeypatch.setattr(cv2, "destroyWindow", closed.append)
    camera = NewtonSceneCamera(SimpleNamespace(), {"GUI": True, "debug": True})
    rgb = np.array([[[255, 0, 20], [0, 30, 255]]], dtype=np.uint8)
    depth = np.array([[1.0, 5.0]], dtype=np.float32)
    camera._show_preview(rgb, depth)
    rgb_title = next(title for title in shown if title.endswith("[RGB]"))
    depth_title = next(title for title in shown if title.endswith("[DEPTH]"))
    assert "(debug)" in rgb_title
    np.testing.assert_array_equal(shown[rgb_title], rgb[..., ::-1])
    assert shown[depth_title][0, 0] > shown[depth_title][0, 1]
    camera.close()
    assert set(closed) == set(shown)
    camera.close()
    assert len(closed) == 2


def test_gui_without_display_preserves_frames(sim, monkeypatch):
    import cv2

    monkeypatch.setattr(cv2, "currentUIFramework", lambda: "")
    camera = sim.add_scene_camera(camera_config(GUI=True))
    sim.build_scene()
    with pytest.warns(UserWarning, match="no display"):
        frame = sim.get_sensor_output(camera)
    assert frame["rgb"].shape == (32, 48, 3)
    assert frame["depth"][16, 24] == pytest.approx(2.5)
    # Subsequent reads continue normally after the single warning.
    sim.get_sensor_output(camera)


def test_near_clipped_foreground_does_not_hide_box(sim):
    sim.close_scene(sync_state=False)
    sim.add_entity(
        {
            "id": "foreground",
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "position": [0, -2.7, 1],
        }
    )
    sim.create_scene(auto_build=False, show_viewer=False, enable_unity_sync=False)
    unclipped = sim.add_scene_camera(camera_config())
    clipped = sim.add_scene_camera(camera_config(near=1.0))
    sim.build_scene()
    assert sim.get_sensor_output(unclipped)["depth"][16, 24] == pytest.approx(0.25)
    assert sim.get_sensor_output(clipped)["depth"][16, 24] == pytest.approx(2.5)
