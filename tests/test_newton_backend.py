"""Exercise Newton's XPBD and MuJoCo paths with the installed dependencies."""

from __future__ import annotations

import numpy as np
import pytest

from unisis import Unisis
from unisis.engine.config import Device


@pytest.mark.parametrize("entity_type", ["box", "mjcf"])
def test_newton_build_step_reset(entity_type, tmp_path, monkeypatch):
    pytest.importorskip("newton")
    if entity_type == "mjcf":
        pytest.importorskip("mujoco")
        pytest.importorskip("mujoco_warp")
    monkeypatch.setenv("UNISIS_DISABLE_UNITY", "1")
    config = {
        "id": "falling_box",
        "type": entity_type,
        "position": [0.0, 0.0, 1.0],
    }
    if entity_type == "mjcf":
        model_path = tmp_path / "free_box.xml"
        model_path.write_text(
            '<mujoco><worldbody><body name="box"><freejoint/>'
            '<geom type="box" size="0.05 0.05 0.05" mass="1"/>'
            "</body></worldbody></mujoco>",
            encoding="utf-8",
        )
        config["file"] = str(model_path)
    else:
        config["size"] = [0.1, 0.1, 0.1]

    sim = Unisis(backend="newton", device=Device.CPU, service=None)
    sim.initialize()
    entity = sim.add_entity(config)
    sim.create_scene(
        auto_build=False,
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
    )
    try:
        camera = sim.add_scene_camera(
            {
                "pos": [0, -1, 1],
                "lookat": [0, 0, 1],
                "res": [32, 24],
                "output": ["rgb", "depth"],
            }
        )
        sim.build_scene(sync_entity_pose=True)
        initial_frame = sim.get_sensor_output(camera)
        assert initial_frame["depth"][12, 16] == pytest.approx(0.95, abs=1e-5)
        initial_position = np.asarray(entity.position).copy()
        # Move far enough to cross a pixel boundary in the low-resolution image.
        for _ in range(60):
            sim.step()
        entity.update_from_backend()
        assert np.isfinite(entity.position).all()
        assert entity.position[2] < initial_position[2]
        moved_frame = sim.get_sensor_output(camera)
        assert not np.array_equal(moved_frame["depth"], initial_frame["depth"])

        sim.reset_scene()
        entity.update_from_backend()
        np.testing.assert_allclose(entity.position, initial_position, atol=1e-5)
        np.testing.assert_allclose(
            sim.get_sensor_output(camera)["depth"], initial_frame["depth"], atol=1e-5
        )
    finally:
        sim.close_scene()
