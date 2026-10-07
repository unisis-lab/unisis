"""Render real GLB materials through the public Newton scene-camera API."""

import numpy as np
import pytest

from unisis import Unisis
from unisis.engine.config import Device

pytest.importorskip("newton")


@pytest.fixture
def material_glb(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    scene = trimesh.Scene()
    for x, color in [(-0.8, [240, 20, 20, 255]), (0.8, [20, 240, 20, 255])]:
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=color, roughnessFactor=1.0, metallicFactor=0.0
            )
        )
        transform = np.eye(4)
        transform[0, 3] = x
        scene.add_geometry(mesh, transform=transform)
    path = tmp_path / "two_materials.glb"
    scene.export(path)
    return path


def render_mesh(path, monkeypatch, **overrides):
    pytest.importorskip("newton")
    monkeypatch.setenv("UNISIS_DISABLE_UNITY", "1")
    simulation = Unisis(backend="newton", device=Device.CPU, service=None)
    try:
        simulation.initialize()
        simulation.add_entity(
            {"id": "mesh", "type": "mesh", "file": str(path), **overrides}
        )
        simulation.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            newton_solver="xpbd",
        )
        camera = simulation.add_scene_camera(
            {
                "pos": [0, -4, 0],
                "lookat": [0, 0, 0],
                "res": [160, 96],
                "output": ["rgb", "depth"],
            }
        )
        simulation.build_scene()
        return simulation, simulation.get_sensor_output(camera)
    except BaseException:
        simulation.close_scene()
        raise


def test_multimaterial_glb_renders_authored_colors(material_glb, monkeypatch):
    from newton._src.utils.mesh import load_meshes_from_file

    expected = load_meshes_from_file(str(material_glb), maxhullvert=64)
    simulation, frame = render_mesh(material_glb, monkeypatch)
    try:
        model = simulation._scene_manager.get_scene().model
        # Material repair must retain the importer's collision topology and body.
        meshes = [shape for shape in model.shape_source if shape is not None]
        assert len(meshes) == len(expected) == 1
        assert model.body_count == 1
        assert model.shape_body.numpy()[0] == 0
        np.testing.assert_array_equal(meshes[0].indices, expected[0].indices)
        np.testing.assert_array_equal(meshes[0].vertices, expected[0].vertices)
        np.testing.assert_allclose(model.shape_color.numpy()[0], [1, 1, 1])
        red = frame["rgb"][44:52, 57:65].mean(axis=(0, 1))
        green = frame["rgb"][44:52, 95:103].mean(axis=(0, 1))
        assert red[0] > 3 * max(red[1:])
        assert green[1] > 3 * max(green[0], green[2])
        # Equal authored intensities under the same lighting must stay equal;
        # merely checking each dominant channel misses palette tinting.
        assert red[0] == pytest.approx(green[1], abs=3)
    finally:
        simulation.close_scene()


def test_explicit_mesh_color_overrides_imported_materials(material_glb, monkeypatch):
    simulation, frame = render_mesh(
        material_glb, monkeypatch, surface_color=[0.1, 0.1, 0.9]
    )
    try:
        for columns in [slice(57, 65), slice(95, 103)]:
            color = frame["rgb"][44:52, columns].mean(axis=(0, 1))
            assert color[2] > 3 * max(color[:2])
    finally:
        simulation.close_scene()


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("factor", [None, [40, 220, 60, 255]])
def test_textured_glb_preserves_base_factor(tmp_path, monkeypatch, factor, mode):
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image

    mesh = trimesh.creation.box()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.full((len(mesh.vertices), 2), 0.5),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new(mode, (4, 4), (255, 255, 255, 173)[: len(mode)]),
            baseColorFactor=factor,
        ),
    )
    path = tmp_path / "textured.glb"
    mesh.export(path)
    simulation, frame = render_mesh(path, monkeypatch)
    try:
        expected = np.ones(3) if factor is None else np.asarray(factor[:3]) / 255
        model = simulation._scene_manager.get_scene().model
        np.testing.assert_allclose(model.shape_color.numpy()[0], expected)
        source = model.shape_source[0]
        assert source.texture.shape == (4, 4, 4)
        np.testing.assert_array_equal(source.texture[..., :3], 255)
        np.testing.assert_array_equal(
            source.texture[..., 3], 255 if mode == "RGB" else 173
        )
        pixel = frame["rgb"][48, 80].astype(float)
        assert pixel.max() > 30
        if factor is None:
            assert np.ptp(pixel) < 0.1 * pixel.max()  # Slightly blue ambient light.
        else:
            assert pixel[1] > 3 * max(pixel[0], pixel[2])
    finally:
        simulation.close_scene()
