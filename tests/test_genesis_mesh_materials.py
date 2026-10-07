"""Regression coverage for imported mesh materials at the Genesis adapter boundary."""

from types import SimpleNamespace

import numpy as np
import pytest

from unisis.engine.genesis_engine import GenesisEngine


class _RecordingScene:
    def __init__(self):
        self.calls = []

    def add_entity(self, morph=None, **kwargs):
        entity = SimpleNamespace(morph=morph, **kwargs)
        self.calls.append(entity)
        return entity


@pytest.fixture
def genesis_engine():
    gs = pytest.importorskip("genesis")
    if not gs._initialized:
        gs.init(backend=gs.cpu, logging_level="warning")
    engine = GenesisEngine()
    engine._genesis_module = gs
    return engine


@pytest.fixture
def two_material_glb(tmp_path):
    """Two touching boxes, authored as two primitives of the same GLB mesh node."""
    trimesh = pytest.importorskip("trimesh")
    gltf = pytest.importorskip("pygltflib")
    scene = trimesh.Scene()
    for index, color in enumerate(((255, 0, 0, 255), (0, 255, 0, 255))):
        box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
        box.apply_translation((index * 0.2, 0, 0))
        box.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name=f"material_{index}",
                baseColorFactor=color,
                metallicFactor=0.0,
                roughnessFactor=0.5,
            )
        )
        scene.add_geometry(box)
    path = tmp_path / "two_materials.glb"
    scene.export(path)
    asset = gltf.GLTF2().load(str(path))
    primitives = [primitive for mesh in asset.meshes for primitive in mesh.primitives]
    asset.meshes = [gltf.Mesh(primitives=primitives)]
    asset.nodes = [gltf.Node(mesh=0)]
    asset.scenes = [gltf.Scene(nodes=[0])]
    asset.scene = 0
    asset.save_binary(str(path))
    return str(path)


@pytest.mark.parametrize("fixed", [False, True])
def test_default_mesh_preserves_materials_and_one_physical_body(
    genesis_engine, two_material_glb, fixed
):
    gs = genesis_engine._genesis_module
    scene = gs.Scene(show_viewer=False)
    entity = genesis_engine.create_entity(
        scene,
        {
            "type": "mesh",
            "file": two_material_glb,
            "fixed": fixed,
            "convexify": False,
            "decimate": False,
        },
    )

    assert len(scene.entities) == 1
    assert entity.n_links == 1
    assert entity.n_dofs == (0 if fixed else 6)
    assert len(entity.geoms) == 1
    assert len(entity.vgeoms) == 2
    colors = {tuple(geom.surface.diffuse_texture.color[:3]) for geom in entity.vgeoms}
    assert colors == {(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)}


@pytest.mark.parametrize("group,merge", [(False, False), (True, False), (False, True)])
def test_explicit_mesh_grouping_settings_win(
    genesis_engine, two_material_glb, group, merge
):
    scene = _RecordingScene()
    entity = genesis_engine.create_entity(
        scene,
        {
            "type": "mesh",
            "file": two_material_glb,
            "group_by_material": group,
            "merge_submeshes_for_collision": merge,
            "fixed": True,
            "convexify": False,
            "scale": [1, 2, 3],
        },
    )
    assert len(scene.calls) == 1
    assert entity.morph.group_by_material is group
    assert entity.morph.merge_submeshes_for_collision is merge
    assert entity.morph.fixed is True
    assert entity.morph.convexify is False
    assert entity.morph.scale == (1.0, 2.0, 3.0)


def test_explicit_surface_color_overrides_embedded_materials(
    genesis_engine, two_material_glb
):
    gs = genesis_engine._genesis_module
    scene = gs.Scene(show_viewer=False)
    entity = genesis_engine.create_entity(
        scene,
        {
            "type": "mesh",
            "file": two_material_glb,
            "surface_color": [0.2, 0.3, 0.4],
            "fixed": True,
            "convexify": False,
            "decimate": False,
        },
    )
    for geom in entity.vgeoms:
        np.testing.assert_allclose(
            geom.surface.diffuse_texture.color[:3], [0.2, 0.3, 0.4]
        )
    assert len(entity.geoms) == 1


@pytest.mark.parametrize("convexify,collision_count", [(False, 1), (True, 3)])
def test_multi_node_mesh_preserves_materials_and_collision_groups(
    genesis_engine, two_material_glb, convexify, collision_count
):
    gltf = pytest.importorskip("pygltflib")
    asset = gltf.GLTF2().load(two_material_glb)
    # Three separated instances share the two authored materials. Grouping all
    # instances by material would join their collision geometry across the gaps.
    asset.nodes = [
        gltf.Node(mesh=0, translation=[index * 2.0, 0, 0]) for index in range(3)
    ]
    asset.scenes = [gltf.Scene(nodes=[0, 1, 2])]
    asset.save_binary(two_material_glb)

    gs = genesis_engine._genesis_module
    scene = gs.Scene(show_viewer=False)
    entity = genesis_engine.create_entity(
        scene,
        {
            "type": "mesh",
            "file": two_material_glb,
            "fixed": True,
            "convexify": convexify,
            "decimate": False,
        },
    )
    assert len(scene.entities) == 1
    assert entity.n_links == 1
    assert len(entity.vgeoms) == 6
    # Genesis merges non-convex collision meshes during its normal post-processing;
    # independently convex nodes retain separate hulls when convexification is on.
    assert len(entity.geoms) == collision_count
    colors = [tuple(geom.surface.diffuse_texture.color[:3]) for geom in entity.vgeoms]
    assert colors.count((1.0, 0.0, 0.0)) == 3
    assert colors.count((0.0, 1.0, 0.0)) == 3
