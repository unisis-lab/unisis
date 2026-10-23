"""Backend asset readers remain usable without initializing a physics engine."""

from unisis.engine.data.collectors.mesh_newton import _read_obj_mesh
from unisis.engine.mjcf_links import get_link_names_from_mjcf


def test_obj_reader_scales_and_triangulates_negative_indices(tmp_path):
    mesh = tmp_path / "quad.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4/1 -3/2 -2/3 -1/4\n")
    vertices, faces = _read_obj_mesh(str(mesh), (2.0, 3.0, 1.0))
    assert vertices == [0, 0, 0, 2, 0, 0, 2, 3, 0, 0, 3, 0]
    assert faces == [0, 1, 2, 0, 2, 3]


def test_mjcf_link_discovery_includes_nested_bodies(tmp_path):
    child = tmp_path / "arm.xml"
    child.write_text('<body name="arm"><body name="hand tip"/></body>')
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco><worldbody><body name="root"><include file="arm.xml"/></body></worldbody></mujoco>'
    )
    assert get_link_names_from_mjcf(str(scene)) == (
        "base_link",
        ["root", "arm", "hand_tip"],
    )
