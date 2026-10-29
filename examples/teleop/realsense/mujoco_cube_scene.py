"""Build a MuJoCo Franka cube-grasp scene for RealSense teleop.

Generates a tempfile MJCF from the complete Panda asset resolved by the ``franka`` preset
with absolute include/meshdir paths and freejoint grasp cubes (ego2robot-style).
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from unisis.utils import resolve_asset_path_preset

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def build_mujoco_cube_scene(
    source_xml: Path | None = None,
    *,
    output_path: Path | None = None,
) -> Path:
    """Return a generated MJCF path with Panda + freejoint grasp cubes.

    Absolute ``include`` / ``meshdir`` so MuJoCo can load from a tempfile.
    """
    source_xml = (
        source_xml or Path(resolve_asset_path_preset("franka")).with_name("scene.xml")
    ).resolve()
    if not source_xml.is_file():
        raise FileNotFoundError(f"Panda scene MJCF missing: {source_xml}")
    output = output_path or (
        Path(tempfile.gettempdir()) / "unisis_realsense_mujoco_cube_scene.xml"
    )
    tree = ET.parse(source_xml)
    root = tree.getroot()
    includes = list(root.findall("include"))
    panda_xml = (source_xml.parent / "panda.xml").resolve()
    for include in includes:
        include.set("file", str(panda_xml))
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(len(includes), compiler)
    compiler.set("meshdir", str((source_xml.parent / "assets").resolve()))
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    materials = {
        "cube_red": "0.88 0.08 0.08 1",
        "cube_green": "0.08 0.72 0.20 1",
        "cube_yellow": "0.95 0.78 0.05 1",
        "cube_purple": "0.52 0.18 0.82 1",
        "cube_cyan": "0.03 0.75 0.82 1",
        "live_blue": "0.05 0.35 0.9 1",
        "live_yellow": "0.95 0.65 0.03 1",
    }
    for name, rgba in materials.items():
        ET.SubElement(
            asset,
            "material",
            {"name": name, "rgba": rgba, "roughness": "0.65"},
        )
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    def rigid_cube(
        name: str,
        xy: tuple[float, float],
        half_side: float,
        half_height: float,
        material: str,
    ) -> None:
        body = ET.SubElement(
            worldbody,
            "body",
            {"name": name, "pos": f"{xy[0]} {xy[1]} {half_height + 0.0001}"},
        )
        ET.SubElement(body, "freejoint", {"name": f"{name}_free"})
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_geom",
                "type": "box",
                "size": f"{half_side} {half_side} {half_height}",
                "material": material,
                "density": "500",
                "friction": "1.4 0.08 0.002",
                "contype": "1",
                "conaffinity": "1",
            },
        )

    def movable(
        name: str,
        pos: tuple[float, float, float],
        geom: dict[str, str],
        material: str,
    ) -> None:
        body = ET.SubElement(
            worldbody,
            "body",
            {"name": name, "pos": " ".join(map(str, pos))},
        )
        ET.SubElement(body, "freejoint", {"name": f"{name}_free"})
        values = {
            "name": f"{name}_geom",
            "material": material,
            "density": "650",
            "contype": "1",
            "conaffinity": "1",
        }
        values.update(geom)
        ET.SubElement(body, "geom", values)

    # A few large graspables near the default Menagerie reach.
    movable(
        "grasp_cube",
        (0.55, 0.0, 0.045),
        {"type": "box", "size": "0.045 0.045 0.045"},
        "cube_red",
    )
    movable(
        "grasp_ball",
        (0.55, 0.14, 0.045),
        {"type": "sphere", "size": "0.045"},
        "live_blue",
    )
    movable(
        "grasp_cylinder",
        (0.55, -0.14, 0.055),
        {"type": "cylinder", "size": "0.04 0.055"},
        "live_yellow",
    )
    for name, xy, material in (
        ("grasp_cube_red", (0.62, 0.10), "cube_red"),
        ("grasp_cube_green", (0.64, -0.18), "cube_green"),
        ("grasp_cube_yellow", (0.70, 0.14), "cube_yellow"),
        ("grasp_cube_purple", (0.72, -0.20), "cube_purple"),
        ("grasp_cube_cyan", (0.68, 0.0), "cube_cyan"),
    ):
        rigid_cube(name, xy, 0.025, 0.025, material)

    tree.write(output, encoding="utf-8", xml_declaration=True)
    return Path(output)
