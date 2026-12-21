"""Build a MuJoCo MJCF for the RealSense PCB cylinder teleop scene.

Same layout as ``realsense_franka_pcb_cylinder.py`` (Panda + table.glb + board.glb
+ freejoint cylinders). GLBs are converted to OBJ once (trimesh) for MuJoCo.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from unisis.utils import resolve_asset_path_preset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PCB_ASSETS = PROJECT_ROOT / "assets" / "pcb" / "Board" / "assets"
MESH_CACHE = Path(tempfile.gettempdir()) / "unisis_mujoco_pcb_meshes"

# Keep in sync with realsense_franka_pcb_cylinder.py
PANDA_BASE_POS = np.array([0.0, -0.40, 0.80])
PANDA_BASE_ROT_WXYZ = (0.7071068, 0.0, 0.0, 0.7071068)
TABLE_POS = (0.0, 0.0, 0.5)
TABLE_SCALE = 1.5
BOARD_POS = (0.0, 0.05, 0.87)
CYLINDER_RHO = 2700.0
CYLINDER_FRICTION = 0.55
CYLINDER_RADIUS = 0.0265
CYLINDER_HEIGHT = 0.05
CYLINDER_Z = 0.9
CYLINDER_XY = (
    (0.40, -0.04),
    (0.40, 0.04),
    (0.40, 0.12),
    (0.40, 0.20),
    (0.40, 0.28),
    (0.48, 0.04),
    (0.48, 0.12),
    (0.48, 0.20),
)


def _yup_to_zup(mesh):
    import trimesh

    mesh = mesh.copy()
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
    )
    return mesh


def _rgba01_from_material(material) -> tuple[float, float, float, float]:
    """PBR baseColorFactor / main_color → MuJoCo rgba in 0..1."""
    raw = None
    if material is not None:
        raw = getattr(material, "baseColorFactor", None)
        if raw is None:
            raw = getattr(material, "main_color", None)
    if raw is None:
        return (0.55, 0.55, 0.55, 1.0)
    arr = np.asarray(raw, dtype=float).reshape(-1)
    if arr.size < 3:
        return (0.55, 0.55, 0.55, 1.0)
    if float(np.max(arr[:3])) > 1.0:
        arr = arr / 255.0
    r, g, b = float(arr[0]), float(arr[1]), float(arr[2])
    a = float(arr[3]) if arr.size >= 4 else 1.0
    if a > 1.0:
        a = a / 255.0
    return (r, g, b, a)


def _export_glb_parts(
    glb_path: Path, out_dir: Path, stem: str
) -> list[dict[str, object]]:
    """Export each GLB submesh (Z-up) with color/texture for MuJoCo materials.

    Returns a list of dicts: mesh_file, optional texture_file, rgba.
    """
    import trimesh

    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = trimesh.load(glb_path, force="scene")
    parts: list[dict[str, object]] = []
    if not isinstance(loaded, trimesh.Scene):
        mesh = _yup_to_zup(loaded)
        obj_path = out_dir / f"{stem}_0.obj"
        mesh.export(obj_path)
        rgba = _rgba01_from_material(
            getattr(getattr(mesh, "visual", None), "material", None)
        )
        parts.append({"mesh": obj_path, "texture": None, "rgba": rgba, "shell": False})
        return parts

    # Apply scene-graph transforms (board uses 0.01 scale nodes).
    flattened = loaded.dump(concatenate=False)
    if not isinstance(flattened, list):
        flattened = [flattened]
    for index, geom in enumerate(flattened):
        if (
            geom is None
            or getattr(geom, "vertices", None) is None
            or len(geom.vertices) == 0
        ):
            continue
        mesh = _yup_to_zup(geom)
        obj_path = out_dir / f"{stem}_{index}.obj"
        mesh.export(obj_path)
        extents = np.asarray(mesh.bounds[1] - mesh.bounds[0], dtype=float)
        shell = bool(float(np.min(extents)) < 1e-4)
        material = getattr(getattr(mesh, "visual", None), "material", None)
        rgba = _rgba01_from_material(material)
        tex_path = None
        tex = (
            getattr(material, "baseColorTexture", None)
            if material is not None
            else None
        )
        if tex is not None and hasattr(tex, "save"):
            tex_path = out_dir / f"{stem}_{index}.png"
            tex.save(tex_path)
        parts.append(
            {
                "mesh": obj_path,
                "texture": tex_path,
                "rgba": rgba,
                "shell": shell,
            }
        )
    if not parts:
        raise ValueError(f"No geometry in {glb_path}")
    return parts


def _write_posed_panda(source_panda: Path, output: Path) -> Path:
    """Copy panda.xml with link0 at the PCB teleop base pose."""
    tree = ET.parse(source_panda)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"No worldbody in {source_panda}")
    link0 = None
    for body in worldbody.findall("body"):
        if body.get("name") == "link0":
            link0 = body
            break
    if link0 is None:
        raise ValueError(f"No link0 body in {source_panda}")
    link0.set(
        "pos",
        f"{PANDA_BASE_POS[0]:.6f} {PANDA_BASE_POS[1]:.6f} {PANDA_BASE_POS[2]:.6f}",
    )
    link0.set(
        "quat",
        " ".join(f"{x:.7f}" for x in PANDA_BASE_ROT_WXYZ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return output


def build_mujoco_pcb_cylinder_scene(
    source_xml: Path | None = None,
    *,
    output_path: Path | None = None,
) -> Path:
    """Return MJCF path: posed Panda + PCB table/board + freejoint cylinders."""
    source_xml = (
        source_xml or Path(resolve_asset_path_preset("franka")).with_name("scene.xml")
    ).resolve()
    if not source_xml.is_file():
        raise FileNotFoundError(f"Panda scene MJCF missing: {source_xml}")
    panda_src = (source_xml.parent / "panda.xml").resolve()
    if not panda_src.is_file():
        raise FileNotFoundError(f"Panda MJCF missing: {panda_src}")

    table_glb = PCB_ASSETS / "table.glb"
    board_glb = PCB_ASSETS / "board.glb"
    if not table_glb.is_file() or not board_glb.is_file():
        raise FileNotFoundError(f"PCB GLBs missing under {PCB_ASSETS}")

    # Per-submesh exports so board colors / table texture survive (v2 cache).
    part_dir = MESH_CACHE / "parts_v2"
    table_parts = _export_glb_parts(table_glb, part_dir / "table", "table")
    board_parts = _export_glb_parts(board_glb, part_dir / "board", "board")

    work = Path(tempfile.gettempdir()) / "unisis_realsense_mujoco_pcb"
    work.mkdir(parents=True, exist_ok=True)
    posed_panda = _write_posed_panda(panda_src, work / "panda_pcb_posed.xml")

    output = output_path or (work / "pcb_cylinder_scene.xml")
    tree = ET.parse(source_xml)
    root = tree.getroot()
    includes = list(root.findall("include"))
    for include in includes:
        include.set("file", str(posed_panda))
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(len(includes), compiler)
    compiler.set("meshdir", str((source_xml.parent / "assets").resolve()))
    compiler.set("angle", "radian")
    # Absolute texture paths in this generated MJCF.
    compiler.set("texturedir", str(part_dir.resolve()))

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    def _add_mesh_assets(
        prefix: str, parts: list[dict[str, object]], scale: float | None
    ) -> list[str]:
        geom_materials: list[str] = []
        for index, part in enumerate(parts):
            mesh_name = f"{prefix}_mesh_{index}"
            mat_name = f"{prefix}_mat_{index}"
            mesh_attrs = {
                "name": mesh_name,
                "file": str(Path(part["mesh"]).resolve()),
            }
            if scale is not None:
                mesh_attrs["scale"] = f"{scale} {scale} {scale}"
            if part.get("shell"):
                mesh_attrs["inertia"] = "shell"
            ET.SubElement(asset, "mesh", mesh_attrs)
            tex = part.get("texture")
            if tex is not None:
                tex_name = f"{prefix}_tex_{index}"
                ET.SubElement(
                    asset,
                    "texture",
                    {
                        "type": "2d",
                        "name": tex_name,
                        "file": str(Path(tex).resolve()),
                    },
                )
                ET.SubElement(
                    asset,
                    "material",
                    {
                        "name": mat_name,
                        "texture": tex_name,
                        "texuniform": "false",
                        "rgba": "1 1 1 1",
                        "reflectance": "0.05",
                    },
                )
            else:
                rgba = part["rgba"]
                ET.SubElement(
                    asset,
                    "material",
                    {
                        "name": mat_name,
                        "rgba": f"{rgba[0]:.4f} {rgba[1]:.4f} {rgba[2]:.4f} {rgba[3]:.4f}",
                        "reflectance": "0.05",
                    },
                )
            geom_materials.append(f"{mesh_name}|{mat_name}")
        return geom_materials

    table_mats = _add_mesh_assets("pcb_table", table_parts, TABLE_SCALE)
    board_mats = _add_mesh_assets("pcb_board", board_parts, None)
    # Flat copper layers are coplanar — MuJoCo cannot hull them. Keep one
    # collision mesh (merged) and draw colored parts as visual-only.
    import trimesh

    board_collision = None
    board_meshes = []
    for part in board_parts:
        board_meshes.append(trimesh.load(part["mesh"], force="mesh"))
    if board_meshes:
        merged = (
            board_meshes[0]
            if len(board_meshes) == 1
            else trimesh.util.concatenate(board_meshes)
        )
        # Nudge zero-thickness parts so hull succeeds.
        if float(np.min(merged.extents)) < 1e-4:
            merged = merged.copy()
            merged.apply_translation([0.0, 0.0, 0.0])
            # Extrude slightly along thin axis for collision.
            thin = int(np.argmin(merged.extents))
            scale = np.ones(3)
            scale[thin] = max(float(merged.extents[thin]), 0.002) / max(
                float(merged.extents[thin]), 1e-9
            )
            merged.apply_scale(scale)
        board_collision = part_dir / "board" / "board_collision.obj"
        merged.export(board_collision)
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": "pcb_board_collision",
                "file": str(board_collision.resolve()),
            },
        )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "pcb_cylinder_mat",
            "rgba": "0.72 0.74 0.76 1",
            "roughness": "0.55",
        },
    )

    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    for index, spec in enumerate(table_mats):
        mesh_name, mat_name = spec.split("|", 1)
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"pcb_table_geom_{index}",
                "type": "mesh",
                "mesh": mesh_name,
                "material": mat_name,
                "pos": f"{TABLE_POS[0]} {TABLE_POS[1]} {TABLE_POS[2]}",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.8 0.005 0.0001",
            },
        )
    for index, spec in enumerate(board_mats):
        mesh_name, mat_name = spec.split("|", 1)
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"pcb_board_vis_{index}",
                "type": "mesh",
                "mesh": mesh_name,
                "material": mat_name,
                "pos": f"{BOARD_POS[0]} {BOARD_POS[1]} {BOARD_POS[2]}",
                "contype": "0",
                "conaffinity": "0",
                "group": "2",
            },
        )
    if board_collision is not None:
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "pcb_board_collision",
                "type": "mesh",
                "mesh": "pcb_board_collision",
                "pos": f"{BOARD_POS[0]} {BOARD_POS[1]} {BOARD_POS[2]}",
                "contype": "1",
                "conaffinity": "1",
                "group": "3",
                "friction": "0.8 0.005 0.0001",
            },
        )

    half_h = 0.5 * CYLINDER_HEIGHT
    for index, (x, y) in enumerate(CYLINDER_XY):
        name = f"Cylinder_{index}"
        body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": name,
                "pos": f"{float(x)} {float(y)} {CYLINDER_Z}",
            },
        )
        ET.SubElement(body, "freejoint", {"name": f"{name}_free"})
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_geom",
                "type": "cylinder",
                "size": f"{CYLINDER_RADIUS} {half_h}",
                "material": "pcb_cylinder_mat",
                "density": str(CYLINDER_RHO),
                "friction": f"{CYLINDER_FRICTION} 0.005 0.0001",
                "contype": "1",
                "conaffinity": "1",
            },
        )

    tree.write(output, encoding="utf-8", xml_declaration=True)
    return Path(output)
