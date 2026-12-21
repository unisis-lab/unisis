"""Opt-in MJCF textured-plane visuals missing from Newton's primitive importer."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


def add_textured_plane_visuals(builder, path, shape_start):
    """Keep collision planes intact and replace only their visible surface.

    The supported subset is explicit, finite MJCF planes with named 2D image
    materials. Reject inherited/embedded material definitions rather than render
    an unverified approximation. UVs follow MuJoCo's classic plane renderer.
    """
    import newton

    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    if root.find("include") is not None or root.find("default") is not None:
        raise ValueError(
            "Newton textured planes require explicit MJCF materials without includes/defaults"
        )
    compiler = root.find("compiler")
    texture_dir = path.parent
    if compiler is not None:
        texture_dir /= compiler.get("texturedir", compiler.get("assetdir", "."))
    materials = {m.get("name"): m for m in root.findall("asset/material")}
    textures = {t.get("name"): t for t in root.findall("asset/texture")}
    shape_end = builder.shape_count
    for geom in root.findall(".//worldbody//geom"):
        if geom.get("type") != "plane" or not geom.get("material"):
            continue
        material = materials.get(geom.get("material"))
        texture = (
            textures.get(material.get("texture")) if material is not None else None
        )
        if texture is None or material.find("layer") is not None:
            raise ValueError(
                "Newton textured plane requires an explicit image material"
            )
        if (
            texture.get("type", "cube") != "2d"
            or not texture.get("file")
            or texture.get("hflip", "false") != "false"
            or texture.get("vflip", "false") != "false"
            or float(material.get("reflectance", "0")) != 0
        ):
            raise ValueError(
                "Newton textured plane supports unflipped 2D image textures without reflection"
            )
        name = geom.get("name")
        matches = [
            i
            for i in range(shape_start, shape_end)
            if name and builder.shape_label[i].split("/")[-1] == name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Textured plane {name!r} is missing or ambiguous; check ignore_names"
            )
        index = matches[0]
        if not builder.shape_flags[index] & int(newton.ShapeFlags.VISIBLE):
            continue
        size = np.fromstring(geom.get("size", ""), sep=" ")
        repeat = np.fromstring(material.get("texrepeat", "1 1"), sep=" ")
        uniform = material.get("texuniform", "false")
        if (
            size.shape != (3,)
            or repeat.shape != (2,)
            or not np.isfinite(size).all()
            or not np.isfinite(repeat).all()
            or np.any(size[:2] <= 0)
            or np.any(repeat <= 0)
            or uniform not in ("true", "false")
        ):
            raise ValueError(
                "Newton textured plane needs finite positive XY extents and texrepeat"
            )
        hx, hy = size[:2]
        vertices = np.array(
            [[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], dtype=np.float32
        )
        # MuJoCo render_context.c supplies (x/hx+1)/2, (1-y/hy)/2;
        # render_gl3.c scales by texrepeat * half-size when texuniform=true.
        # Newton image UVs use the opposite V origin (also done by its MSH importer).
        uv = np.column_stack(
            ((vertices[:, 0] / hx + 1) / 2, (1 - vertices[:, 1] / hy) / 2)
        )
        uv *= repeat * (size[:2] if uniform == "true" else 1)
        uv[:, 1] = 1 - uv[:, 1]
        texture_path = (texture_dir / texture.get("file")).resolve()
        if not texture_path.is_file():
            raise FileNotFoundError(texture_path)
        mesh = newton.Mesh(
            vertices,
            np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
            normals=np.tile([0.0, 0.0, 1.0], (4, 1)),
            uvs=uv,
            texture=str(texture_path),
            compute_inertia=False,
            is_solid=False,
            color=tuple(builder.shape_color[index]),
        )
        cfg = newton.ModelBuilder.ShapeConfig(
            density=0,
            has_shape_collision=False,
            has_particle_collision=False,
        )
        builder.add_shape_mesh(
            builder.shape_body[index],
            xform=builder.shape_transform[index],
            mesh=mesh,
            cfg=cfg,
            label=builder.shape_label[index] + "/textured_visual",
        )
        builder.shape_flags[index] &= ~int(newton.ShapeFlags.VISIBLE)
