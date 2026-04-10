"""
MJCF to URDF converter for PyBullet backend.

Converts the same MJCF file used by the API (e.g. Genesis) to URDF so that
PyBullet loads the same asset with the same link/joint names (e.g. "hand").
No separate asset; one resource (MJCF), one naming convention.
"""

import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple


def _read_mjcf_with_includes(path: str, base_dir: Optional[str] = None) -> str:
    """Read MJCF and inline <include> so converted URDF has full model (same as Genesis)."""
    base_dir = base_dir or os.path.dirname(os.path.abspath(path))
    with open(path, "r") as f:
        raw = f.read()
    for tag in ("compiler", "option"):
        raw = re.sub(rf"<{tag}[^>]*/>", "", raw)
        raw = re.sub(rf"<{tag}[^>]*>.*?</{tag}>", "", raw, flags=re.DOTALL)
    # Strip <default>...</default> from inside out: only remove innermost (no nested <default> inside)
    while "<default" in raw.lower():
        prev = raw
        raw = re.sub(
            r"<default[^>]*>((?:(?!<default).)*?)</default>",
            "",
            raw,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if raw == prev:
            break
    max_includes = 20
    while max_includes > 0 and "<include" in raw.lower():
        max_includes -= 1
        match = re.search(r'<\s*include\s+file="([^"]+)"\s*/>', raw, re.IGNORECASE)
        if not match:
            break
        inc_path = os.path.normpath(os.path.join(base_dir, match.group(1)))
        if not os.path.isfile(inc_path):
            raw = raw[: match.start()] + raw[match.end() :]
            continue
        inc_dir = os.path.dirname(inc_path)
        inc_content = _read_mjcf_with_includes(inc_path, inc_dir)
        raw = raw[: match.start()] + inc_content + raw[match.end() :]
    return raw


def _parse_vec(s: Optional[str], dim: int = 3, default: float = 0.0) -> List[float]:
    if not s or not s.strip():
        return [default] * dim
    parts = s.strip().split()
    out = [float(x) for x in parts[:dim]]
    while len(out) < dim:
        out.append(default)
    return out[:dim]


def _fmt_xyz(v: List[float], n: int = 3) -> str:
    """Format vector for URDF attributes; avoid scientific notation for Bullet parser."""
    return " ".join(f"{x:.6g}" for x in v[:n])


def _parse_joint_axis(j: ET.Element, jtype: str) -> List[float]:
    """Parse joint axis from MJCF; return unit vector. Default [0,0,1] for revolute, [1,0,0] for slide."""
    axis = _parse_vec(j.get("axis"), 3, 0.0)
    if axis == [0, 0, 0]:
        axis = (
            [0.0, 0.0, 1.0]
            if jtype in ("hinge", "revolute", "ball")
            else [1.0, 0.0, 0.0]
        )
    n = (axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2) ** 0.5
    if n < 1e-9:
        return [0.0, 0.0, 1.0]
    return [axis[0] / n, axis[1] / n, axis[2] / n]


def _parse_pos(elem: ET.Element) -> List[float]:
    return _parse_vec(elem.get("pos"), 3, 0.0)


def _parse_quat(elem: ET.Element) -> List[float]:
    # MJCF quat is w,x,y,z; omitting quat means identity.
    raw = elem.get("quat")
    if not raw or not str(raw).strip():
        return [1.0, 0.0, 0.0, 0.0]
    return _parse_vec(raw, 4, 0.0)


def _normalize_quat_wxyz(q: List[float]) -> Tuple[float, float, float, float]:
    qw, qx, qy, qz = [float(q[i]) if i < len(q) else 0.0 for i in range(4)]
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (qw / n, qx / n, qy / n, qz / n)


def _rotate_vec_by_quat_wxyz(
    v: List[float], qw: float, qx: float, qy: float, qz: float
) -> List[float]:
    """Rotate vector v by unit quaternion (w,x,y,z)."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return [
        vx + qw * tx + qy * tz - qz * ty,
        vy + qw * ty + qz * tx - qx * tz,
        vz + qw * tz + qx * ty - qy * tx,
    ]


def _quat_wxyz_to_rpy_urdf(qw: float, qx: float, qy: float, qz: float) -> str:
    """URDF joint origin rpy (fixed-axis roll, pitch, yaw) from unit quaternion w,x,y,z."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return _fmt_xyz([roll, pitch, yaw], 3)


def _mjcf_joint_origin_xyz_rpy(
    body: ET.Element, joint_elem: Optional[ET.Element] = None
) -> Tuple[str, str]:
    """
    URDF <joint> origin from MJCF child body pose: body pos/quat express child frame w.r.t. parent.
    Optional joint pos is in the child body frame (rotate by body quat, then add to body pos).
    """
    bpos = _parse_pos(body)
    qw, qx, qy, qz = _normalize_quat_wxyz(_parse_quat(body))
    jloc = _parse_pos(joint_elem) if joint_elem is not None else [0.0, 0.0, 0.0]
    rj = _rotate_vec_by_quat_wxyz(jloc, qw, qx, qy, qz)
    ox = bpos[0] + rj[0]
    oy = bpos[1] + rj[1]
    oz = bpos[2] + rj[2]
    rpy = _quat_wxyz_to_rpy_urdf(qw, qx, qy, qz)
    return _fmt_xyz([ox, oy, oz], 3), rpy


def _parse_size(elem: ET.Element) -> List[float]:
    return _parse_vec(elem.get("size"), 3, 0.01)


def _resolve_mesh_path(mesh_name: str, mjcf_dir: str, asset_map: Dict[str, str]) -> str:
    """Resolve mesh reference to file path. mesh_name can be asset key or filename."""
    if mesh_name in asset_map:
        return asset_map[mesh_name]
    for sub in ("", "meshes", "mesh", "geometry", "assets"):
        path = os.path.normpath(os.path.join(mjcf_dir, sub, mesh_name)).replace(
            "\\", "/"
        )
        if os.path.isfile(path):
            return path
        if not mesh_name.endswith(".stl") and not mesh_name.endswith(".obj"):
            for ext in (".stl", ".obj"):
                p2 = path + ext if not path.endswith(ext) else path
                if os.path.isfile(p2):
                    return p2
    return os.path.join(mjcf_dir, mesh_name)


def _collect_assets(mjcf_path: str, root: ET.Element) -> Dict[str, str]:
    """Build mesh name -> absolute path from all <asset><mesh file="..."/> (including from included files)."""
    mjcf_dir = os.path.dirname(os.path.abspath(mjcf_path))
    asset_map: Dict[str, str] = {}
    for asset in root.iter("asset"):
        for mesh in asset.findall("mesh"):
            name = mesh.get("name")
            file_attr = mesh.get("file")
            if not file_attr:
                continue
            path = (
                file_attr
                if os.path.isabs(file_attr)
                else os.path.normpath(os.path.join(mjcf_dir, file_attr)).replace(
                    "\\", "/"
                )
            )
            if not os.path.isfile(path):
                continue
            if name:
                asset_map[name] = path
            else:
                base = os.path.splitext(os.path.basename(file_attr))[0]
                asset_map[base] = path
    return asset_map


def _body_to_urdf(
    body: ET.Element,
    parent_link: str,
    mjcf_dir: str,
    asset_map: Dict[str, str],
    links: List[ET.Element],
    joints: List[ET.Element],
) -> None:
    """Recursively convert one MJCF body to URDF link + joint and children. Preserves body/joint names."""
    name = body.get("name")
    if not name:
        name = "link_unnamed"
    # Sanitize for URDF (no spaces; some parsers are strict)
    link_name = name.replace(" ", "_")

    # Inertial: optional
    inertial = body.find("inertial")
    mass = 0.001
    ixx, iyy, izz = 0.0001, 0.0001, 0.0001
    if inertial is not None:
        mass = float(inertial.get("mass", mass))
        diag = _parse_vec(inertial.get("diaginertia"), 3, 0.0001)
        if len(diag) >= 3:
            ixx, iyy, izz = diag[0], diag[1], diag[2]

    link = ET.Element("link", name=link_name)
    inode = ET.SubElement(link, "inertial")
    ET.SubElement(inode, "mass", value=str(mass))
    ET.SubElement(
        inode,
        "inertia",
        ixx=str(ixx),
        ixy="0",
        ixz="0",
        iyy=str(iyy),
        iyz="0",
        izz=str(izz),
    )
    ET.SubElement(inode, "origin", xyz="0 0 0", rpy="0 0 0")

    # Geoms -> visual and collision (MJCF often has mesh="..." without type when type comes from default)
    for gi, geom in enumerate(body.findall("geom")):
        mesh_name = geom.get("mesh")
        gtype = "mesh" if mesh_name else (geom.get("type") or "sphere")
        gtype = gtype.lower()
        pos = _parse_pos(geom)
        size = _parse_size(geom)
        rgba = _parse_vec(geom.get("rgba"), 4, 0.5)
        if len(rgba) < 4:
            rgba.append(1.0)
        mat_name = f"mat_{link_name}_{gi}"
        if gtype == "mesh" and mesh_name:
            mesh_path = _resolve_mesh_path(mesh_name, mjcf_dir, asset_map)
            # Visual: use mesh (collision uses box below to avoid Bullet parser issues with mesh in collision)
            g = ET.SubElement(link, "visual")
            ET.SubElement(g, "origin", xyz=_fmt_xyz(pos), rpy="0 0 0")
            geo = ET.SubElement(g, "geometry")
            ET.SubElement(geo, "mesh", filename=mesh_path)
            mat = ET.SubElement(g, "material", name=mat_name)
            ET.SubElement(mat, "color", rgba=_fmt_xyz(rgba, 4))
            # Collision: use small box to avoid Bullet parser issues with mesh in collision
            c = ET.SubElement(link, "collision")
            ET.SubElement(c, "origin", xyz=_fmt_xyz(pos), rpy="0 0 0")
            cgeo = ET.SubElement(c, "geometry")
            ET.SubElement(cgeo, "box", size="0.01 0.01 0.01")
        elif gtype == "box":
            half = (
                [size[0] / 2, size[1] / 2, size[2] / 2]
                if len(size) >= 3
                else [0.05, 0.05, 0.05]
            )
            for tag in ("visual", "collision"):
                g = ET.SubElement(link, tag)
                ET.SubElement(g, "origin", xyz=_fmt_xyz(pos), rpy="0 0 0")
                geo = ET.SubElement(g, "geometry")
                ET.SubElement(
                    geo, "box", size=_fmt_xyz([2 * half[0], 2 * half[1], 2 * half[2]])
                )
                if tag == "visual":
                    mat = ET.SubElement(g, "material", name=mat_name)
                    ET.SubElement(mat, "color", rgba=_fmt_xyz(rgba, 4))
        elif gtype == "sphere":
            r = size[0] if size else 0.02
            for tag in ("visual", "collision"):
                g = ET.SubElement(link, tag)
                ET.SubElement(g, "origin", xyz=_fmt_xyz(pos), rpy="0 0 0")
                geo = ET.SubElement(g, "geometry")
                ET.SubElement(geo, "sphere", radius=f"{r:.6g}")
                if tag == "visual":
                    mat = ET.SubElement(g, "material", name=mat_name)
                    ET.SubElement(mat, "color", rgba=_fmt_xyz(rgba, 4))
        elif gtype == "cylinder":
            r = size[0] if len(size) > 0 else 0.02
            h = size[1] if len(size) > 1 else 0.1
            for tag in ("visual", "collision"):
                g = ET.SubElement(link, tag)
                ET.SubElement(g, "origin", xyz=_fmt_xyz(pos), rpy="0 0 0")
                geo = ET.SubElement(g, "geometry")
                ET.SubElement(geo, "cylinder", radius=f"{r:.6g}", length=f"{h:.6g}")
                if tag == "visual":
                    mat = ET.SubElement(g, "material", name=mat_name)
                    ET.SubElement(mat, "color", rgba=_fmt_xyz(rgba, 4))
        else:
            # capsule or other: treat as cylinder for simplicity
            r = size[0] if size else 0.02
            h = size[1] if len(size) > 1 else 0.1
            for tag in ("visual", "collision"):
                g = ET.SubElement(link, tag)
                ET.SubElement(
                    g, "origin", xyz=f"{pos[0]} {pos[1]} {pos[2]}", rpy="0 0 0"
                )
                geo = ET.SubElement(g, "geometry")
                ET.SubElement(geo, "cylinder", radius=str(r), length=str(h))
                if tag == "visual":
                    mat = ET.SubElement(g, "material", name=mat_name)
                    ET.SubElement(
                        mat, "color", rgba=f"{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"
                    )

    links.append(link)

    # Joint(s) on this body connect parent_link -> this link (MJCF: one joint per body to parent)
    joint_elems = body.findall("joint")
    this_link_as_parent = link_name
    if joint_elems:
        j = joint_elems[0]
        jname = j.get("name") or f"joint_{link_name}"
        jname = jname.replace(" ", "_")
        jtype = (j.get("type") or "hinge").lower()
        axis = _parse_joint_axis(j, jtype)
        limit_lo, limit_hi = -3.14159, 3.14159
        if j.get("range"):
            parts = j.get("range", "").strip().split()
            if len(parts) >= 2:
                limit_lo, limit_hi = float(parts[0]), float(parts[1])
        urdf_type = "revolute" if jtype in ("hinge", "revolute") else "continuous"
        if jtype == "slide":
            urdf_type = "prismatic"
        elif jtype in ("free", "ball"):
            urdf_type = "fixed" if jtype == "ball" else "floating"
        joint = ET.Element("joint", name=jname, type=urdf_type)
        ET.SubElement(joint, "parent", link=parent_link)
        ET.SubElement(joint, "child", link=link_name)
        ox, rpy = _mjcf_joint_origin_xyz_rpy(body, j)
        ET.SubElement(joint, "origin", xyz=ox, rpy=rpy)
        ET.SubElement(joint, "axis", xyz=_fmt_xyz(axis))
        if urdf_type in ("revolute", "prismatic"):
            ET.SubElement(
                joint,
                "limit",
                lower=str(limit_lo),
                upper=str(limit_hi),
                effort="1000",
                velocity="2.0",
            )
        joints.append(joint)
    else:
        # No joint: fixed to parent
        jname = f"fixed_{link_name}"
        joint = ET.Element("joint", name=jname, type="fixed")
        ET.SubElement(joint, "parent", link=parent_link)
        ET.SubElement(joint, "child", link=link_name)
        ox, rpy = _mjcf_joint_origin_xyz_rpy(body, None)
        ET.SubElement(joint, "origin", xyz=ox, rpy=rpy)
        joints.append(joint)

    for child in body.findall("body"):
        _body_to_urdf(child, this_link_as_parent, mjcf_dir, asset_map, links, joints)


def _worldbody_children(root: ET.Element) -> List[ET.Element]:
    """Return all direct body children of any worldbody (handles included MJCF with nested worldbody)."""
    bodies: List[ET.Element] = []
    for wb in root.iter("worldbody"):
        bodies.extend(wb.findall("body"))
    return bodies


def _collect_body_names(body: ET.Element, out: List[str]) -> None:
    """Recursively collect body names in tree order (same as URDF link order)."""
    name = body.get("name")
    if not name:
        name = "link_unnamed"
    out.append(name.replace(" ", "_"))
    for child in body.findall("body"):
        _collect_body_names(child, out)


def get_link_names_from_mjcf(mjcf_path: str) -> tuple:
    """
    Parse MJCF and return (base_link_name, list of link names in tree order).
    Used so get_links()/get_link() work before build_scene (e.g. for add_entity_sensor).
    """
    if not mjcf_path or not os.path.isfile(mjcf_path):
        return ("base_link", [])
    raw = _read_mjcf_with_includes(mjcf_path)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return ("base_link", [])
    names: List[str] = []
    for body in _worldbody_children(root):
        _collect_body_names(body, names)
    return ("base_link", names)


def convert_mjcf_to_urdf(mjcf_path: str, urdf_path: Optional[str] = None) -> str:
    """
    Convert the given MJCF file to URDF, preserving link and joint names.
    Uses the same asset as the API (e.g. Genesis); inlines <include> so result matches Genesis.
    Returns the path to the generated URDF file.
    """
    if not mjcf_path or not os.path.isfile(mjcf_path):
        raise FileNotFoundError(f"MJCF file not found: {mjcf_path}")
    raw = _read_mjcf_with_includes(mjcf_path)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise ValueError(f"Invalid MJCF XML: {mjcf_path}") from e
    mjcf_dir = os.path.dirname(os.path.abspath(mjcf_path))
    asset_map = _collect_assets(mjcf_path, root)
    links: List[ET.Element] = []
    joints: List[ET.Element] = []
    base_name = "base_link"
    for body in _worldbody_children(root):
        _body_to_urdf(body, base_name, mjcf_dir, asset_map, links, joints)
    if not links:
        raise ValueError(f"No bodies found in MJCF: {mjcf_path}")
    robot = ET.Element("robot", name="robot")
    robot.append(ET.Element("link", name=base_name))
    for link in links:
        robot.append(link)
    for joint in joints:
        robot.append(joint)
    if urdf_path is None:
        fd, urdf_path = tempfile.mkstemp(
            suffix=".urdf", prefix="unisis_mjcf_", dir=mjcf_dir
        )
        os.close(fd)
    # Keep absolute mesh paths so PyBullet finds files; short/relative paths can trigger parser bugs on some platforms
    for mesh in robot.iter("mesh"):
        fn = mesh.get("filename")
        if fn and not os.path.isabs(fn):
            abs_path = os.path.normpath(os.path.join(mjcf_dir, fn))
            if os.path.isfile(abs_path):
                mesh.set("filename", abs_path)
            else:
                alt = os.path.join(mjcf_dir, "assets", os.path.basename(fn))
                if os.path.isfile(alt):
                    mesh.set("filename", alt)
    tree = ET.ElementTree(robot)
    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        pass
    tree.write(
        urdf_path,
        encoding="utf-8",
        xml_declaration=True,
        default_namespace=None,
        method="xml",
    )
    return urdf_path
