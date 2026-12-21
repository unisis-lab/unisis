"""MJCF link-name discovery for backend entities."""

import os
import re
import xml.etree.ElementTree as ET
from typing import List, Optional


def _read_mjcf_with_includes(path: str, base_dir: Optional[str] = None) -> str:
    """Read MJCF and inline <include> to discover links in the full model."""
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
