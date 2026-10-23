"""
URDF material resolver.

Resolve per-visual RGBA from the URDF (not just the first visual on a link).
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from typing import Any, Optional

import numpy as np


class URDFMaterialResolver:
    """Parse URDF material colors, matching the visual mesh for each geom."""

    def __init__(self, project_root: Optional[str] = None):
        if project_root is None:
            plugin_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            project_root = os.path.dirname(plugin_dir)
        self.project_root = project_root
        self._urdf_cache: dict[str, ET.Element] = {}

    def get_material_color(self, morph, link, vis_geom) -> Optional[np.ndarray]:
        """Return RGBA for this visual geom, or None."""
        try:
            if not hasattr(morph, "file") or morph.file is None:
                return None
            urdf_file = morph.file
            if not isinstance(urdf_file, str):
                return None

            urdf_path = self._resolve_urdf_path(urdf_file)
            if urdf_path is None:
                return None

            root = self._load_urdf_root(urdf_path)
            if root is None:
                return None

            link_name = link.name if hasattr(link, "name") else None
            if link_name is None:
                return None

            link_elem = None
            for candidate in root.findall(".//{*}link"):
                if candidate.get("name") == link_name:
                    link_elem = candidate
                    break
            if link_elem is None:
                return None

            visuals = list(link_elem.findall("{*}visual"))
            if not visuals:
                return None

            mesh_key = self._mesh_basename_from_vis_geom(vis_geom)
            visual_elem = self._pick_visual(visuals, mesh_key)

            return self._color_from_visual(root, visual_elem)
        except Exception:
            return None

    def _resolve_urdf_path(self, urdf_file: str) -> Optional[str]:
        if os.path.isabs(urdf_file) and os.path.exists(urdf_file):
            return urdf_file
        candidates = [
            os.path.join(self.project_root, "genesis", "assets", "urdf", urdf_file),
            os.path.join(self.project_root, urdf_file),
            urdf_file,
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load_urdf_root(self, urdf_path: str) -> Optional[ET.Element]:
        cached = self._urdf_cache.get(urdf_path)
        if cached is not None:
            return cached
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        self._urdf_cache[urdf_path] = root
        return root

    @staticmethod
    def _mesh_basename_from_vis_geom(vis_geom: Any) -> Optional[str]:
        """Best-effort mesh file basename for matching a URDF <visual><mesh>."""
        for attr in ("file_path", "filename", "path"):
            value = getattr(vis_geom, attr, None)
            if isinstance(value, str) and value:
                return os.path.basename(value).lower()
        vmesh = getattr(vis_geom, "vmesh", None)
        if vmesh is not None:
            for attr in ("path", "file_path", "filename"):
                value = getattr(vmesh, attr, None)
                if isinstance(value, str) and value:
                    return os.path.basename(value).lower()
            meta = getattr(vmesh, "metadata", None) or {}
            if isinstance(meta, dict):
                for key in ("mesh_path", "file_path", "path", "filename"):
                    value = meta.get(key)
                    if isinstance(value, str) and value:
                        return os.path.basename(value).lower()
        return None

    @staticmethod
    def _pick_visual(visuals: list, mesh_key: Optional[str]) -> ET.Element:
        if mesh_key:
            for visual in visuals:
                mesh_elem = visual.find("{*}geometry/{*}mesh")
                if mesh_elem is None:
                    continue
                filename = mesh_elem.get("filename") or ""
                if os.path.basename(filename).lower() == mesh_key:
                    return visual
                # Absolute paths rewritten into debug URDFs still end with the STL name.
                if mesh_key in filename.replace("\\", "/").lower():
                    return visual
        return visuals[0]

    @staticmethod
    def _color_from_visual(root: ET.Element, visual_elem: ET.Element) -> Optional[np.ndarray]:
        material_elem = visual_elem.find("{*}material")
        if material_elem is None:
            return None

        color_elem = material_elem.find("{*}color")
        if color_elem is not None and "rgba" in color_elem.attrib:
            return URDFMaterialResolver._parse_rgba(color_elem.attrib["rgba"])

        material_name = material_elem.get("name")
        if not material_name:
            return None
        for material in root.findall(".//{*}material"):
            if material.get("name") != material_name:
                continue
            color_elem = material.find("{*}color")
            if color_elem is not None and "rgba" in color_elem.attrib:
                return URDFMaterialResolver._parse_rgba(color_elem.attrib["rgba"])
        return None

    @staticmethod
    def _parse_rgba(rgba_str: str) -> Optional[np.ndarray]:
        values = [float(x) for x in rgba_str.split()]
        if len(values) < 3:
            return None
        if len(values) < 4:
            values.append(1.0)
        return np.array(values[:4], dtype=np.float32)
