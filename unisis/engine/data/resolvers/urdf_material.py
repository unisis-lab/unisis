"""
URDF material resolver.

Resolves material color information from URDF files.
"""

import os
import xml.etree.ElementTree as ET
from typing import Optional

import numpy as np

from unisis.engine.exceptions import URDFParseError


class URDFMaterialResolver:
    """
    URDF material resolver.

    Resolves material color (RGBA) from URDF files.
    """

    def __init__(self, project_root: Optional[str] = None):
        """
        Initialize URDF material resolver.

        Args:
            project_root: Project root directory (optional, auto-detected if not provided)
        """
        if project_root is None:
            plugin_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            project_root = os.path.dirname(plugin_dir)
        self.project_root = project_root

    def get_material_color(self, morph, link, vis_geom) -> Optional[np.ndarray]:
        """
        Get material color from URDF file.

        Args:
            morph: URDF morph object
            link: Link object
            vis_geom: VisualGeom object

        Returns:
            numpy array (RGBA) or None
        """
        try:
            # Get URDF file path
            if not hasattr(morph, "file") or morph.file is None:
                return None

            urdf_file = morph.file
            if not isinstance(urdf_file, str):
                return None

            urdf_path = urdf_file

            # If path is relative, try to resolve it
            if not os.path.isabs(urdf_path):
                possible_paths = [
                    os.path.join(
                        self.project_root, "genesis", "assets", "urdf", urdf_path
                    ),
                    os.path.join(self.project_root, urdf_path),
                    urdf_path,
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        urdf_path = path
                        break
                else:
                    return None

            if not os.path.exists(urdf_path):
                return None

            # Parse URDF XML
            tree = ET.parse(urdf_path)
            root = tree.getroot()

            # Find corresponding link
            link_name = link.name if hasattr(link, "name") else None
            if link_name is None:
                return None

            # Find link in URDF (use wildcard for namespace)
            link_elem = None
            for link_elem_candidate in root.findall(".//{*}link"):
                if link_elem_candidate.get("name") == link_name:
                    link_elem = link_elem_candidate
                    break

            if link_elem is None:
                return None

            # Find visual element (may have multiple, try to match)
            visuals = link_elem.findall("{*}visual")
            if len(visuals) == 0:
                return None

            # Use first visual
            visual_elem = visuals[0] if len(visuals) > 0 else None

            # Find material element
            if visual_elem is not None:
                material_elem = visual_elem.find("{*}material")
                if material_elem is not None:
                    # Find color element
                    color_elem = material_elem.find("{*}color")
                    if color_elem is not None:
                        if "rgba" in color_elem.attrib:
                            # Parse RGBA color string (format: "r g b a")
                            rgba_str = color_elem.attrib["rgba"]
                            rgba_values = [float(x) for x in rgba_str.split()]
                            if len(rgba_values) >= 3:
                                # Ensure 4 values (RGBA)
                                if len(rgba_values) < 4:
                                    rgba_values.append(1.0)
                                return np.array(rgba_values[:4], dtype=np.float32)

            # If current visual has no material, try global material
            material_name = None
            if visual_elem is not None:
                material_elem = visual_elem.find("{*}material")
                if material_elem is not None and "name" in material_elem.attrib:
                    material_name = material_elem.attrib["name"]

            if material_name:
                # Find material at robot level (use wildcard for namespace)
                for material in root.findall(".//{*}material"):
                    if material.get("name") == material_name:
                        color_elem = material.find("{*}color")
                        if color_elem is not None and "rgba" in color_elem.attrib:
                            rgba_str = color_elem.attrib["rgba"]
                            rgba_values = [float(x) for x in rgba_str.split()]
                            if len(rgba_values) >= 3:
                                if len(rgba_values) < 4:
                                    rgba_values.append(1.0)
                                return np.array(rgba_values[:4], dtype=np.float32)

            return None

        except Exception as e:
            print(f"[URDFMaterialResolver] Failed to get material color from URDF: {e}")
            return None
