"""
Texture path resolver.

Resolves texture paths from various sources (trimesh, MTL files, URDF files).
"""

import os
import xml.etree.ElementTree as ET
from typing import Optional

from unisis.engine.exceptions import TextureResolveError


class TextureResolver:
    """
    Texture path resolver.

    Resolves texture paths from multiple sources:
    1. trimesh visual material
    2. MTL file
    3. URDF file
    """

    def __init__(self, project_root: Optional[str] = None):
        """
        Initialize texture resolver.

        Args:
            project_root: Project root directory (optional, auto-detected if not provided)
        """
        if project_root is None:
            plugin_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            project_root = os.path.dirname(plugin_dir)
        self.project_root = project_root

    def get_texture_path(self, vis_geom, entity, link) -> Optional[str]:
        """
        Get texture image path.

        Args:
            vis_geom: VisualGeom object
            entity: Entity object
            link: Link object

        Returns:
            str: Texture path (relative path) or None
        """
        try:
            # Method 1: get texture path from trimesh visual material
            if hasattr(vis_geom, "vmesh") and hasattr(vis_geom.vmesh, "trimesh"):
                trimesh = vis_geom.vmesh.trimesh
                if hasattr(trimesh, "visual") and trimesh.visual.defined:
                    visual = trimesh.visual
                    if hasattr(visual, "material") and visual.material is not None:
                        material = visual.material
                        # Check if texture image exists
                        if hasattr(material, "image") and material.image is not None:
                            # Try to get path from image object
                            if hasattr(material.image, "filename"):
                                image_path = material.image.filename
                                if image_path:
                                    return self._normalize_path(image_path)

                            # If no filename, try metadata mesh_path then look up MTL file
                            if (
                                hasattr(vis_geom.vmesh, "metadata")
                                and vis_geom.vmesh.metadata
                            ):
                                mesh_path = vis_geom.vmesh.metadata.get("mesh_path")
                                if mesh_path:
                                    return self._get_texture_path_from_mtl(mesh_path)

            # Method 2: get texture path from URDF file
            if hasattr(entity, "_morph"):
                morph = entity._morph
                morph_type_name = type(morph).__name__
                if morph_type_name == "URDF":
                    return self._get_texture_path_from_urdf(morph, link, vis_geom)

            return None

        except Exception as e:
            print(f"[TextureResolver] Failed to get texture path: {e}")
            return None

    def _normalize_path(self, texture_path: str) -> Optional[str]:
        """
        Normalize texture path to relative path (relative to project root).

        Args:
            texture_path: Absolute or relative path to texture file

        Returns:
            str: Relative path (relative to project root)
        """
        try:
            if not texture_path:
                return None

            # If absolute path, convert to relative path
            if os.path.isabs(texture_path):
                try:
                    rel_path = os.path.relpath(texture_path, self.project_root)
                    return rel_path.replace("\\", "/")
                except ValueError:
                    # If cannot convert to relative, return absolute path
                    return texture_path.replace("\\", "/")
            else:
                # Already relative path, return as is
                return texture_path.replace("\\", "/")

        except Exception as e:
            print(f"[TextureResolver] Failed to normalize texture path: {e}")
            return texture_path.replace("\\", "/") if texture_path else None

    def _get_texture_path_from_mtl(self, mesh_path: str) -> Optional[str]:
        """
        Get texture path from MTL file.

        Args:
            mesh_path: Path to OBJ file

        Returns:
            str: Texture path (relative path) or None
        """
        try:
            if not mesh_path or not os.path.exists(mesh_path):
                return None

            mesh_dir = os.path.dirname(mesh_path)
            mesh_name = os.path.basename(mesh_path)

            # Find corresponding MTL file (usually same base name as OBJ)
            mtl_name = os.path.splitext(mesh_name)[0] + ".mtl"
            mtl_path = os.path.join(mesh_dir, mtl_name)

            if not os.path.exists(mtl_path):
                return None

            # Parse MTL file, look for map_Kd (diffuse texture)
            with open(mtl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("map_Kd"):
                        # Extract texture path
                        texture_name = line.split(" ", 1)[1] if " " in line else None
                        if texture_name:
                            # Build full path
                            texture_path = os.path.join(mesh_dir, texture_name)
                            if os.path.exists(texture_path):
                                # Convert to relative path
                                rel_path = os.path.relpath(
                                    texture_path, self.project_root
                                )
                                return rel_path.replace("\\", "/")

            return None

        except Exception as e:
            print(f"[TextureResolver] Failed to get texture path from MTL file: {e}")
            return None

    def _get_texture_path_from_urdf(self, morph, link, vis_geom) -> Optional[str]:
        """
        Get texture path from URDF file.

        Args:
            morph: URDF morph object
            link: Link object
            vis_geom: VisualGeom object

        Returns:
            str: Texture path (relative path) or None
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

            # Parse URDF XML, look for texture
            tree = ET.parse(urdf_path)
            root = tree.getroot()

            # Find corresponding link
            link_name = link.name if hasattr(link, "name") else None
            if link_name is None:
                return None

            # Find link in URDF
            link_elem = None
            for link_candidate in root.findall(".//{*}link"):
                if link_candidate.get("name") == link_name:
                    link_elem = link_candidate
                    break

            if link_elem is None:
                return None

            # Find texture in visual element
            visuals = link_elem.findall("{*}visual")
            for visual_elem in visuals:
                material_elem = visual_elem.find("{*}material")
                if material_elem is not None:
                    texture_elem = material_elem.find("{*}texture")
                    if texture_elem is not None and "filename" in texture_elem.attrib:
                        texture_filename = texture_elem.attrib["filename"]
                        # Build full path
                        urdf_dir = os.path.dirname(urdf_path)
                        texture_path = os.path.join(urdf_dir, texture_filename)
                        if os.path.exists(texture_path):
                            # Convert to relative path
                            rel_path = os.path.relpath(texture_path, self.project_root)
                            return rel_path.replace("\\", "/")

            return None

        except Exception as e:
            print(f"[TextureResolver] Failed to get texture path from URDF: {e}")
            return None
