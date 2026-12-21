"""
Texture path resolver

Resolve texture paths from trimesh, MTL files, and URDF files.
"""
import hashlib
import logging
import os
import xml.etree.ElementTree as ET
from typing import Optional

from unisis.engine.data.collectors.mesh_cache import mesh_cache_dir
from unisis.engine.data.resolvers.mjcf_texture import lookup_mjcf_geom_texture
from unisis.utils.paths import resolve_project_root

logger = logging.getLogger(__name__)


class TextureResolver:
    """
    Texture path resolver

    Resolve texture paths from multiple sources:
    1. trimesh visual material
    2. MTL files
    3. URDF files
    """

    def __init__(self, project_root: Optional[str] = None):
        """
        Initialize the texture resolver.

        Args:
            project_root: Optional project root; detected automatically if omitted.
        """
        if project_root is None:
            project_root = resolve_project_root()
        self.project_root = project_root

    def get_texture_path(self, vis_geom, entity, link) -> Optional[str]:
        """
        Get the texture image path.

        Args:
            vis_geom: VisualGeom object
            entity: Entity object
            link: Link object

        Returns:
            str: Relative texture path, or None.
        """
        try:
            # Method 1: Get texture path from trimesh visual material
            if hasattr(vis_geom, "vmesh") and hasattr(vis_geom.vmesh, "trimesh"):
                trimesh = vis_geom.vmesh.trimesh
                if hasattr(trimesh, "visual") and trimesh.visual.defined:
                    visual = trimesh.visual
                    if hasattr(visual, "material") and visual.material is not None:
                        material = visual.material
                        # Check if there is texture image
                        if hasattr(material, "image") and material.image is not None:
                            # Try to get path from image object
                            if hasattr(material.image, "filename"):
                                image_path = material.image.filename
                                if image_path:
                                    return self._normalize_path(image_path)
                            # Embedded image (common for GLB): export to a local png for Unity.
                            embedded_path = self._export_embedded_image(material.image)
                            if embedded_path:
                                return embedded_path

                            # If filename is missing, try mesh_path from metadata and locate the MTL file.
                            if (
                                hasattr(vis_geom.vmesh, "metadata")
                                and vis_geom.vmesh.metadata
                            ):
                                mesh_path = vis_geom.vmesh.metadata.get("mesh_path")
                                if mesh_path:
                                    return self._get_texture_path_from_mtl(mesh_path)

            # Method 2: MJCF material -> texture file (LIBERO assets, etc.)
            if hasattr(entity, "_morph"):
                morph = entity._morph
                if type(morph).__name__ == "MJCF":
                    mjcf_tex = lookup_mjcf_geom_texture(
                        morph, vis_geom, link, self.project_root
                    )
                    if mjcf_tex:
                        return self._normalize_path(mjcf_tex)

            # Method 3: Get texture path from URDF file
            if hasattr(entity, "_morph"):
                morph = entity._morph
                morph_type_name = type(morph).__name__
                if morph_type_name == "URDF":
                    return self._get_texture_path_from_urdf(morph, link, vis_geom)

            return None

        except Exception as e:
            logger.warning(f"[TextureResolver] Failed to get the texture path: {e}")
            return None

    def _export_embedded_image(self, image_obj) -> Optional[str]:
        """
        Export embedded image payload (e.g. GLB material image without filename) so Unity can load it.
        Returns project-root-relative path on success.
        """
        try:
            if image_obj is None:
                return None
            if not hasattr(image_obj, "save"):
                return None

            # Build a deterministic-ish name from image bytes/size to maximize cache reuse.
            digest_src = None
            if hasattr(image_obj, "tobytes"):
                try:
                    digest_src = image_obj.tobytes()
                except Exception:
                    digest_src = None
            if digest_src is None:
                digest_src = str(getattr(image_obj, "size", "")) + str(
                    getattr(image_obj, "mode", "")
                )
                digest_src = digest_src.encode("utf-8")
            digest = hashlib.sha1(digest_src).hexdigest()[:16]

            out_dir = os.path.join(mesh_cache_dir(self.project_root), "textures")
            os.makedirs(out_dir, exist_ok=True)
            out_abs = os.path.join(out_dir, f"embedded_{digest}.png")
            if not os.path.exists(out_abs):
                image_obj.save(out_abs, format="PNG")

            rel = os.path.relpath(out_abs, self.project_root).replace("\\", "/")
            return rel
        except Exception as e:
            logger.warning(f"[TextureResolver] Failed to export the embedded texture: {e}")
            return None

    def _normalize_path(self, texture_path: str) -> Optional[str]:
        """
        Normalize the texture path relative to the project root.

        Args:
            texture_path: Absolute or relative path to the texture file.

        Returns:
            str: Path relative to the project root.
        """
        try:
            if not texture_path:
                return None

            # Convert absolute paths to relative paths.
            if os.path.isabs(texture_path):
                try:
                    rel_path = os.path.relpath(texture_path, self.project_root)
                    return rel_path.replace("\\", "/")
                except ValueError:
                    # Return the absolute path if it cannot be made relative.
                    return texture_path.replace("\\", "/")
            else:
                # Return an already relative path unchanged.
                return texture_path.replace("\\", "/")

        except Exception as e:
            logger.warning(f"[TextureResolver] Failed to normalize the texture path: {e}")
            return texture_path.replace("\\", "/") if texture_path else None

    def _get_texture_path_from_mtl(self, mesh_path: str) -> Optional[str]:
        """
        Get the texture path from an MTL file

        Args:
            mesh_path: Path to the OBJ file.

        Returns:
            str: Relative texture path, or None.
        """
        try:
            if not mesh_path or not os.path.exists(mesh_path):
                return None

            mesh_dir = os.path.dirname(mesh_path)
            mesh_name = os.path.basename(mesh_path)

            # Find the corresponding MTL file, usually with the same basename as the OBJ.
            mtl_name = os.path.splitext(mesh_name)[0] + ".mtl"
            mtl_path = os.path.join(mesh_dir, mtl_name)

            if not os.path.exists(mtl_path):
                return None

            # Parse the MTL file for map_Kd (diffuse texture).
            with open(mtl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("map_Kd"):
                        # Extract the texture path.
                        texture_name = line.split(" ", 1)[1] if " " in line else None
                        if texture_name:
                            # Construct the full path.
                            texture_path = os.path.join(mesh_dir, texture_name)
                            if os.path.exists(texture_path):
                                # Convert to a relative path.
                                rel_path = os.path.relpath(
                                    texture_path, self.project_root
                                )
                                return rel_path.replace("\\", "/")

            return None

        except Exception as e:
            logger.warning(f"[TextureResolver] Failed to get the texture path from the MTL file: {e}")
            return None

    def _get_texture_path_from_urdf(self, morph, link, vis_geom) -> Optional[str]:
        """
        Get the texture path from a URDF file.

        Args:
            morph: URDF morph object
            link: Link object
            vis_geom: VisualGeom object

        Returns:
            str: Relative texture path, or None.
        """
        try:
            # Get the URDF file path.
            if not hasattr(morph, "file") or morph.file is None:
                return None

            urdf_file = morph.file
            if not isinstance(urdf_file, str):
                return None

            urdf_path = urdf_file

            # Resolve the path if it is relative.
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

            # Parse the URDF XML to find textures.
            tree = ET.parse(urdf_path)
            root = tree.getroot()

            # Find the corresponding link.
            link_name = link.name if hasattr(link, "name") else None
            if link_name is None:
                return None

            # Find the link in the URDF.
            link_elem = None
            for link_candidate in root.findall(".//{*}link"):
                if link_candidate.get("name") == link_name:
                    link_elem = link_candidate
                    break

            if link_elem is None:
                return None

            # Find textures in visual elements.
            visuals = link_elem.findall("{*}visual")
            for visual_elem in visuals:
                material_elem = visual_elem.find("{*}material")
                if material_elem is not None:
                    texture_elem = material_elem.find("{*}texture")
                    if texture_elem is not None and "filename" in texture_elem.attrib:
                        texture_filename = texture_elem.attrib["filename"]
                        # Construct the full path.
                        urdf_dir = os.path.dirname(urdf_path)
                        texture_path = os.path.join(urdf_dir, texture_filename)
                        if os.path.exists(texture_path):
                            # Convert to a relative path.
                            rel_path = os.path.relpath(texture_path, self.project_root)
                            return rel_path.replace("\\", "/")

            return None

        except Exception as e:
            logger.warning(f"[TextureResolver] Failed to get the texture path from the URDF: {e}")
            return None
