"""
Mesh collector: Genesis implementation of IMeshCollector.
"""

import json
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from unisis.engine.data.collectors.base_collectors import IMeshCollector
from unisis.engine.data.resolvers.texture import TextureResolver
from unisis.engine.data.resolvers.urdf_material import URDFMaterialResolver
from unisis.engine.entities.type import TypeRecognizer
from unisis.engine.exceptions import FileOperationError, MeshExportError


class GenesisMeshCollector(IMeshCollector):
    """
    Genesis implementation of IMeshCollector.
    Collects entity mesh data from Genesis entities (links, vgeoms) and saves to file.
    """

    def __init__(
        self, type_recognizer: TypeRecognizer, project_root: Optional[str] = None
    ):
        """
        Initialize Mesh Data Collector

        Args:
            type_recognizer: Entity type recognizer
            project_root: Project root directory (optional, auto-detected if not provided)
        """
        self.type_recognizer = type_recognizer
        # Auto-detect project root directory (this file is in data/collectors/)
        if project_root is None:
            plugin_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            project_root = os.path.dirname(plugin_dir)
        self._project_root = project_root
        self.texture_resolver = TextureResolver(project_root)
        self.urdf_material_resolver = URDFMaterialResolver(project_root)

    @property
    def project_root(self) -> str:
        """Project root path for saving mesh files (IMeshCollector abstract)."""
        return self._project_root

    def is_mesh_entity(self, entity) -> bool:
        """Check if entity is mesh type"""
        return self.type_recognizer.is_mesh_entity(entity)

    def collect_mesh_data(self, entity) -> Dict[str, Any]:
        """
        Collect entity mesh data

        Args:
            entity: Genesis entity object

        Returns:
            dict: Mesh data dictionary, containing links, geoms, etc.

        Raises:
            MeshExportError: Raised when collection fails
        """
        try:
            mesh_data = {
                "type": "mesh_data",
                "entity_idx": entity.idx,
                "entity_uid": str(entity.uid),
                "entity_name": f"Entity_{entity.idx}",
                "links": [],
            }

            # Iterate through all links
            for link in entity.links:
                link_mesh_data = {
                    "link_idx": link.idx,
                    "link_idx_local": link.idx_local,
                    "link_name": (
                        link.name if hasattr(link, "name") else f"Link_{link.idx}"
                    ),
                    "geoms": [],
                }

                # Get visual mesh (vgeoms)
                for vis_geom in link.vgeoms:
                    try:
                        geom_data = self._collect_geom_data(vis_geom, entity, link)
                        if geom_data:
                            link_mesh_data["geoms"].append(geom_data)
                    except Exception as e:
                        print(
                            f"[MeshDataCollector] Failed to get mesh data for vis_geom {vis_geom.idx}: {e}"
                        )
                        continue

                if len(link_mesh_data["geoms"]) > 0:
                    mesh_data["links"].append(link_mesh_data)

            # Check if there's any data
            if len(mesh_data["links"]) == 0:
                raise MeshExportError("No mesh data collected", entity_idx=entity.idx)

            return mesh_data

        except MeshExportError:
            raise
        except Exception as e:
            raise MeshExportError(
                f"Failed to collect mesh data: {e}", entity_idx=entity.idx
            ) from e

    def _collect_geom_data(self, vis_geom, entity, link) -> Optional[Dict[str, Any]]:
        """Collect data for a single geometry.

        Convention: vertices are in geom-local frame; init_pos/init_quat describe the
        geom frame in the link frame (Genesis Z-up, quat order w,x,y,z). Unity applies
        these as localPosition/localRotation under the link. If a URDF visual has
        multiple meshes (e.g. one file with several sub-meshes), they share the same
        init_pos/init_quat; vertices from all must be in the same frame (e.g. DAE/Scene
        applies per-node transform in load_meshes; otherwise some meshes may render wrong).
        """
        # Get mesh data
        vertices = vis_geom.init_vverts
        faces = vis_geom.init_vfaces
        normals = vis_geom.init_vnormals if hasattr(vis_geom, "init_vnormals") else None
        uvs = (
            vis_geom.uvs
            if hasattr(vis_geom, "uvs") and vis_geom.uvs is not None
            else None
        )

        # Convert to numpy arrays
        if isinstance(vertices, torch.Tensor):
            vertices = vertices.cpu().numpy()
        if isinstance(faces, torch.Tensor):
            faces = faces.cpu().numpy()
        if normals is not None and isinstance(normals, torch.Tensor):
            normals = normals.cpu().numpy()
        if uvs is not None and isinstance(uvs, torch.Tensor):
            uvs = uvs.cpu().numpy()

        # Check data validity
        if vertices is None or len(vertices) == 0:
            return None
        if faces is None or len(faces) == 0:
            return None

        # Ensure vertices is 2D array format (n_vertices, 3)
        if vertices.ndim == 1:
            vertices = vertices.reshape(-1, 3)
        if faces.ndim == 1:
            faces = faces.reshape(-1, 3)

        # Get initial position and rotation (geom in link frame; no centroid correction to avoid wrong offset)
        init_pos, init_quat = self._get_init_transform(vis_geom)

        # Face indices must be 0-based and in [0, n_vertices-1]. Out-of-range causes stitching/disappearing in Unity.
        n_verts = len(vertices)
        if faces.max() >= n_verts or faces.min() < 0:
            print(
                f"[MeshDataCollector] Warning: geom {vis_geom.idx} has face indices out of [0,{n_verts - 1}] (min={faces.min()}, max={faces.max()}). Check 0-based vs 1-based."
            )
            faces = np.clip(faces, 0, n_verts - 1)

        # Convert to flat arrays (Unity JsonUtility requires)
        # Ensure all values are finite to avoid NaN/Infinity issues in Unity JsonUtility
        vertices_flat = self._ensure_finite_values(vertices.flatten().tolist())
        faces_flat = self._ensure_finite_values(faces.flatten().tolist())

        # Get color information
        color = self._get_geom_color(vis_geom, entity, link)

        geom_data = {
            "geom_idx": vis_geom.idx,
            "vertices": vertices_flat,
            "faces": faces_flat,
            "init_pos": init_pos,
            "init_quat": init_quat,
            "color": color,
        }

        # Get texture path (if texture exists)
        texture_path = self.texture_resolver.get_texture_path(vis_geom, entity, link)
        if texture_path:
            geom_data["texture_path"] = texture_path

        if normals is not None:
            if normals.ndim > 1:
                normals = normals.reshape(-1, 3)
            geom_data["normals"] = self._ensure_finite_values(normals.flatten().tolist())

        if uvs is not None:
            if uvs.ndim > 1:
                uvs = uvs.reshape(-1, 2)
            geom_data["uvs"] = self._ensure_finite_values(uvs.flatten().tolist())

        return geom_data

    def _ensure_finite_values(self, values: list) -> list:
        """
        Ensure all values in the list are finite (not NaN, Infinity, or -Infinity).
        Unity JsonUtility cannot parse NaN/Infinity values.

        Args:
            values: List of numeric values

        Returns:
            list: List with all non-finite values replaced with 0.0
        """
        return [0.0 if not np.isfinite(v) else v for v in values]

    def _get_init_transform(self, vis_geom) -> Tuple[list, list]:
        """Get geometry's initial position and rotation (geom in link frame; Genesis: Z-up, quat wxyz)."""
        init_pos = vis_geom.init_pos
        init_quat = vis_geom.init_quat

        if isinstance(init_pos, torch.Tensor):
            init_pos = init_pos.cpu().numpy()
        if isinstance(init_quat, torch.Tensor):
            init_quat = init_quat.cpu().numpy()

        # Handle batch dimension
        if hasattr(init_pos, "ndim") and init_pos.ndim > 1:
            init_pos = init_pos[0]
        if hasattr(init_quat, "ndim") and init_quat.ndim > 1:
            init_quat = init_quat[0]

        return (
            self._ensure_finite_values(init_pos.tolist() if hasattr(init_pos, "tolist") else list(init_pos)),
            self._ensure_finite_values(init_quat.tolist() if hasattr(init_quat, "tolist") else list(init_quat)),
        )

    def _get_geom_color(self, vis_geom, entity, link) -> list:
        """
        Get geometry color (RGBA)

        Priority: 1. vertex_colors 2. trimesh material 3. URDF file 4. vgeom._color
        """
        color = None

        # Method 1: Get from vertex_colors
        if hasattr(vis_geom, "vmesh") and hasattr(vis_geom.vmesh, "trimesh"):
            trimesh = vis_geom.vmesh.trimesh
            if hasattr(trimesh, "visual") and trimesh.visual.defined:
                visual = trimesh.visual
                if (
                    hasattr(visual, "vertex_colors")
                    and visual.vertex_colors is not None
                ):
                    vertex_colors = visual.vertex_colors
                    if len(vertex_colors) > 0:
                        if isinstance(vertex_colors, torch.Tensor):
                            vertex_colors = vertex_colors.cpu().numpy()
                        unique_colors = np.unique(vertex_colors, axis=0)
                        if len(unique_colors) > 0:
                            vertex_color = unique_colors[0]
                            if vertex_color.max() > 1.0:
                                vertex_color = vertex_color / 255.0
                            if len(vertex_color) < 4:
                                vertex_color = np.append(vertex_color[:3], [1.0])[:4]
                            color = vertex_color

        # Method 2: Get from trimesh visual material
        if (
            color is None
            and hasattr(vis_geom, "vmesh")
            and hasattr(vis_geom.vmesh, "trimesh")
        ):
            trimesh = vis_geom.vmesh.trimesh
            if hasattr(trimesh, "visual") and trimesh.visual.defined:
                visual = trimesh.visual
                if hasattr(visual, "material") and visual.material is not None:
                    if hasattr(visual.material, "main_color"):
                        main_color = visual.material.main_color
                        if main_color is not None:
                            if isinstance(main_color, torch.Tensor):
                                main_color = main_color.cpu().numpy()
                            if main_color.max() > 1.0:
                                main_color = main_color / 255.0
                            color = main_color

        # Method 3: Get from URDF file
        if color is None and hasattr(entity, "_morph"):
            morph = entity._morph
            if type(morph).__name__ == "URDF":
                urdf_color = self.urdf_material_resolver.get_material_color(
                    morph, link, vis_geom
                )
                if urdf_color is not None:
                    color = urdf_color

        # Method 4: Use vgeom._color (last resort)
        if color is None:
            color = vis_geom._color
            if isinstance(color, torch.Tensor):
                color = color.cpu().numpy()
            if hasattr(color, "ndim") and color.ndim > 1:
                color = color[0]

        # Special handling: plane white to gray
        if color is not None and hasattr(entity, "_morph"):
            morph = entity._morph
            morph_type_name = type(morph).__name__
            is_plane = False
            if morph_type_name == "URDF" and hasattr(morph, "file"):
                urdf_file = str(morph.file)
                if "plane" in urdf_file.lower():
                    is_plane = True
            if hasattr(link, "name") and link.name and "plane" in link.name.lower():
                is_plane = True

            if is_plane:
                color_rgb = color[:3] if len(color) >= 3 else color
                if np.allclose(color_rgb, [1.0, 1.0, 1.0], atol=0.1):
                    color = np.array([0.3, 0.3, 0.3, 1.0], dtype=np.float32)

        # Ensure color is 4-value array (RGBA)
        if len(color) < 4:
            color = np.append(color[:3], [1.0])[:4]

        return self._ensure_finite_values(color.tolist() if hasattr(color, "tolist") else list(color[:4]))

    def save_to_file(
        self, mesh_data: Dict[str, Any], output_dir: Optional[str] = None
    ) -> Tuple[str, str]:
        """
        Save mesh data to JSON file

        Args:
            mesh_data: Mesh data dictionary
            output_dir: Output directory (optional, defaults to unity_mesh_data)

        Returns:
            tuple: (file path, relative path)

        Raises:
            FileOperationError: Raised when file operation fails
        """
        try:
            if output_dir is None:
                output_dir = os.path.join(self.project_root, "unity_mesh_data")
            os.makedirs(output_dir, exist_ok=True)
            # Generate filename first so we only remove this entity's old file (multi-entity: do not clear whole dir)
            entity_idx = mesh_data["entity_idx"]
            entity_uid = mesh_data["entity_uid"]
            mesh_filename = f"entity_{entity_idx}_{entity_uid}.json"
            mesh_filepath = os.path.join(output_dir, mesh_filename)
            if os.path.isfile(mesh_filepath):
                try:
                    os.remove(mesh_filepath)
                except OSError:
                    pass

            # Save to file
            with open(mesh_filepath, "w", encoding="utf-8") as f:
                json.dump(mesh_data, f, ensure_ascii=False, indent=2)

            # Calculate relative path
            relative_path = os.path.relpath(mesh_filepath, self.project_root)
            relative_path = relative_path.replace("\\", "/")

            return mesh_filepath, relative_path

        except Exception as e:
            raise FileOperationError(
                f"Failed to save mesh data to file: {e}",
                file_path=output_dir,
                operation="write",
            ) from e

    def create_file_message(
        self, mesh_data: Dict[str, Any], file_path: str, relative_path: str
    ) -> Dict[str, Any]:
        """
        Create file path message (for sending to Unity)

        Args:
            mesh_data: Mesh data dictionary
            file_path: File absolute path
            relative_path: File relative path

        Returns:
            dict: File message dictionary
        """
        total_geoms = sum(len(link_data["geoms"]) for link_data in mesh_data["links"])

        return {
            "type": "mesh_data_file",
            "entity_idx": mesh_data["entity_idx"],
            "entity_uid": mesh_data["entity_uid"],
            "entity_name": mesh_data["entity_name"],
            "file_path": file_path,
            "file_path_relative": relative_path,
            "project_root": self.project_root,
            "total_links": len(mesh_data["links"]),
            "total_geoms": total_geoms,
        }


# Backward compatibility
MeshDataCollector = GenesisMeshCollector
