"""
Mesh collector: Genesis implementation of IMeshCollector.
"""

import json
import os
import tempfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from unisis.engine.data.collectors.base_collectors import IMeshCollector
from unisis.engine.data.collectors.mesh_chunker import MeshChunker
from unisis.engine.data.collectors.texture_staging import stage_texture_for_unity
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
        self,
        type_recognizer: TypeRecognizer,
        project_root: Optional[str] = None,
        enable_mesh_chunking: bool = True,
        max_vertices_per_chunk: int = 60000,
    ):
        """
        Initialize Mesh Data Collector

        Args:
            type_recognizer: Entity type recognizer
            project_root: Project root directory (optional, auto-detected if not provided)
            enable_mesh_chunking: Whether to automatically chunk large meshes (default True)
            max_vertices_per_chunk: Max vertices per chunk when chunking is enabled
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
        self.enable_mesh_chunking = enable_mesh_chunking
        self.mesh_chunker = (
            MeshChunker(max_vertices_per_chunk) if enable_mesh_chunking else None
        )

    @property
    def project_root(self) -> str:
        """Project root path for saving mesh files (IMeshCollector abstract)."""
        return self._project_root

    def is_mesh_entity(self, entity) -> bool:
        """Check if entity is mesh type"""
        return self.type_recognizer.is_mesh_entity(entity)

    def _collect_usd_mesh_aligning_physics(self, entity) -> Optional[Dict[str, Any]]:
        """
        For ``gs.morphs.USD``, Unity sync uses the same USD stage walk as Newton
        (``mesh_newton._collect_usd_mesh_from_file``): Genesis ``vgeoms`` after
        convexify/decimate can omit limbs or differ in materials; file-based extraction
        matches Isaac sidecars (Materials.usda, structured stage) and full visuals.
        """
        morph = getattr(entity, "_morph", None)
        if morph is None:
            return None
        try:
            import genesis as gs
        except ImportError:
            return None
        if not isinstance(morph, gs.morphs.USD):
            return None
        raw_path = getattr(morph, "file", None)
        if not raw_path:
            return None
        path = os.fspath(raw_path)
        if not os.path.isfile(path):
            return None
        try:
            from unisis.engine.data.collectors.mesh_newton import (
                _collect_usd_mesh_from_file,
                _reorder_mesh_links_by_backend_order,
                newton_usd_link_names_for_unity,
            )
        except ImportError:
            return None

        idx = int(getattr(entity, "idx", 0))
        uid = str(getattr(entity, "uid", "0"))
        md = _collect_usd_mesh_from_file(path, idx, uid)
        links = md.get("links") or []
        total_geoms = sum(len(ln.get("geoms") or []) for ln in links)
        if total_geoms == 0:
            return None

        # Same link order and link_idx / link_idx_local as Newton USD mesh (Newton ModelBuilder body
        # labels). Unity protocol is fixed; Genesis must not use a different idx_local scheme.
        backend_link_names: Optional[List[str]] = newton_usd_link_names_for_unity(path)
        if not backend_link_names and hasattr(entity, "links") and entity.links:
            sorted_links = sorted(
                list(entity.links),
                key=lambda L: (
                    int(getattr(L, "idx_local", 0)),
                    int(getattr(L, "idx", 0)),
                ),
            )
            backend_link_names = [
                (
                    link.name
                    if hasattr(link, "name")
                    else f"Link_{getattr(link, 'idx', 0)}"
                )
                for link in sorted_links
            ]
            print(
                "[GenesisMeshCollector] WARNING: newton_usd_link_names_for_unity failed; "
                "using Genesis idx_local order (Unity parity not guaranteed)."
            )

        md = _reorder_mesh_links_by_backend_order(md, backend_link_names)
        n_links = len(md.get("links") or [])
        n_geoms = sum(len(ln.get("geoms") or []) for ln in (md.get("links") or []))
        print(
            f"[GenesisMeshCollector] USD → Unity mesh (Newton link order / idx protocol): "
            f"{os.path.basename(path)}, links={n_links}, geoms={n_geoms}"
        )
        return md

    def _apply_chunking_to_mesh_data(self, mesh_data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the same large-mesh chunking as vgeom path (UInt32 / Unity limits)."""
        out = dict(mesh_data)
        new_links: List[Dict[str, Any]] = []
        for link in mesh_data.get("links") or []:
            link_copy = dict(link)
            geoms_out: List[Dict[str, Any]] = []
            for g in link.get("geoms") or []:
                geoms_out.extend(self._chunk_geom_if_needed(g))
            link_copy["geoms"] = geoms_out
            new_links.append(link_copy)
        out["links"] = new_links
        return out

    def collect_mesh_data(
        self,
        entity,
        link_color_overrides: Optional[Dict[tuple, List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Collect entity mesh data.

        Args:
            entity: Genesis entity object
            link_color_overrides: Optional (entity_idx, link_name) -> [r,g,b,a],
                overrides geom color for matching links.

        Returns:
            dict: Mesh data dictionary, containing links, geoms, etc.

        Raises:
            MeshExportError: Raised when collection fails
        """
        try:
            usd_mesh = self._collect_usd_mesh_aligning_physics(entity)
            if usd_mesh is not None:
                # Match Newton USD path: no geom chunking (Unity + Newton proven contract).
                return usd_mesh

            mesh_data = {
                "type": "mesh_data",
                "entity_idx": entity.idx,
                "entity_uid": str(entity.uid),
                "entity_name": f"Entity_{entity.idx}",
                "links": [],
            }
            overrides = link_color_overrides or {}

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
                        geom_data = self._collect_geom_data(
                            vis_geom, entity, link, overrides
                        )
                        if geom_data:
                            # Auto-chunk large meshes if enabled
                            if self.enable_mesh_chunking:
                                geom_chunks = self._chunk_geom_if_needed(geom_data)
                                link_mesh_data["geoms"].extend(geom_chunks)
                            else:
                                link_mesh_data["geoms"].append(geom_data)
                    except Exception as e:
                        print(
                            f"[MeshDataCollector] Failed to get mesh data for vis_geom {vis_geom.idx}: {e}"
                        )
                        continue

                # Always append link (even with no geoms) so Unity can create all link nodes for sensor/camera attachment (e.g. right_finger, left_finger)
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

    def _collect_geom_data(
        self,
        vis_geom,
        entity,
        link,
        link_color_overrides: Optional[Dict[tuple, List[float]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Collect data for a single geometry.

        Convention: vertices stay in geom-local frame. For free Mesh entities, init_* are
        exported as identity and state sync sends the visual world pose (COM∘init) so Unity
        matches Genesis without depending on geom init_quat. URDF/robots keep real init_*.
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

        # Get initial position and rotation (geom in link frame; Genesis: Z-up, quat wxyz).
        init_pos, init_quat = self._get_init_transform(vis_geom)

        # Free Mesh bodies: Genesis stores a principal-axis init_quat that cancels with the
        # COM entity quat. Unity state sync will send the *visual* pose instead, so export
        # identity init and keep geom-local verts (do not bake — baking + visual pose would
        # double-rotate). Robots keep real init under articulated links.
        morph = getattr(entity, "_morph", None) or getattr(entity, "morph", None)
        if morph is not None and type(morph).__name__ == "Mesh":
            init_pos = [0.0, 0.0, 0.0]
            init_quat = [1.0, 0.0, 0.0, 0.0]

        # Face indices must be 0-based and in [0, n_vertices-1].
        # Do not clamp invalid values because it silently corrupts topology.
        n_verts = len(vertices)
        face_min = int(faces.min())
        face_max = int(faces.max())
        if face_min < 0 or face_max >= n_verts:
            # Common migration case: 1-based indices.
            if face_min >= 1 and face_max <= n_verts:
                print(
                    f"[MeshDataCollector] Info: geom {vis_geom.idx} detected 1-based face indices, converting to 0-based."
                )
                faces = faces - 1
            else:
                raise MeshExportError(
                    (
                        f"Invalid face indices for geom {vis_geom.idx}: "
                        f"min={face_min}, max={face_max}, vertex_count={n_verts}. "
                        "Refusing to clamp invalid topology."
                    ),
                    entity_idx=entity.idx,
                )

        # Convert to flat arrays (Unity JsonUtility requires)
        # Ensure all values are finite to avoid NaN/Infinity issues in Unity JsonUtility
        vertices_flat = self._ensure_finite_values(vertices.flatten().tolist())
        faces_flat = self._ensure_finite_values(faces.flatten().tolist())

        # Get color information (override from link_color_overrides if set)
        color = self._get_geom_color(
            vis_geom, entity, link, link_color_overrides=link_color_overrides
        )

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
        if self._is_collision_proxy_vgeom(vis_geom, texture_path=texture_path):
            return None
        if self._is_opaque_world_backdrop_vgeom(
            vis_geom, link, texture_path=texture_path
        ):
            return None
        if texture_path:
            staged = stage_texture_for_unity(self.project_root, texture_path)
            geom_data["texture_path"] = staged or texture_path

        if geom_data.get("texture_path"):
            n_verts = len(vertices)
            n_uv_verts = 0
            if uvs is not None:
                uvs_arr = uvs.reshape(-1, 2) if uvs.ndim > 1 else uvs.reshape(-1, 2)
                n_uv_verts = len(uvs_arr)
            needs_box_uvs = uvs is None or n_uv_verts != n_verts
            if not needs_box_uvs and hasattr(entity, "_morph"):
                if type(entity._morph).__name__ == "MJCF":
                    from unisis.engine.data.resolvers.mjcf_texture import (
                        mjcf_geom_uses_cube_texture,
                    )

                    needs_box_uvs = mjcf_geom_uses_cube_texture(
                        entity._morph, vis_geom, link, self.project_root
                    )
            if needs_box_uvs:
                uvs = self._generate_box_uvs(vertices)

        if normals is not None:
            if normals.ndim > 1:
                normals = normals.reshape(-1, 3)
            geom_data["normals"] = self._ensure_finite_values(
                normals.flatten().tolist()
            )

        if uvs is not None:
            if uvs.ndim > 1:
                uvs = uvs.reshape(-1, 2)
            geom_data["uvs"] = self._ensure_finite_values(uvs.flatten().tolist())

        return geom_data

    def _chunk_geom_if_needed(self, geom_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Check if geom needs chunking and split if necessary.

        Returns:
            List of geom_data dicts (length 1 if no chunking needed)
        """
        vertex_count = len(geom_data["vertices"]) // 3

        if not self.mesh_chunker.should_chunk(vertex_count):
            return [geom_data]

        print(
            f"[MeshDataCollector] Auto-chunking geom {geom_data['geom_idx']} "
            f"(vertices={vertex_count} > {self.mesh_chunker.max_vertices})"
        )

        # Prepare data for chunker
        vertices = np.array(geom_data["vertices"], dtype=np.float32).reshape(-1, 3)
        faces = np.array(geom_data["faces"], dtype=np.int32).reshape(-1, 3)

        normals = None
        if "normals" in geom_data and geom_data["normals"]:
            normals = np.array(geom_data["normals"], dtype=np.float32).reshape(-1, 3)

        uvs = None
        if "uvs" in geom_data and geom_data["uvs"]:
            uvs = np.array(geom_data["uvs"], dtype=np.float32).reshape(-1, 2)

        # Chunk
        chunks = self.mesh_chunker.chunk_mesh(vertices, faces, normals, uvs)

        # Build geom_data list
        result = []
        original_idx = geom_data["geom_idx"]

        for i, chunk in enumerate(chunks):
            new_geom = geom_data.copy()
            new_geom["vertices"] = self._ensure_finite_values(
                chunk["vertices"].flatten().tolist()
            )
            new_geom["faces"] = self._ensure_finite_values(
                chunk["faces"].flatten().tolist()
            )

            if chunk["normals"] is not None:
                new_geom["normals"] = self._ensure_finite_values(
                    chunk["normals"].flatten().tolist()
                )
            else:
                new_geom.pop("normals", None)

            if chunk["uvs"] is not None:
                new_geom["uvs"] = self._ensure_finite_values(
                    chunk["uvs"].flatten().tolist()
                )
            else:
                new_geom.pop("uvs", None)

            # Modify geom_idx to distinguish chunks
            if len(chunks) > 1:
                new_geom["geom_idx"] = (
                    original_idx * 1000 + i
                )  # e.g., 2 -> 2000, 2001, 2002...

            vcount = len(new_geom["vertices"]) // 3
            fcount = len(new_geom["faces"]) // 3
            print(
                f"[MeshDataCollector]   Chunk {i}/{len(chunks)}: "
                f"geom_idx={new_geom['geom_idx']}, vertices={vcount}, faces={fcount}"
            )

            result.append(new_geom)

        return result

    @staticmethod
    def _is_collision_proxy_vgeom(
        vis_geom, *, texture_path: Optional[str] = None
    ) -> bool:
        """Skip semi-transparent MuJoCo collision hulls that cover real textured visuals."""
        if texture_path:
            return False

        color = getattr(vis_geom, "_color", None)
        if color is not None:
            try:
                alpha = float(color[3]) if len(color) >= 4 else 1.0
            except (TypeError, IndexError, ValueError):
                alpha = 1.0
            if alpha < 0.95:
                return True

        vmesh = getattr(vis_geom, "vmesh", None)
        metadata = getattr(vmesh, "metadata", None) if vmesh is not None else None
        mesh_path = metadata.get("mesh_path") if isinstance(metadata, dict) else None
        if mesh_path:
            return False

        verts = getattr(vis_geom, "init_vverts", None)
        if verts is None:
            return False
        if isinstance(verts, torch.Tensor):
            n_verts = int(verts.shape[0])
        else:
            n_verts = len(verts)
        return n_verts <= 12

    @staticmethod
    def _is_opaque_world_backdrop_vgeom(
        vis_geom, link, *, texture_path: Optional[str] = None
    ) -> bool:
        """Skip large untextured world-link shells that paint over table/props in Unity."""
        if texture_path:
            return False
        link_name = str(
            getattr(link, "name", None) or getattr(link, "link_name", "") or ""
        )
        if link_name.lower() != "world":
            return False
        verts = getattr(vis_geom, "init_vverts", None)
        if verts is None:
            return False
        if isinstance(verts, torch.Tensor):
            n_verts = int(verts.shape[0])
        else:
            n_verts = len(verts)
        return n_verts > 5000

    @staticmethod
    def _generate_box_uvs(vertices: np.ndarray) -> np.ndarray:
        """Planar UVs from AABB when MJCF/STL assets have textures but no authored UVs."""
        v = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        vmin = v.min(axis=0)
        vmax = v.max(axis=0)
        size = np.maximum(vmax - vmin, 1e-6)
        vn = (v - vmin) / size
        u = vn[:, 0]
        w = vn[:, 2] if v.shape[1] >= 3 else vn[:, 1]
        return np.column_stack([u, w]).astype(np.float32)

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
            self._ensure_finite_values(
                init_pos.tolist() if hasattr(init_pos, "tolist") else list(init_pos)
            ),
            self._ensure_finite_values(
                init_quat.tolist() if hasattr(init_quat, "tolist") else list(init_quat)
            ),
        )

    def _get_geom_color(
        self,
        vis_geom,
        entity,
        link,
        link_color_overrides: Optional[Dict[tuple, List[float]]] = None,
    ) -> list:
        """
        Get geometry color (RGBA).

        Priority: overrides → vertex_colors (SO101 per-visual) → trimesh material →
        URDF match-by-mesh → vgeom._color. Do not prefer _color first: Genesis often
        leaves it white even when URDF materials painted vertex_colors correctly.
        """
        overrides = link_color_overrides or {}
        link_name = link.name if hasattr(link, "name") else f"Link_{link.idx}"
        key = (entity.idx, link_name)
        if key in overrides:
            c = list(overrides[key])
            return self._ensure_finite_values((c + [1.0] * 4)[:4])

        color = None

        # Method 1: vertex_colors (Genesis applies URDF materials here for SO101)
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

        # Method 2: trimesh material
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

        # Method 3: URDF match-by-mesh (not first visual on the link)
        if color is None and hasattr(entity, "_morph"):
            morph = entity._morph
            if type(morph).__name__ == "URDF":
                urdf_color = self.urdf_material_resolver.get_material_color(
                    morph, link, vis_geom
                )
                if urdf_color is not None:
                    color = urdf_color

        # Method 4: vgeom._color last (often default white)
        if color is None:
            raw = getattr(vis_geom, "_color", None)
            if raw is not None:
                color = raw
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

        return self._ensure_finite_values(
            color.tolist() if hasattr(color, "tolist") else list(color[:4])
        )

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

            # Atomic write to avoid Unity reading a partially-written file.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output_dir,
                prefix=f".{mesh_filename}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                json.dump(mesh_data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
                tmp_path = f.name
            os.replace(tmp_path, mesh_filepath)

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
