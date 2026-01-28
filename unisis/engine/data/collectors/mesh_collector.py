"""
Mesh data collector for extracting mesh information from entities.
"""

import json
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple


class MeshDataCollector:
    """Collects mesh data from simulation entities."""

    def __init__(self, entity_type_recognizer: Optional[Any] = None):
        """
        Initialize mesh collector.

        Args:
            entity_type_recognizer: Optional entity type recognizer
        """
        self.entity_type_recognizer = entity_type_recognizer

    def is_mesh_entity(self, entity: Any) -> bool:
        """
        Check if entity is a mesh type (MJCF/URDF/Drone, etc.).

        Args:
            entity: Genesis entity object

        Returns:
            True if entity is a mesh type, False otherwise
        """
        entity_type = getattr(entity, "type", None)

        # Check for mesh-based entity types
        mesh_types = ["mjcf", "urdf", "mesh", "drone", "humanoid"]
        if entity_type in mesh_types:
            return True

        # Check for mesh indicators
        has_links = hasattr(entity, "links")
        has_morph = hasattr(entity, "morph")

        return has_links or has_morph

    def collect_mesh_data(self, entity: Any) -> Dict[str, Any]:
        """
        Collect mesh data from entity.

        Args:
            entity: Genesis entity object

        Returns:
            Dictionary containing mesh data
        """
        mesh_data = {
            "entity_id": getattr(entity, "idx", None),
            "entity_type": getattr(entity, "type", "unknown"),
            "links": [],
        }

        # Check if entity has links (MJCF/URDF style)
        if hasattr(entity, "links") and entity.links is not None:
            mesh_data["links"] = self._collect_link_data(entity.links)

        # Check if entity has morph (primitive geometry)
        elif hasattr(entity, "morph") and entity.morph is not None:
            morph_data = self._collect_morph_data(entity.morph)
            mesh_data["links"] = [
                {
                    "link_name": "root",
                    "geoms": [morph_data],
                }
            ]

        return mesh_data

    def _collect_link_data(self, links: Any) -> List[Dict[str, Any]]:
        """
        Collect data from all links.

        Args:
            links: Genesis links object

        Returns:
            List of link data dictionaries
        """
        link_data_list = []

        try:
            # Iterate through links
            for link_name in dir(links):
                if link_name.startswith("_"):
                    continue

                link = getattr(links, link_name)
                if not hasattr(link, "geoms"):
                    continue

                link_data = {
                    "link_name": link_name,
                    "geoms": [],
                }

                # Collect geometries for this link
                if hasattr(link, "geoms") and link.geoms is not None:
                    for geom_name in dir(link.geoms):
                        if geom_name.startswith("_"):
                            continue

                        geom = getattr(link.geoms, geom_name, None)
                        if geom is None:
                            continue

                        geom_data = self._collect_geom_data(geom)
                        if geom_data:
                            link_data["geoms"].append(geom_data)

                if link_data["geoms"]:
                    link_data_list.append(link_data)

        except Exception as e:
            print(f"[MeshCollector] Failed to collect link data: {e}")

        return link_data_list

    def _collect_geom_data(self, geom: Any) -> Optional[Dict[str, Any]]:
        """
        Collect geometry data.

        Args:
            geom: Genesis geometry object

        Returns:
            Geometry data dictionary or None
        """
        try:
            geom_type = getattr(geom, "type", "unknown")

            geom_data = {
                "geom_name": getattr(geom, "name", "unnamed"),
                "geom_type": geom_type,
            }

            # Collect type-specific data
            if geom_type == "box":
                geom_data["size"] = self._get_geom_param(geom, "size", [1.0, 1.0, 1.0])
            elif geom_type == "sphere":
                geom_data["radius"] = self._get_geom_param(geom, "radius", 0.5)
            elif geom_type == "cylinder":
                geom_data["radius"] = self._get_geom_param(geom, "radius", 0.5)
                geom_data["height"] = self._get_geom_param(geom, "height", 1.0)
            elif geom_type == "capsule":
                geom_data["radius"] = self._get_geom_param(geom, "radius", 0.5)
                geom_data["height"] = self._get_geom_param(geom, "height", 1.0)
            elif geom_type == "mesh":
                # For mesh type, store morph info
                morph = getattr(geom, "morph", None)
                if morph is not None:
                    geom_data["morph_type"] = getattr(morph, "type", "unknown")

            return geom_data

        except Exception as e:
            print(f"[MeshCollector] Failed to collect geom data: {e}")
            return None

    def _collect_morph_data(self, morph: Any) -> Dict[str, Any]:
        """
        Collect morph data for primitive geometries.

        Args:
            morph: Genesis morph object

        Returns:
            Morph data dictionary
        """
        try:
            morph_type = getattr(morph, "type", "unknown")

            morph_data = {
                "geom_name": "primitive",
                "geom_type": morph_type,
            }

            if morph_type == "box":
                size = getattr(morph, "size", [1.0, 1.0, 1.0])
                morph_data["size"] = (
                    list(size) if hasattr(size, "__iter__") else [size, size, size]
                )
            elif morph_type == "sphere":
                morph_data["radius"] = getattr(morph, "radius", 0.5)
            elif morph_type == "cylinder":
                morph_data["radius"] = getattr(morph, "radius", 0.5)
                morph_data["height"] = getattr(morph, "height", 1.0)
            elif morph_type == "plane":
                morph_data["size"] = getattr(morph, "size", [1.0, 1.0])

            return morph_data

        except Exception as e:
            print(f"[MeshCollector] Failed to collect morph data: {e}")
            return {"geom_name": "primitive", "geom_type": "unknown"}

    def _get_geom_param(self, geom: Any, param_name: str, default: Any = None) -> Any:
        """
        Get geometry parameter with proper type conversion.

        Args:
            geom: Genesis geometry object
            param_name: Parameter name
            default: Default value if parameter not found

        Returns:
            Parameter value
        """
        try:
            value = getattr(geom, param_name, default)
            if hasattr(value, "cpu"):
                value = value.cpu()
            if hasattr(value, "numpy"):
                value = value.numpy()
            if hasattr(value, "flatten"):
                value = value.flatten()
            if hasattr(value, "tolist"):
                value = value.tolist()
            return value
        except Exception:
            return default

    def save_to_file(
        self, mesh_data: Dict[str, Any], base_dir: str = "meshes"
    ) -> Tuple[str, str]:
        """
        Save mesh data to JSON file.

        Args:
            mesh_data: Mesh data dictionary
            base_dir: Base directory for saving files

        Returns:
            Tuple of (full_path, relative_path)
        """
        # Create directory if not exists
        os.makedirs(base_dir, exist_ok=True)

        # Generate unique filename
        entity_id = mesh_data.get("entity_id", "unknown")
        filename = f"mesh_{entity_id}_{uuid.uuid4().hex[:8]}.json"
        filepath = os.path.join(base_dir, filename)
        relative_path = filename

        # Save to file
        with open(filepath, "w") as f:
            json.dump(mesh_data, f, indent=2)

        return filepath, relative_path

    def create_file_message(
        self, mesh_data: Dict[str, Any], file_path: str, relative_path: str
    ) -> Dict[str, Any]:
        """
        Create file message for sending to Unity.

        Args:
            mesh_data: Mesh data dictionary
            file_path: Full path to file
            relative_path: Relative path for sending

        Returns:
            File message dictionary
        """
        return {
            "type": "mesh_file",
            "file_path": relative_path,
            "entity_id": mesh_data.get("entity_id"),
            "entity_type": mesh_data.get("entity_type"),
            "num_links": len(mesh_data.get("links", [])),
        }
