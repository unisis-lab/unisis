"""
Entity Type Recognizer

Provides unified entity type recognition and shape parameter extraction functionality.
Primitive geometries use simple configuration dictionary, mesh types use list configuration.
"""

from typing import Any, Callable, Dict, Optional, Tuple

from unisis.engine.entities.type.shape_type import ShapeType


class TypeRecognizer:
    """
    Entity Type Recognizer

    Responsibilities:
    1. Recognize entity types (primitive geometries vs mesh types)
    2. Extract shape parameters (size, radius, etc.)
    3. Support extending custom type handlers

    Design principles:
    - Primitive geometries: Use simple configuration dictionary, no separate module needed
    - Mesh types: Use list configuration, determine if mesh type
    - Complex types: Support registering custom handlers (optional)
    """

    def __init__(self):
        """Initialize recognizer, register default types"""
        # Primitive geometry configuration: morph_type_name -> (shape_type_enum, extract_params_func)
        self._primitive_types: Dict[str, Tuple[ShapeType, Callable]] = {
            "Box": (ShapeType.BOX, self._extract_box_params),
            "Sphere": (ShapeType.SPHERE, self._extract_sphere_params),
            "Cylinder": (ShapeType.CYLINDER, self._extract_cylinder_params),
            "Plane": (ShapeType.PLANE, self._extract_plane_params),
        }

        # Mesh type list (types that need mesh data sent)
        # USD: gs.morphs.USD — same articulation/mesh pipeline as URDF for Unity sync
        self._mesh_types = ["MJCF", "URDF", "USD", "Drone", "Mesh"]

        # Robot types (special types in mesh types, need special handling)
        # USD: Isaac-style articulations (e.g. G1) must sync link poses like URDF/MJCF for Unity.
        self._robot_types = ["MJCF", "URDF", "USD"]

        # Custom type handlers (optional, for complex types)
        self._custom_handlers: Dict[str, Callable[[Any], Dict[str, Any]]] = {}

    def recognize(self, entity) -> Dict[str, Any]:
        """
        Recognize entity type and extract shape information

        Args:
            entity: Genesis entity object

        Returns:
            dict: Dictionary containing shape_type and shape_params
            {
                'shape_type': ShapeType,  # Shape type enumeration
                'shape_type_str': str,  # Shape type string (backward compatibility)
                'shape_params': dict,  # Shape parameters
                'is_mesh': bool,  # Whether is mesh type
                'is_robot': bool,  # Whether is robot type
            }
        """
        if not hasattr(entity, "_morph"):
            return {
                "shape_type": ShapeType.UNKNOWN,
                "shape_type_str": ShapeType.UNKNOWN.value,
                "shape_params": {},
                "is_mesh": False,
                "is_robot": False,
            }

        morph = entity._morph
        morph_type_name = type(morph).__name__

        # Check if mesh type
        is_mesh = morph_type_name in self._mesh_types
        is_robot = morph_type_name in self._robot_types

        # Check if there's a custom handler
        if morph_type_name in self._custom_handlers:
            handler = self._custom_handlers[morph_type_name]
            result = handler(morph)
            # Ensure returned is enumeration type
            if isinstance(result.get("shape_type"), str):
                result["shape_type"] = ShapeType.from_string(result["shape_type"])
            if "shape_type_str" not in result:
                result["shape_type_str"] = result["shape_type"].value
            result["is_mesh"] = is_mesh
            result["is_robot"] = is_robot
            return result

        # Check if primitive geometry
        if morph_type_name in self._primitive_types:
            shape_type, extract_func = self._primitive_types[morph_type_name]
            shape_params = extract_func(morph)
            return {
                "shape_type": shape_type,
                "shape_type_str": shape_type.value,  # Backward compatibility
                "shape_params": shape_params,
                "is_mesh": is_mesh,
                "is_robot": is_robot,
            }

        # Check if robot type (special type in mesh types)
        if is_robot:
            return {
                "shape_type": ShapeType.ROBOT,
                "shape_type_str": ShapeType.ROBOT.value,  # Backward compatibility
                "shape_params": {},  # Robot type parameters filled when sending mesh
                "is_mesh": True,
                "is_robot": True,
            }

        # Check if other mesh types
        if is_mesh:
            return {
                "shape_type": ShapeType.MESH,
                "shape_type_str": ShapeType.MESH.value,  # Backward compatibility
                "shape_params": {},
                "is_mesh": True,
                "is_robot": False,
            }

        # Unknown type
        return {
            "shape_type": ShapeType.UNKNOWN,
            "shape_type_str": ShapeType.UNKNOWN.value,  # Backward compatibility
            "shape_params": {},
            "is_mesh": False,
            "is_robot": False,
        }

    def is_mesh_entity(self, entity) -> bool:
        """
        Check if entity is mesh type

        Args:
            entity: Genesis entity object

        Returns:
            bool: Whether is mesh type
        """
        if not hasattr(entity, "_morph"):
            return False
        morph = entity._morph
        morph_type_name = type(morph).__name__
        return morph_type_name in self._mesh_types

    def register_primitive_type(
        self, morph_type_name: str, shape_type: ShapeType, extract_func: Callable
    ):
        """
        Register primitive geometry type

        Args:
            morph_type_name: Morph type name (e.g., 'Box', 'Sphere')
            shape_type: Shape type enumeration (e.g., ShapeType.BOX)
            extract_func: Parameter extraction function (morph) -> dict
        """
        self._primitive_types[morph_type_name] = (shape_type, extract_func)

    def register_mesh_type(self, morph_type_name: str):
        """
        Register mesh type

        Args:
            morph_type_name: Morph type name (e.g., 'CustomMesh')
        """
        if morph_type_name not in self._mesh_types:
            self._mesh_types.append(morph_type_name)

    def register_custom_handler(
        self, morph_type_name: str, handler: Callable[[Any], Dict[str, Any]]
    ):
        """
        Register custom type handler (for complex types)

        Args:
            morph_type_name: Morph type name
            handler: Handler function (morph) -> {'shape_type': str, 'shape_params': dict}
        """
        self._custom_handlers[morph_type_name] = handler

    # Primitive geometry parameter extraction functions

    def _extract_box_params(self, morph) -> Dict[str, Any]:
        """Extract Box parameters"""
        params = {}
        if hasattr(morph, "size"):
            params["size"] = list(morph.size)
        return params

    def _extract_sphere_params(self, morph) -> Dict[str, Any]:
        """Extract Sphere parameters"""
        params = {}
        if hasattr(morph, "radius"):
            params["radius"] = float(morph.radius)
        return params

    def _extract_cylinder_params(self, morph) -> Dict[str, Any]:
        """Extract Cylinder parameters"""
        params = {}
        if hasattr(morph, "radius"):
            params["radius"] = float(morph.radius)
        if hasattr(morph, "height"):
            params["height"] = float(morph.height)
        return params

    def _extract_plane_params(self, morph) -> Dict[str, Any]:
        """Extract Plane parameters"""
        params = {}
        if hasattr(morph, "plane_size"):
            plane_size = morph.plane_size
            if isinstance(plane_size, (list, tuple)):
                params["size"] = list(plane_size)
            else:
                params["size"] = float(plane_size)
        return params
