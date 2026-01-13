"""
Entity Shape Type Enumeration

Defines all supported entity shape types, using enumeration to improve type safety and readability.
"""

from enum import Enum


class ShapeType(Enum):
    """
    Entity Shape Type Enumeration
    
    Primitive geometries:
    - BOX: Cube
    - SPHERE: Sphere
    - CYLINDER: Cylinder
    - PLANE: Plane
    
    Mesh types:
    - ROBOT: Robot (MJCF/URDF)
    - MESH: Other mesh types
    
    Unknown type:
    - UNKNOWN: Unknown type
    """
    
    # Primitive geometries
    BOX = "box"
    SPHERE = "sphere"
    CYLINDER = "cylinder"
    PLANE = "plane"
    
    # Mesh types
    ROBOT = "robot"
    MESH = "mesh"
    
    # Unknown type
    UNKNOWN = "unknown"
    
    @classmethod
    def from_string(cls, value: str) -> 'ShapeType':
        """
        Create enumeration value from string
        
        Args:
            value: Shape type string (e.g., 'box', 'sphere')
            
        Returns:
            ShapeType: Corresponding enumeration value, returns UNKNOWN if not found
        """
        value_lower = value.lower()
        for shape_type in cls:
            if shape_type.value == value_lower:
                return shape_type
        return cls.UNKNOWN
    
    def __str__(self) -> str:
        """Return string representation of enumeration value"""
        return self.value

