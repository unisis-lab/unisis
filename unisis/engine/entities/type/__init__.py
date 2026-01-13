"""
Entity Type Recognition Module

Provides entity type recognition and shape parameter extraction functionality, supports primitive geometries and mesh types.
"""

from unisis.engine.entities.type.shape_type import ShapeType
from unisis.engine.entities.type.type_recognizer import TypeRecognizer

# Backward compatibility: keep old class names
EntityShapeType = ShapeType
EntityTypeRecognizer = TypeRecognizer

__all__ = ['ShapeType', 'TypeRecognizer', 'EntityShapeType', 'EntityTypeRecognizer']

