"""
Entity Module

Provides entity creation and type recognition functionality.
"""

from unisis.engine.entities.creator import Creator, Pool, PoolConfig, EntityCreator, EntityPool, EntityPoolConfig
from unisis.engine.entities.type import ShapeType, TypeRecognizer, EntityShapeType, EntityTypeRecognizer

__all__ = [
    'Creator', 'Pool', 'PoolConfig',
    'EntityCreator', 'EntityPool', 'EntityPoolConfig',
    'ShapeType', 'TypeRecognizer',
    'EntityShapeType', 'EntityTypeRecognizer',
]

