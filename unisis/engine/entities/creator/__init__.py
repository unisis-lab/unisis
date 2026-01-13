"""
Entity Creation Module

Provides remote entity creation functionality, supports pre-created entity pool management and automatic creation logic.
"""

from unisis.engine.entities.creator.creator import Creator
from unisis.engine.entities.creator.pool import Pool, PoolConfig

# Backward compatibility: keep old class names
EntityCreator = Creator
EntityPool = Pool
EntityPoolConfig = PoolConfig

__all__ = [
    "Creator",
    "Pool",
    "PoolConfig",
    "EntityCreator",
    "EntityPool",
    "EntityPoolConfig",
]
