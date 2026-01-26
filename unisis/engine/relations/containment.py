"""
Containment Relationship Checks

Provides functions for checking containment relationships between objects:
- Inside/Contains relationships
- Partial containment
All functions check containment relationships at the current simulation state.
"""

import numpy as np
from typing import Union
from unisis.engine.relations.utils import get_entity_bounds, get_entity_center


def is_inside(entity_a, entity_b, scene, tolerance=0.01, envs_idx=None):
    """
    Check if entity A is inside entity B.
    
    This uses AABB (Axis-Aligned Bounding Box) check by default.
    For more accurate results, would need mesh information.
    
    Args:
        entity_a: Entity A (the one that should be inside)
        entity_b: Entity B (the container)
        scene: Scene object
        tolerance: Boundary tolerance
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if A is inside B, False otherwise
    """
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Check if A's bounds are completely within B's bounds (with tolerance)
    # All corners of A should be inside B
    a_min = bounds_a['min'] - tolerance
    a_max = bounds_a['max'] + tolerance
    
    b_min = bounds_b['min']
    b_max = bounds_b['max']
    
    # Check if A is completely inside B
    inside = np.all(a_min >= b_min) and np.all(a_max <= b_max)
    
    return bool(inside)


def contains(entity_a, entity_b, scene, tolerance=0.01, envs_idx=None):
    """
    Check if entity A contains entity B.
    
    This is the inverse of is_inside.
    
    Args:
        entity_a: Entity A (the container)
        entity_b: Entity B (the one that should be inside)
        scene: Scene object
        tolerance: Boundary tolerance
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if A contains B, False otherwise
    """
    return is_inside(entity_b, entity_a, scene, tolerance, envs_idx)


def is_partially_inside(entity_a, entity_b, scene, overlap_ratio=0.5, envs_idx=None):
    """
    Check if entity A is partially inside entity B.
    
    This checks if at least overlap_ratio of A's volume is inside B.
    Currently uses AABB approximation.
    
    Args:
        entity_a: Entity A (the one that should be partially inside)
        entity_b: Entity B (the container)
        scene: Scene object
        overlap_ratio: Minimum overlap ratio threshold (0.0 to 1.0)
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if at least overlap_ratio of A is inside B, False otherwise
    """
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Calculate intersection AABB
    intersection_min = np.maximum(bounds_a['min'], bounds_b['min'])
    intersection_max = np.minimum(bounds_a['max'], bounds_b['max'])
    
    # Check if there is any intersection
    if np.any(intersection_max < intersection_min):
        return False
    
    # Calculate volumes
    a_size = bounds_a['max'] - bounds_a['min']
    a_volume = np.prod(np.maximum(a_size, 0))
    
    intersection_size = intersection_max - intersection_min
    intersection_volume = np.prod(np.maximum(intersection_size, 0))
    
    if a_volume == 0:
        return False
    
    # Calculate overlap ratio
    actual_overlap_ratio = intersection_volume / a_volume
    
    return actual_overlap_ratio >= overlap_ratio
