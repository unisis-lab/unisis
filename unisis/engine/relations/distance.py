"""
Distance and Overlap Checks

Provides functions for calculating distances and checking overlaps between objects:
- Distance calculations
- Overlap detection
- Minimum distance calculations
All functions calculate distances/overlaps at the current simulation state.
"""

import numpy as np
from typing import Union
from unisis.engine.relations.utils import get_entity_center, get_entity_bounds


def get_distance(entity_a, entity_b, scene, use_centers=True, envs_idx=None):
    """
    Get the distance between two entities.
    
    Args:
        entity_a: First entity
        entity_b: Second entity
        scene: Scene object
        use_centers: If True, use center points; if False, use closest points
        envs_idx: Environment indices (optional)
        
    Returns:
        float: Distance between entities
    """
    if use_centers:
        center_a = get_entity_center(entity_a, scene, envs_idx)
        center_b = get_entity_center(entity_b, scene, envs_idx)
        distance = np.linalg.norm(center_a - center_b)
        return float(distance)
    else:
        # Use minimum distance
        return get_min_distance(entity_a, entity_b, scene, envs_idx=envs_idx)


def get_min_distance(entity_a, entity_b, scene, envs_idx=None):
    """
    Get the minimum distance between two entities (closest point pair).
    
    This uses AABB approximation. For more accurate results, would need mesh information.
    
    Args:
        entity_a: First entity
        entity_b: Second entity
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        float: Minimum distance between entities
    """
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Calculate closest points on AABBs
    closest_point_a = np.maximum(bounds_a['min'], np.minimum(bounds_a['max'], bounds_b['max']))
    closest_point_b = np.maximum(bounds_b['min'], np.minimum(bounds_b['max'], bounds_a['max']))
    
    # Swap if needed to get actual closest points
    for i in range(3):
        if bounds_a['max'][i] < bounds_b['min'][i]:
            closest_point_a[i] = bounds_a['max'][i]
            closest_point_b[i] = bounds_b['min'][i]
        elif bounds_b['max'][i] < bounds_a['min'][i]:
            closest_point_a[i] = bounds_a['min'][i]
            closest_point_b[i] = bounds_b['max'][i]
        else:
            # Overlap in this dimension
            overlap_min = max(bounds_a['min'][i], bounds_b['min'][i])
            overlap_max = min(bounds_a['max'][i], bounds_b['max'][i])
            closest_point_a[i] = (overlap_min + overlap_max) / 2
            closest_point_b[i] = (overlap_min + overlap_max) / 2
    
    distance = np.linalg.norm(closest_point_a - closest_point_b)
    return float(distance)


def is_overlapping(entity_a, entity_b, scene, tolerance=1e-5, envs_idx=None):
    """
    Check if two entities are overlapping.
    
    This uses AABB overlap check. For more accurate results, would need mesh information.
    
    Args:
        entity_a: First entity
        entity_b: Second entity
        scene: Scene object
        tolerance: Overlap tolerance
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if entities overlap, False otherwise
    """
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Check AABB overlap in all dimensions
    overlap_x = bounds_a['max'][0] >= bounds_b['min'][0] - tolerance and \
                bounds_a['min'][0] <= bounds_b['max'][0] + tolerance
    overlap_y = bounds_a['max'][1] >= bounds_b['min'][1] - tolerance and \
                bounds_a['min'][1] <= bounds_b['max'][1] + tolerance
    overlap_z = bounds_a['max'][2] >= bounds_b['min'][2] - tolerance and \
                bounds_a['min'][2] <= bounds_b['max'][2] + tolerance
    
    return overlap_x and overlap_y and overlap_z


def get_overlap_volume(entity_a, entity_b, scene, envs_idx=None):
    """
    Get the overlap volume between two entities.
    
    This uses AABB intersection. For more accurate results, would need mesh information.
    
    Args:
        entity_a: First entity
        entity_b: Second entity
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        float: Overlap volume (0 if no overlap)
    """
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Calculate intersection AABB
    intersection_min = np.maximum(bounds_a['min'], bounds_b['min'])
    intersection_max = np.minimum(bounds_a['max'], bounds_b['max'])
    
    # Check if there is any intersection
    if np.any(intersection_max < intersection_min):
        return 0.0
    
    # Calculate intersection volume
    intersection_size = intersection_max - intersection_min
    volume = np.prod(np.maximum(intersection_size, 0))
    
    return float(volume)
