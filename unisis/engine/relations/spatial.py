"""
Spatial Position Relationship Checks

Provides functions for checking spatial position relationships between objects:
- Above/Below relationships
- Beside relationships
- Alignment checks
All functions check spatial relationships at the current simulation state.
"""

import numpy as np
from typing import Union
from unisis.engine.relations.utils import get_entity_center, get_entity_bounds
from unisis.engine.relations.contact import is_contacting


def is_on_top(entity_a, entity_b, scene, vertical_tolerance=0.01, horizontal_tolerance=0.1, envs_idx=None):
    """
    Check if entity A is on top of entity B.
    
    This requires:
    1. A is above B (higher z-coordinate)
    2. A and B are in contact (or very close)
    3. A's horizontal projection overlaps with B's horizontal projection
    
    Args:
        entity_a: Entity A (the one that should be on top)
        entity_b: Entity B (the one that should be below)
        scene: Scene object
        vertical_tolerance: Vertical distance tolerance for contact
        horizontal_tolerance: Horizontal overlap tolerance
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if A is on top of B, False otherwise
    """
    # Get centers
    center_a = get_entity_center(entity_a, scene, envs_idx)
    center_b = get_entity_center(entity_b, scene, envs_idx)
    
    # Check vertical relationship: A should be above B
    if center_a[2] < center_b[2]:
        return False
    
    # Check if they are in contact or very close vertically
    vertical_distance = center_a[2] - center_b[2]
    
    # Get bounds for horizontal overlap check
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Check horizontal overlap (x and y axes)
    overlap_x = not (bounds_a['max'][0] < bounds_b['min'][0] - horizontal_tolerance or 
                     bounds_a['min'][0] > bounds_b['max'][0] + horizontal_tolerance)
    overlap_y = not (bounds_a['max'][1] < bounds_b['min'][1] - horizontal_tolerance or 
                     bounds_a['min'][1] > bounds_b['max'][1] + horizontal_tolerance)
    
    horizontal_overlap = overlap_x and overlap_y
    
    # Check if in contact or within vertical tolerance
    in_contact = is_contacting(entity_a, entity_b, scene, tolerance=vertical_tolerance, envs_idx=envs_idx)
    within_vertical_tolerance = vertical_distance <= vertical_tolerance + (
        bounds_a['max'][2] - bounds_a['min'][2]) / 2 + (bounds_b['max'][2] - bounds_b['min'][2]) / 2
    
    return horizontal_overlap and (in_contact or within_vertical_tolerance)


def is_below(entity_a, entity_b, scene, vertical_tolerance=0.01, horizontal_tolerance=0.1, envs_idx=None):
    """
    Check if entity A is below entity B.
    
    This is the inverse of is_on_top.
    
    Args:
        entity_a: Entity A (the one that should be below)
        entity_b: Entity B (the one that should be above)
        scene: Scene object
        vertical_tolerance: Vertical distance tolerance for contact
        horizontal_tolerance: Horizontal overlap tolerance
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if A is below B, False otherwise
    """
    return is_on_top(entity_b, entity_a, scene, vertical_tolerance, horizontal_tolerance, envs_idx)


def is_above(entity_a, entity_b, scene, min_distance=0.0, envs_idx=None):
    """
    Check if entity A is above entity B (does not require contact).
    
    Args:
        entity_a: Entity A (the one that should be above)
        entity_b: Entity B (the one that should be below)
        scene: Scene object
        min_distance: Minimum distance threshold (A must be at least this far above B)
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if A is above B by at least min_distance, False otherwise
    """
    center_a = get_entity_center(entity_a, scene, envs_idx)
    center_b = get_entity_center(entity_b, scene, envs_idx)
    
    # Check if A is above B
    vertical_distance = center_a[2] - center_b[2]
    
    # Get bounds to account for entity sizes
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Calculate actual separation (bottom of A to top of B)
    bottom_a = bounds_a['min'][2]
    top_b = bounds_b['max'][2]
    actual_separation = bottom_a - top_b
    
    return actual_separation >= min_distance


def is_beside(entity_a, entity_b, scene, axis='x', tolerance=0.1, envs_idx=None):
    """
    Check if entity A is beside entity B along a specified axis.
    
    Args:
        entity_a: Entity A
        entity_b: Entity B
        scene: Scene object
        axis: Axis to check ('x', 'y', or 'z')
        tolerance: Distance tolerance for "beside" relationship
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if A is beside B along the specified axis, False otherwise
    """
    center_a = get_entity_center(entity_a, scene, envs_idx)
    center_b = get_entity_center(entity_b, scene, envs_idx)
    
    # Map axis to index
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    if axis not in axis_map:
        raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'")
    
    axis_idx = axis_map[axis]
    
    # Get bounds for size consideration
    bounds_a = get_entity_bounds(entity_a, scene, envs_idx)
    bounds_b = get_entity_bounds(entity_b, scene, envs_idx)
    
    # Calculate distance along the specified axis
    distance = abs(center_a[axis_idx] - center_b[axis_idx])
    
    # Calculate size along the axis
    size_a = bounds_a['max'][axis_idx] - bounds_a['min'][axis_idx]
    size_b = bounds_b['max'][axis_idx] - bounds_b['min'][axis_idx]
    
    # Check if distance is within tolerance (accounting for sizes)
    max_separation = (size_a + size_b) / 2 + tolerance
    
    # Also check that they are not too far apart in other axes (for "beside" to make sense)
    other_axes = [i for i in range(3) if i != axis_idx]
    for other_axis in other_axes:
        other_distance = abs(center_a[other_axis] - center_b[other_axis])
        other_size_a = bounds_a['max'][other_axis] - bounds_a['min'][other_axis]
        other_size_b = bounds_b['max'][other_axis] - bounds_b['min'][other_axis]
        other_max_separation = (other_size_a + other_size_b) / 2 + tolerance
        
        # If too far apart in other axes, not "beside"
        if other_distance > other_max_separation:
            return False
    
    return distance <= max_separation
