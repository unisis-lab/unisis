"""
Utility Functions

Helper functions for spatial calculations and common operations.
"""

import numpy as np
import torch
from typing import Union, Dict, Any


def get_entity_center(entity, scene, envs_idx=None):
    """
    Get the center point position of an entity.
    
    For rigid entities, returns the position of the base link.
    For other entity types, returns the center of mass or average position.
    
    Args:
        entity: Entity object
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        np.ndarray: 3D position vector [x, y, z]
    """
    if hasattr(entity, 'get_pos'):
        pos = entity.get_pos(envs_idx=envs_idx)
        # Convert to numpy if tensor
        if isinstance(pos, torch.Tensor):
            pos = pos.cpu().numpy()
        # Handle batch dimension
        if pos.ndim == 2:
            pos = pos[0]  # Take first environment
        return np.array(pos, dtype=np.float64)
    else:
        raise ValueError(f"Entity type {type(entity)} does not support get_pos()")


def get_entity_bounds(entity, scene, envs_idx=None):
    """
    Get the axis-aligned bounding box (AABB) of an entity.
    
    Args:
        entity: Entity object
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        dict: Dictionary with 'min' and 'max' keys, each containing [x, y, z]
    """
    if hasattr(entity, 'get_verts'):
        # Get vertices and compute AABB
        verts = entity.get_verts()
        if isinstance(verts, torch.Tensor):
            verts = verts.cpu().numpy()
        if verts.ndim == 3:
            verts = verts[0]  # Take first environment
        
        min_bounds = np.min(verts, axis=0)
        max_bounds = np.max(verts, axis=0)
        
        return {
            'min': np.array(min_bounds, dtype=np.float64),
            'max': np.array(max_bounds, dtype=np.float64)
        }
    elif hasattr(entity, 'links') and len(entity.links) > 0:
        # For rigid entities, use link bounds
        from unisis.engine.relations.distance import get_link_bounds
        bounds_list = []
        for link in entity.links:
            bounds = get_link_bounds(link, scene, envs_idx)
            bounds_list.append(bounds)
        
        if bounds_list:
            all_mins = np.array([b['min'] for b in bounds_list])
            all_maxs = np.array([b['max'] for b in bounds_list])
            return {
                'min': np.min(all_mins, axis=0),
                'max': np.max(all_maxs, axis=0)
            }
    
    # Fallback: use position as center, estimate size
    center = get_entity_center(entity, scene, envs_idx)
    # Default size estimate (could be improved)
    default_size = 0.1
    return {
        'min': center - default_size / 2,
        'max': center + default_size / 2
    }


def get_entity_size(entity, scene, envs_idx=None):
    """
    Get the size (dimensions) of an entity.
    
    Args:
        entity: Entity object
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        np.ndarray: 3D size vector [width, height, depth]
    """
    bounds = get_entity_bounds(entity, scene, envs_idx)
    size = bounds['max'] - bounds['min']
    return np.array(size, dtype=np.float64)


def project_point_to_entity(point, entity, scene, envs_idx=None):
    """
    Project a point to the surface of an entity.
    
    This is a simplified version that projects to the nearest point on the AABB.
    For more accurate projection, would need mesh information.
    
    Args:
        point: 3D point [x, y, z]
        entity: Entity object
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        np.ndarray: Projected point position [x, y, z]
    """
    point = np.array(point, dtype=np.float64)
    bounds = get_entity_bounds(entity, scene, envs_idx)
    
    # Clamp point to AABB bounds
    projected = np.clip(point, bounds['min'], bounds['max'])
    
    # Find closest face (simplified: use center as reference)
    center = (bounds['min'] + bounds['max']) / 2
    dist_to_faces = [
        abs(point[0] - bounds['min'][0]),  # Left face
        abs(point[0] - bounds['max'][0]),  # Right face
        abs(point[1] - bounds['min'][1]),  # Back face
        abs(point[1] - bounds['max'][1]),  # Front face
        abs(point[2] - bounds['min'][2]),  # Bottom face
        abs(point[2] - bounds['max'][2]),   # Top face
    ]
    
    # Project to closest face
    min_dist_idx = np.argmin(dist_to_faces)
    if min_dist_idx == 0:
        projected[0] = bounds['min'][0]
    elif min_dist_idx == 1:
        projected[0] = bounds['max'][0]
    elif min_dist_idx == 2:
        projected[1] = bounds['min'][1]
    elif min_dist_idx == 3:
        projected[1] = bounds['max'][1]
    elif min_dist_idx == 4:
        projected[2] = bounds['min'][2]
    else:
        projected[2] = bounds['max'][2]
    
    return projected


def get_link_bounds(link, scene, envs_idx=None):
    """
    Get the AABB bounds of a link.
    
    Args:
        link: RigidLink object
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        dict: Dictionary with 'min' and 'max' keys
    """
    if hasattr(link, 'get_verts'):
        verts = link.get_verts()
        if isinstance(verts, torch.Tensor):
            verts = verts.cpu().numpy()
        if verts.ndim == 3:
            verts = verts[0]
        
        min_bounds = np.min(verts, axis=0)
        max_bounds = np.max(verts, axis=0)
        
        return {
            'min': np.array(min_bounds, dtype=np.float64),
            'max': np.array(max_bounds, dtype=np.float64)
        }
    else:
        # Fallback: use link position
        pos = link.get_pos(envs_idx=envs_idx)
        if isinstance(pos, torch.Tensor):
            pos = pos.cpu().numpy()
        if pos.ndim == 2:
            pos = pos[0]
        
        default_size = 0.1
        return {
            'min': np.array(pos) - default_size / 2,
            'max': np.array(pos) + default_size / 2
        }
