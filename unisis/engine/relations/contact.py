"""
Contact Relationship Checks

Provides functions for checking contact relationships between objects.
All functions check if objects are in contact at the current simulation state.
"""

import numpy as np
import torch
from typing import Optional, Dict, Any, Union


def is_contacting(entity_a, entity_b, scene, tolerance=1e-5, envs_idx=None):
    """
    Check if two entities are in contact.
    
    Args:
        entity_a: First entity object
        entity_b: Second entity object
        scene: Scene object
        tolerance: Contact tolerance (penetration threshold)
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if entities are in contact, False otherwise
    """
    if not hasattr(entity_a, 'get_contacts'):
        return False
    
    try:
        # Get contacts between entity_a and entity_b
        contacts = entity_a.get_contacts(with_entity=entity_b, exclude_self_contact=False)
        
        if contacts is None or len(contacts) == 0:
            return False
        
        # Check if there are any valid contacts
        if 'geom_a' in contacts:
            geom_a = contacts['geom_a']
            if isinstance(geom_a, torch.Tensor):
                geom_a = geom_a.cpu().numpy()
            
            # If there are any contacts, return True
            if len(geom_a) > 0:
                # Check penetration if available
                if 'penetration' in contacts:
                    penetration = contacts['penetration']
                    if isinstance(penetration, torch.Tensor):
                        penetration = penetration.cpu().numpy()
                    # Consider contact valid if penetration is within tolerance
                    valid_contacts = np.abs(penetration) <= tolerance
                    return np.any(valid_contacts)
                return True
        
        return False
    except Exception as e:
        # If get_contacts fails, return False
        return False


def is_contacting_link(link_a, link_b, scene, tolerance=1e-5, envs_idx=None):
    """
    Check if two links are in contact.
    
    Args:
        link_a: First link object
        link_b: Second link object
        scene: Scene object
        tolerance: Contact tolerance (penetration threshold)
        envs_idx: Environment indices (optional)
        
    Returns:
        bool: True if links are in contact, False otherwise
    """
    # Get parent entities
    entity_a = link_a.entity if hasattr(link_a, 'entity') else None
    entity_b = link_b.entity if hasattr(link_b, 'entity') else None
    
    if entity_a is None or entity_b is None:
        return False
    
    if not hasattr(entity_a, 'get_contacts'):
        return False
    
    try:
        # Get contacts between entities
        contacts = entity_a.get_contacts(with_entity=entity_b, exclude_self_contact=False)
        
        if contacts is None or len(contacts) == 0:
            return False
        
        # Check if any contact involves the specified links
        if 'link_a' in contacts and 'link_b' in contacts:
            link_a_idx = link_a.idx
            link_b_idx = link_b.idx
            
            link_a_array = contacts['link_a']
            link_b_array = contacts['link_b']
            
            if isinstance(link_a_array, torch.Tensor):
                link_a_array = link_a_array.cpu().numpy()
            if isinstance(link_b_array, torch.Tensor):
                link_b_array = link_b_array.cpu().numpy()
            
            # Check if any contact pair matches our links
            for i in range(len(link_a_array)):
                la = link_a_array[i]
                lb = link_b_array[i]
                
                # Check both orderings (A-B and B-A)
                if (la == link_a_idx and lb == link_b_idx) or (la == link_b_idx and lb == link_a_idx):
                    # Check penetration if available
                    if 'penetration' in contacts:
                        penetration = contacts['penetration']
                        if isinstance(penetration, torch.Tensor):
                            penetration = penetration.cpu().numpy()
                        if i < len(penetration):
                            if np.abs(penetration[i]) <= tolerance:
                                return True
                    else:
                        return True
        
        return False
    except Exception as e:
        return False


def get_contact_info(entity_a, entity_b, scene, envs_idx=None):
    """
    Get detailed contact information between two entities.
    
    Args:
        entity_a: First entity object
        entity_b: Second entity object
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        dict | None: Contact information dictionary, or None if no contact.
                    Contains keys: 'position', 'normal', 'force_a', 'force_b', 
                    'penetration', 'link_a', 'link_b', 'geom_a', 'geom_b'
    """
    if not hasattr(entity_a, 'get_contacts'):
        return None
    
    try:
        contacts = entity_a.get_contacts(with_entity=entity_b, exclude_self_contact=False)
        
        if contacts is None or len(contacts) == 0:
            return None
        
        # Extract first valid contact
        if 'geom_a' in contacts:
            geom_a = contacts['geom_a']
            if isinstance(geom_a, torch.Tensor):
                geom_a = geom_a.cpu().numpy()
            
            if len(geom_a) == 0:
                return None
            
            # Get first contact
            result = {}
            for key in ['position', 'normal', 'force_a', 'force_b', 'penetration', 
                       'link_a', 'link_b', 'geom_a', 'geom_b']:
                if key in contacts:
                    value = contacts[key]
                    if isinstance(value, torch.Tensor):
                        value = value.cpu().numpy()
                    
                    # Handle batch dimension
                    if value.ndim > 1:
                        value = value[0]  # Take first contact
                    
                    result[key] = value
            
            return result
        
        return None
    except Exception as e:
        return None


def get_contact_force(entity, link_idx=None, scene, envs_idx=None):
    """
    Get the total contact force on an entity or specific link.
    
    Args:
        entity: Entity object
        link_idx: Link index (local to entity). If None, returns total force on entity.
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        np.ndarray: 3D force vector [fx, fy, fz]
    """
    if hasattr(entity, 'get_links_net_contact_force'):
        try:
            forces = entity.get_links_net_contact_force(envs_idx=envs_idx)
            
            if isinstance(forces, torch.Tensor):
                forces = forces.cpu().numpy()
            
            if link_idx is not None:
                # Get force for specific link
                if forces.ndim == 2:
                    # (n_links, 3) -> get link_idx
                    if link_idx < forces.shape[0]:
                        return np.array(forces[link_idx], dtype=np.float64)
                elif forces.ndim == 3:
                    # (n_envs, n_links, 3) -> get first env, link_idx
                    if link_idx < forces.shape[1]:
                        return np.array(forces[0, link_idx], dtype=np.float64)
            else:
                # Sum forces over all links
                if forces.ndim == 2:
                    total_force = np.sum(forces, axis=0)
                elif forces.ndim == 3:
                    total_force = np.sum(forces[0], axis=0)
                else:
                    total_force = forces
                
                return np.array(total_force, dtype=np.float64)
        except Exception:
            pass
    
    # Fallback: return zero force
    return np.array([0.0, 0.0, 0.0], dtype=np.float64)
