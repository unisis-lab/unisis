"""
Joint State and Angle Checks

Provides functions for checking joint states and angles:
- Get joint angles
- Check if joint is open/closed
- Get joint state information
All functions check joint states at the current simulation state.
"""

import numpy as np
import torch
from typing import Union, Dict, Any, Optional


def get_joint_angle(entity, joint_name, scene, envs_idx=None, degrees=False):
    """
    Get the current angle of a specified joint.
    
    Args:
        entity: Entity object (must be a RigidEntity with joints)
        joint_name: Name of the joint
        scene: Scene object
        envs_idx: Environment indices (optional)
        degrees: If True, return angle in degrees; if False, return in radians
        
    Returns:
        float: Joint angle (in radians or degrees)
    """
    if not hasattr(entity, 'get_joint'):
        raise ValueError(f"Entity type {type(entity)} does not support joints")
    
    try:
        joint = entity.get_joint(name=joint_name)
        if joint is None:
            raise ValueError(f"Joint '{joint_name}' not found in entity")
        
        # Get DOF index for the joint
        if hasattr(joint, 'dofs_idx_local') and len(joint.dofs_idx_local) > 0:
            dof_idx = joint.dofs_idx_local[0]
            
            # Get DOF position (which is the joint angle for revolute joints)
            if hasattr(entity, 'get_qpos'):
                qpos = entity.get_qpos(envs_idx=envs_idx)
                
                if isinstance(qpos, torch.Tensor):
                    qpos = qpos.cpu().numpy()
                
                # Handle batch dimension
                if qpos.ndim == 2:
                    qpos = qpos[0]  # Take first environment
                
                # Get the angle for this DOF
                if hasattr(joint, '_q_start'):
                    q_start = joint._q_start
                    if q_start < len(qpos):
                        angle = float(qpos[q_start])
                        
                        if degrees:
                            angle = np.degrees(angle)
                        
                        return angle
        else:
            # Try alternative method: get from solver directly
            if hasattr(entity, '_solver') and hasattr(entity._solver, 'get_dofs_position'):
                # This is more direct but requires knowing the DOF index
                raise NotImplementedError("Direct DOF access not yet implemented")
        
        raise ValueError(f"Could not retrieve angle for joint '{joint_name}'")
    except Exception as e:
        raise ValueError(f"Error getting joint angle: {e}")


def is_joint_open(entity, joint_name, scene, open_threshold=0.1, envs_idx=None, degrees=False):
    """
    Check if a joint is open (e.g., door, microwave door).
    
    Args:
        entity: Entity object
        joint_name: Name of the joint
        scene: Scene object
        open_threshold: Angle threshold (in radians or degrees) to consider joint "open"
        envs_idx: Environment indices (optional)
        degrees: If True, open_threshold is in degrees; if False, in radians
        
    Returns:
        bool: True if joint is open, False otherwise
    """
    try:
        angle = get_joint_angle(entity, joint_name, scene, envs_idx=envs_idx, degrees=degrees)
        
        # Convert threshold if needed
        if not degrees:
            threshold = open_threshold
        else:
            threshold = open_threshold
        
        return abs(angle) >= threshold
    except Exception as e:
        return False


def is_joint_closed(entity, joint_name, scene, closed_threshold=0.1, envs_idx=None, degrees=False):
    """
    Check if a joint is closed.
    
    Args:
        entity: Entity object
        joint_name: Name of the joint
        scene: Scene object
        closed_threshold: Angle threshold (in radians or degrees) to consider joint "closed"
        envs_idx: Environment indices (optional)
        degrees: If True, closed_threshold is in degrees; if False, in radians
        
    Returns:
        bool: True if joint is closed, False otherwise
    """
    try:
        angle = get_joint_angle(entity, joint_name, scene, envs_idx=envs_idx, degrees=degrees)
        
        # Convert threshold if needed
        if not degrees:
            threshold = closed_threshold
        else:
            threshold = closed_threshold
        
        return abs(angle) < threshold
    except Exception as e:
        return False


def get_joint_state(entity, joint_name, scene, envs_idx=None):
    """
    Get complete state information for a joint.
    
    Args:
        entity: Entity object
        joint_name: Name of the joint
        scene: Scene object
        envs_idx: Environment indices (optional)
        
    Returns:
        dict: Dictionary containing joint state information:
            - 'angle': Joint angle (radians)
            - 'angle_degrees': Joint angle (degrees)
            - 'velocity': Joint velocity (if available)
            - 'limit_lower': Lower limit (if available)
            - 'limit_upper': Upper limit (if available)
            - 'joint_type': Type of joint
    """
    if not hasattr(entity, 'get_joint'):
        raise ValueError(f"Entity type {type(entity)} does not support joints")
    
    try:
        joint = entity.get_joint(name=joint_name)
        if joint is None:
            raise ValueError(f"Joint '{joint_name}' not found in entity")
        
        state = {}
        
        # Get angle
        try:
            angle = get_joint_angle(entity, joint_name, scene, envs_idx=envs_idx, degrees=False)
            state['angle'] = angle
            state['angle_degrees'] = np.degrees(angle)
        except Exception:
            state['angle'] = None
            state['angle_degrees'] = None
        
        # Get velocity if available
        try:
            if hasattr(entity, 'get_qvel'):
                qvel = entity.get_qvel(envs_idx=envs_idx)
                if isinstance(qvel, torch.Tensor):
                    qvel = qvel.cpu().numpy()
                if qvel.ndim == 2:
                    qvel = qvel[0]
                
                if hasattr(joint, '_q_start'):
                    q_start = joint._q_start
                    if q_start < len(qvel):
                        state['velocity'] = float(qvel[q_start])
                    else:
                        state['velocity'] = None
                else:
                    state['velocity'] = None
            else:
                state['velocity'] = None
        except Exception:
            state['velocity'] = None
        
        # Get limits if available
        try:
            if hasattr(joint, 'dofs_limit'):
                limits = joint.dofs_limit
                if limits is not None:
                    if isinstance(limits, torch.Tensor):
                        limits = limits.cpu().numpy()
                    if limits.ndim > 0 and len(limits) > 0:
                        state['limit_lower'] = float(limits[0, 0]) if limits.ndim > 1 else float(limits[0])
                        state['limit_upper'] = float(limits[0, 1]) if limits.ndim > 1 else float(limits[1])
                    else:
                        state['limit_lower'] = None
                        state['limit_upper'] = None
                else:
                    state['limit_lower'] = None
                    state['limit_upper'] = None
            else:
                state['limit_lower'] = None
                state['limit_upper'] = None
        except Exception:
            state['limit_lower'] = None
            state['limit_upper'] = None
        
        # Get joint type
        try:
            if hasattr(joint, 'type'):
                state['joint_type'] = str(joint.type)
            else:
                state['joint_type'] = None
        except Exception:
            state['joint_type'] = None
        
        return state
    except Exception as e:
        raise ValueError(f"Error getting joint state: {e}")
