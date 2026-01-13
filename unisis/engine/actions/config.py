"""
Action Configuration

Defines action configuration information, including action index, target position, duration, etc.
"""

import numpy as np
from typing import Dict, Any, Optional, Callable


class Config:
    """
    Action Configuration Class
    
    Used to define configuration information for a single action.
    """
    
    def __init__(
        self,
        action_index: int,
        target_position: np.ndarray,
        name: str = "",
        duration: int = 200,
        control_type: str = "position",  # "position", "velocity", "force", "mixed"
        control_func: Optional[Callable] = None,
    ):
        """
        Initialize action configuration
        
        Args:
            action_index: Action index (for Unity recognition)
            target_position: Target position array (DOF positions)
            name: Action name (optional)
            duration: Action duration (in steps, default 200 steps)
            control_type: Control type ("position", "velocity", "force", "mixed")
            control_func: Custom control function (entity, motors_dof_idx, step) -> None (optional)
        """
        self.action_index = action_index
        self.target_position = target_position
        self.name = name or f"Action_{action_index}"
        self.duration = duration
        self.control_type = control_type
        self.control_func = control_func  # Custom control function (for complex actions)


class Set:
    """
    Action Set
    
    Manages multiple action configurations.
    """
    
    def __init__(self, actions: Optional[Dict[int, Config]] = None):
        """
        Initialize action set
        
        Args:
            actions: Action dictionary {action_index: Config}
        """
        self.actions: Dict[int, Config] = actions or {}
    
    def add_action(self, action: Config):
        """
        Add action
        
        Args:
            action: Config instance
        """
        self.actions[action.action_index] = action
    
    def get_action(self, action_index: int) -> Optional[Config]:
        """
        Get action configuration
        
        Args:
            action_index: Action index
            
        Returns:
            Config or None
        """
        return self.actions.get(action_index)
    
    def get_all_actions(self) -> Dict[int, Config]:
        """
        Get all actions
        
        Returns:
            Action dictionary
        """
        return self.actions.copy()

