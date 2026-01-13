"""
Action Management Exceptions

Defines action management-related exception types.
"""

from unisis.engine.exceptions.base import UnisisError


class ActionError(UnisisError):
    """
    Action Exception Base Class
    
    All action management-related exceptions should inherit from this class.
    """
    pass


class ActionNotFoundError(ActionError):
    """
    Action Not Found Exception
    
    Raised when specified action index does not exist.
    """
    
    def __init__(self, action_index: int, available_indices: list = None):
        """
        Initialize exception
        
        Args:
            action_index: Action index
            available_indices: Available action index list (optional)
        """
        message = f"Action index {action_index} does not exist"
        super().__init__(message, {
            'action_index': action_index,
            'available_indices': available_indices
        })
        self.action_index = action_index
        self.available_indices = available_indices


class ActionExecutionError(ActionError):
    """
    Action Execution Exception
    
    Raised when executing action fails.
    """
    
    def __init__(self, message: str, action_index: int = None, action_name: str = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            action_index: Action index (optional)
            action_name: Action name (optional)
        """
        super().__init__(message, {
            'action_index': action_index,
            'action_name': action_name
        })
        self.action_index = action_index
        self.action_name = action_name

