"""
Command Processing Exceptions

Defines command processing-related exception types.
"""

from unisis.engine.exceptions.base import UnisisError


class CommandError(UnisisError):
    """
    Command Exception Base Class
    
    All command processing-related exceptions should inherit from this class.
    """
    pass


class CommandRoutingError(CommandError):
    """
    Command Routing Exception
    
    Raised when unable to find suitable handler to route command.
    """
    
    def __init__(self, message: str, command: dict = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            command: Command dictionary (optional)
        """
        super().__init__(message, {'command': command})
        self.command = command


class CommandHandleError(CommandError):
    """
    Command Handling Exception
    
    Raised when handler fails to process command.
    """
    
    def __init__(self, message: str, handler_type: str = None, command: dict = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            handler_type: Handler type (optional)
            command: Command dictionary (optional)
        """
        super().__init__(message, {
            'handler_type': handler_type,
            'command': command
        })
        self.handler_type = handler_type
        self.command = command


class InvalidCommandError(CommandError):
    """
    Invalid Command Exception
    
    Raised when command format is invalid or required fields are missing.
    """
    
    def __init__(self, message: str, command: dict = None, missing_fields: list = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            command: Command dictionary (optional)
            missing_fields: Missing fields list (optional)
        """
        super().__init__(message, {
            'command': command,
            'missing_fields': missing_fields
        })
        self.command = command
        self.missing_fields = missing_fields


class EntityNotFoundError(CommandError):
    """
    Entity Not Found Exception
    
    Raised when entity specified in command does not exist.
    """
    
    def __init__(self, entity_idx: int, command: dict = None):
        """
        Initialize exception
        
        Args:
            entity_idx: Entity index
            command: Command dictionary (optional)
        """
        message = f"Entity {entity_idx} not found"
        super().__init__(message, {'entity_idx': entity_idx, 'command': command})
        self.entity_idx = entity_idx
        self.command = command

