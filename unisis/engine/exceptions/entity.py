"""
Entity Exceptions

Defines entity-related exception types.
"""

from unisis.engine.exceptions.base import UnisisError


class EntityError(UnisisError):
    """
    Entity Exception Base Class
    
    All entity-related exceptions should inherit from this class.
    """
    pass


class EntityCreationError(EntityError):
    """
    Entity Creation Exception
    
    Raised when creating entity fails.
    """
    
    def __init__(self, message: str, entity_type: str = None, config: dict = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            entity_type: Entity type (optional)
            config: Configuration dictionary (optional)
        """
        super().__init__(message, {
            'entity_type': entity_type,
            'config': config
        })
        self.entity_type = entity_type
        self.config = config


class EntityTypeError(EntityError):
    """
    Entity Type Recognition Exception
    
    Raised when recognizing entity type fails.
    """
    
    def __init__(self, message: str, entity_idx: int = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            entity_idx: Entity index (optional)
        """
        super().__init__(message, {'entity_idx': entity_idx})
        self.entity_idx = entity_idx

