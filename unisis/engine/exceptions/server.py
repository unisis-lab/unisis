"""
Server Exceptions

Defines server-related exception types.
"""

from unisis.engine.exceptions.base import UnisisError


class ServerError(UnisisError):
    """
    Server Exception Base Class
    
    All server-related exceptions should inherit from this class.
    """
    pass


class StateCollectionError(ServerError):
    """
    State Collection Exception
    
    Raised when collecting scene state fails.
    """
    
    def __init__(self, message: str, frame_id: int = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            frame_id: Frame ID (optional)
        """
        super().__init__(message, {'frame_id': frame_id})
        self.frame_id = frame_id


class EntityStateError(ServerError):
    """
    Entity State Retrieval Exception
    
    Raised when retrieving entity state fails.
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


class MeshDataError(ServerError):
    """
    Mesh Data Exception Base Class
    
    All Mesh data-related exceptions should inherit from this class.
    """
    pass


class MeshExportError(MeshDataError):
    """
    Mesh Export Exception
    
    Raised when exporting Mesh data fails.
    """
    
    def __init__(self, message: str, entity_idx: int = None, entity_uid: str = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            entity_idx: Entity index (optional)
            entity_uid: Entity UID (optional)
        """
        super().__init__(message, {'entity_idx': entity_idx, 'entity_uid': entity_uid})
        self.entity_idx = entity_idx
        self.entity_uid = entity_uid


class TextureResolveError(ServerError):
    """
    Texture Path Resolution Exception
    
    Raised when resolving texture path fails.
    """
    
    def __init__(self, message: str, entity_idx: int = None, link_name: str = None, geom_idx: int = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            entity_idx: Entity index (optional)
            link_name: Link name (optional)
            geom_idx: Geometry index (optional)
        """
        super().__init__(message, {
            'entity_idx': entity_idx,
            'link_name': link_name,
            'geom_idx': geom_idx
        })
        self.entity_idx = entity_idx
        self.link_name = link_name
        self.geom_idx = geom_idx


class URDFParseError(ServerError):
    """
    URDF File Parsing Exception
    
    Raised when parsing URDF file fails.
    """
    
    def __init__(self, message: str, urdf_path: str = None, link_name: str = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            urdf_path: URDF file path (optional)
            link_name: Link name (optional)
        """
        super().__init__(message, {'urdf_path': urdf_path, 'link_name': link_name})
        self.urdf_path = urdf_path
        self.link_name = link_name


class FileOperationError(ServerError):
    """
    File Operation Exception
    
    Raised when file operations (read, write, create directory, etc.) fail.
    """
    
    def __init__(self, message: str, file_path: str = None, operation: str = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            file_path: File path (optional)
            operation: Operation type (optional, e.g., 'read', 'write', 'create')
        """
        super().__init__(message, {'file_path': file_path, 'operation': operation})
        self.file_path = file_path
        self.operation = operation

