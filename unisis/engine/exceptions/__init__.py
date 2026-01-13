"""
Unisis Exception Module

Defines all business exception types for unified error handling.
"""

from unisis.engine.exceptions.base import UnisisError
from unisis.engine.exceptions.transport import (
    TransportError,
    PortInUseError,
    ConnectionError,
    SendDataError,
    ReceiveDataError,
    InvalidMessageError,
)
from unisis.engine.exceptions.server import (
    ServerError,
    StateCollectionError,
    EntityStateError,
    MeshDataError,
    MeshExportError,
    TextureResolveError,
    URDFParseError,
    FileOperationError,
)
from unisis.engine.exceptions.command import (
    CommandError,
    CommandRoutingError,
    CommandHandleError,
    InvalidCommandError,
    EntityNotFoundError,
)
from unisis.engine.exceptions.action import (
    ActionError,
    ActionNotFoundError,
    ActionExecutionError,
)
from unisis.engine.exceptions.entity import (
    EntityError,
    EntityCreationError,
    EntityTypeError,
)

__all__ = [
    # Base class
    'UnisisError',
    # Transport layer exceptions
    'TransportError',
    'PortInUseError',
    'ConnectionError',
    'SendDataError',
    'ReceiveDataError',
    'InvalidMessageError',
    # Server exceptions
    'ServerError',
    'StateCollectionError',
    'EntityStateError',
    'MeshDataError',
    'MeshExportError',
    'TextureResolveError',
    'URDFParseError',
    'FileOperationError',
    # Command processing exceptions
    'CommandError',
    'CommandRoutingError',
    'CommandHandleError',
    'InvalidCommandError',
    'EntityNotFoundError',
    # Action management exceptions
    'ActionError',
    'ActionNotFoundError',
    'ActionExecutionError',
    # Entity exceptions
    'EntityError',
    'EntityCreationError',
    'EntityTypeError',
]

