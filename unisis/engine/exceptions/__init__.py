"""
Unisis Exception Module

Defines all business exception types for unified error handling.
"""

from unisis.engine.exceptions.action import (ActionError, ActionExecutionError,
                                             ActionNotFoundError)
from unisis.engine.exceptions.base import UnisisError
from unisis.engine.exceptions.command import (CommandError, CommandHandleError,
                                              CommandRoutingError,
                                              EntityNotFoundError,
                                              InvalidCommandError)
from unisis.engine.exceptions.entity import (EntityCreationError, EntityError,
                                             EntityTypeError)
from unisis.engine.exceptions.server import (EntityStateError,
                                             FileOperationError, MeshDataError,
                                             MeshExportError, ServerError,
                                             StateCollectionError,
                                             TextureResolveError,
                                             URDFParseError)
from unisis.engine.exceptions.transport import (ConnectionError,
                                                InvalidMessageError,
                                                PortInUseError,
                                                ReceiveDataError,
                                                SendDataError, TransportError)

__all__ = [
    # Base class
    "UnisisError",
    # Transport layer exceptions
    "TransportError",
    "PortInUseError",
    "ConnectionError",
    "SendDataError",
    "ReceiveDataError",
    "InvalidMessageError",
    # Server exceptions
    "ServerError",
    "StateCollectionError",
    "EntityStateError",
    "MeshDataError",
    "MeshExportError",
    "TextureResolveError",
    "URDFParseError",
    "FileOperationError",
    # Command processing exceptions
    "CommandError",
    "CommandRoutingError",
    "CommandHandleError",
    "InvalidCommandError",
    "EntityNotFoundError",
    # Action management exceptions
    "ActionError",
    "ActionNotFoundError",
    "ActionExecutionError",
    # Entity exceptions
    "EntityError",
    "EntityCreationError",
    "EntityTypeError",
]
