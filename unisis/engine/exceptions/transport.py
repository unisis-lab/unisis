"""
Transport Layer Exceptions

Defines transport layer-related exception types.
"""

from unisis.engine.exceptions.base import UnisisError


class TransportError(UnisisError):
    """
    Transport Layer Exception Base Class

    All transport layer-related exceptions should inherit from this class.
    """

    pass


class PortInUseError(TransportError):
    """
    Port In Use Exception

    Raised when attempting to bind a port that is already in use by another program.
    """

    def __init__(self, port: int, host: str = "127.0.0.1"):
        """
        Initialize exception

        Args:
            port: Port number in use
            host: Server address
        """
        message = f"Port {port} is already in use, please close other programs or use another port"
        super().__init__(message, {"port": port, "host": host})
        self.port = port
        self.host = host


class ConnectionError(TransportError):
    """
    Connection Exception

    Raised when connection fails or disconnects.
    """

    def __init__(self, message: str, host: str = None, port: int = None):
        """
        Initialize exception

        Args:
            message: Error message
            host: Server address (optional)
            port: Server port (optional)
        """
        super().__init__(message, {"host": host, "port": port})
        self.host = host
        self.port = port


class SendDataError(TransportError):
    """
    Send Data Exception

    Raised when sending data fails.
    """

    def __init__(self, message: str, data_size: int = None, reason: str = None):
        """
        Initialize exception

        Args:
            message: Error message
            data_size: Data size (bytes, optional)
            reason: Specific cause of send failure (e.g. "Unity not connected")
        """
        details = {"data_size": data_size}
        if reason is not None:
            details["reason"] = reason
        super().__init__(message, details)
        self.data_size = data_size
        self.reason = reason


class ReceiveDataError(TransportError):
    """
    Receive Data Exception

    Raised when receiving data fails.
    """

    def __init__(self, message: str):
        """
        Initialize exception

        Args:
            message: Error message
        """
        super().__init__(message)


class InvalidMessageError(TransportError):
    """
    Invalid Message Exception

    Raised when received message format is invalid (e.g., JSON parsing fails).
    """

    def __init__(self, message: str, raw_data: str = None):
        """
        Initialize exception

        Args:
            message: Error message
            raw_data: Raw data (optional)
        """
        super().__init__(message, {"raw_data": raw_data[:100] if raw_data else None})
        self.raw_data = raw_data
