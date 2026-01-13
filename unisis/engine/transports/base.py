"""
Unity Sync Transport Layer Abstract Interface

Defines unified network communication interface, supports multiple transport methods (TCP, gRPC, HTTP, etc.)
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional, Dict, Any


class Transport(ABC):
    """
    Network Transport Abstract Base Class, defines unified communication interface
    
    All transport implementations (TCP, gRPC, HTTP, etc.) need to implement this interface
    """
    
    @abstractmethod
    def start(self) -> bool:
        """
        Start server/connection
        
        Returns:
            bool: Whether startup was successful
        """
        pass
    
    @abstractmethod
    def stop(self):
        """Stop server/connection"""
        pass
    
    @abstractmethod
    def is_connected(self) -> bool:
        """
        Check if connected
        
        Returns:
            bool: Whether connected
        """
        pass
    
    @abstractmethod
    def send(self, data: str) -> bool:
        """
        Send data (async, add to queue)
        
        Args:
            data: Data to send (string, usually JSON)
            
        Returns:
            bool: Whether successfully added to send queue
        """
        pass
    
    @abstractmethod
    def set_receive_callback(self, callback: Optional[Callable[[dict], None]]):
        """
        Set receive data callback function
        
        Args:
            callback: Callback function, receives parsed JSON dictionary
        """
        pass
    
    @abstractmethod
    def set_connected_callback(self, callback: Optional[Callable[[], None]]):
        """
        Set connection success callback function
        
        Args:
            callback: Callback function, called when connection succeeds
        """
        pass
    
    @abstractmethod
    def set_disconnected_callback(self, callback: Optional[Callable[[], None]]):
        """
        Set disconnection callback function
        
        Args:
            callback: Callback function, called when disconnected
        """
        pass

