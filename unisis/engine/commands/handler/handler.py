"""
Command Handler Abstract Interface

Defines unified command handling interface, all command handlers need to implement this interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class Handler(ABC):
    """
    Command Handler Abstract Base Class
    
    All command handlers need to inherit from this class and implement corresponding methods.
    Handler is responsible for:
    1. Determining if it can handle a command (can_handle)
    2. Handling the command (handle)
    3. Defining priority (priority)
    """
    
    @abstractmethod
    def can_handle(self, cmd: dict) -> bool:
        """
        Determine if this command can be handled
        
        Args:
            cmd: Command dictionary (parsed JSON from Unity)
            
        Returns:
            bool: True if can handle, False otherwise
        """
        pass
    
    @abstractmethod
    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle command
        
        Args:
            cmd: Command dictionary
            context: Context dictionary, containing:
                - scene: Genesis Scene object
                - entity_map: Entity index mapping dictionary {entity_idx: entity}
                - callbacks: Callback function dictionary (optional)
                - Other custom context data
        
        Returns:
            bool: Whether handling was successful
        """
        pass
    
    @property
    @abstractmethod
    def priority(self) -> int:
        """
        Return priority (lower number = higher priority)
        
        Recommended priorities:
        - 1-10: System-level commands (e.g., force commands, need immediate response)
        - 11-20: Control-level commands (e.g., action control)
        - 21-30: Operation-level commands (e.g., entity operations)
        - 31+: Custom commands
        
        Returns:
            int: Priority value
        """
        pass
    
    @property
    @abstractmethod
    def command_type(self) -> str:
        """
        Return command type name (for logging and debugging)
        
        Returns:
            str: Command type name
        """
        pass

