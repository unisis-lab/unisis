"""
Command Router

Responsible for identifying and routing commands to corresponding handlers, unified management of command queue.
"""

import threading
from typing import List, Dict, Any, Tuple
from unisis.engine.commands.handler.handler import Handler


class Router:
    """
    Command Router - Responsible for identifying and routing commands to corresponding handlers
    
    Usage:
        router = Router()
        router.register_handler(ForceHandler())
        router.register_handler(EntityHandler())
        
        # Route command
        router.route(cmd)
        
        # Process pending commands
        router.process_pending(context)
    """
    
    def __init__(self):
        """Initialize router"""
        self.handlers: List[Handler] = []
        self.pending_commands: List[Tuple[Handler, dict]] = []
        self.command_lock = threading.Lock()
        self._has_command_data = False
    
    def register_handler(self, handler: Handler):
        """
        Register command handler
        
        Args:
            handler: Command handler instance
        """
        if handler not in self.handlers:
            self.handlers.append(handler)
            # Sort by priority (lower number = higher priority)
            self.handlers.sort(key=lambda h: h.priority)
            print(f"[Router] Registered command handler: {handler.command_type} (priority: {handler.priority})")
    
    def unregister_handler(self, handler: Handler):
        """
        Unregister command handler
        
        Args:
            handler: Handler instance to remove
        """
        if handler in self.handlers:
            self.handlers.remove(handler)
            print(f"[Router] Removed command handler: {handler.command_type}")
    
    def route(self, cmd: dict) -> bool:
        """
        Route command to corresponding handler
        
        Args:
            cmd: Command dictionary (parsed JSON from Unity)
            
        Returns:
            bool: Whether successfully routed to a handler
        """
        # Find handler that can handle this command in priority order
        for handler in self.handlers:
            if handler.can_handle(cmd):
                with self.command_lock:
                    self.pending_commands.append((handler, cmd))
                    self._has_command_data = True
                print(f"[Router] Command routed to handler: {handler.command_type}")
                return True
        
        # No handler found
        print(f"[Router] Warning: No handler found for command: {cmd}")
        return False
    
    def process_pending(self, context: Dict[str, Any]):
        """
        Process pending commands
        
        Args:
            context: Context dictionary, containing scene, entity_map, callbacks, etc.
        """
        if not self._has_command_data:
            return
        
        # Get pending commands (and clear queue)
        commands_to_process = []
        with self.command_lock:
            if not self.pending_commands:
                self._has_command_data = False
                return
            
            commands_to_process = self.pending_commands.copy()
            self.pending_commands.clear()
            self._has_command_data = False
        
        # Process each command
        for handler, cmd in commands_to_process:
            try:
                success = handler.handle(cmd, context)
                if not success:
                    print(f"[Router] Warning: Handler {handler.command_type} failed to process command")
            except Exception as e:
                print(f"[Router] Error: Handler {handler.command_type} raised exception while processing command: {e}")
                import traceback
                traceback.print_exc()
    
    def get_pending_count(self) -> int:
        """
        Get pending command count (for monitoring)
        
        Returns:
            int: Pending command count
        """
        with self.command_lock:
            return len(self.pending_commands)
    
    def clear_pending(self):
        """Clear pending command queue (for reset)"""
        with self.command_lock:
            self.pending_commands.clear()
            self._has_command_data = False

