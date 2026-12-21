"""
Command Router

Responsible for identifying and routing commands to corresponding handlers, unified management of command queue.
"""
import logging
import threading
from typing import Any, Dict, List, Tuple

from unisis.engine.commands.handler.handler import Handler

logger = logging.getLogger(__name__)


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
            logger.info(f"[Router] Registered command handler: {handler.command_type} (priority: {handler.priority})")

    def unregister_handler(self, handler: Handler):
        """
        Unregister command handler

        Args:
            handler: Handler instance to remove
        """
        if handler in self.handlers:
            self.handlers.remove(handler)
            logger.info(f"[Router] Removed command handler: {handler.command_type}")

    def route(self, cmd: dict) -> bool:
        """
        Route command to corresponding handler(s)

        Note: Multiple handlers can handle the same command (e.g., EntityHandler updates position,
        TargetTrackingHandler tracks it). All matching handlers will be added to the queue.

        Args:
            cmd: Command dictionary (parsed JSON from Unity)

        Returns:
            bool: Whether successfully routed to at least one handler
        """
        routed = False
        # Find all handlers that can handle this command (in priority order)
        for handler in self.handlers:
            if handler.can_handle(cmd):
                with self.command_lock:
                    self.pending_commands.append((handler, cmd))
                    self._has_command_data = True
                cmd_type = cmd.get("command_type", "")
                if cmd_type == "spring_drag":
                    logger.info(f"[Router] spring_drag phase={cmd.get('phase')} entity={cmd.get('entity_idx')}")
                else:
                    logger.debug(f"[Router] Command routed to handler: {handler.command_type}")
                routed = True

        if not routed:
            # No handler found
            logger.warning(f"[Router] Warning: No handler found for command: {cmd}")

        return routed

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

        # Matching handlers run in priority order; a command may have multiple handlers.
        for handler, cmd in commands_to_process:
            try:
                success = handler.handle(cmd, context)
                if not success:
                    logger.warning(f"[Router] Warning: Handler {handler.command_type} failed to process command")
            except Exception as e:
                logger.error(f"[Router] Error: Handler {handler.command_type} raised exception while processing command: {e}")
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
