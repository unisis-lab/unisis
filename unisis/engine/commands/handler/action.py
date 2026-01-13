"""
Action Control Command Handler

Handles action control commands from Unity, including auto-play, executing specified actions, etc.
"""

from typing import Dict, Any
from unisis.engine.commands.handler.handler import Handler


class ActionHandler(Handler):
    """
    Action Control Command Handler
    
    Handles action control commands from Unity, including:
    - auto_play: Auto-play
    - execute_action: Execute specified action
    """
    
    def can_handle(self, cmd: dict) -> bool:
        """Check if this is an action control command"""
        return cmd.get('command_type') in ['auto_play', 'execute_action']
    
    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle action control command
        
        Args:
            cmd: Command dictionary, containing command_type, enable, action_index, etc.
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        callbacks = context.get('callbacks')
        
        # If there's a custom callback, use it
        if callbacks and 'on_action_command' in callbacks:
            callbacks['on_action_command'](cmd)
            return True
        
        # Otherwise just log
        command_type = cmd.get('command_type', '')
        print(f"[ActionHandler] Received action control command: {command_type}, but no on_action_command callback provided")
        return False
    
    @property
    def priority(self) -> int:
        """Action control commands have medium priority"""
        return 2
    
    @property
    def command_type(self) -> str:
        return "action_command"

