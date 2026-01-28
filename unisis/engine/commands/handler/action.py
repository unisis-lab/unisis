"""
Action Control Command Handler

Handles action control commands from Unity, including auto-play, executing specified actions, etc.
"""

from typing import Any, Dict

from unisis.engine.commands.handler.handler import Handler


class ActionHandler(Handler):
    """
    Action Control Command Handler

    Handles action control commands from Unity, including:
    - auto_play: Auto-play
    - execute_action: Execute specified action
    - ik_mode: Enable/disable interactive IK mode
    """

    def __init__(self, interactive_ik_handler=None, plugin=None):
        """
        Initialize action handler

        Args:
            interactive_ik_handler: Reference to InteractiveIKHandler for IK control
            plugin: UnitySyncPlugin instance for sending commands
        """
        self.interactive_ik_handler = interactive_ik_handler
        self.plugin = plugin

    def can_handle(self, cmd: dict) -> bool:
        """Check if this is an action control command"""
        return cmd.get("command_type") in ["auto_play", "execute_action", "ik_mode"]

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle action control command

        Args:
            cmd: Command dictionary, containing command_type, enable, action_index, etc.
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        command_type = cmd.get("command_type", "")

        # Handle IK mode command
        if command_type == "ik_mode":
            enabled = cmd.get("enable", False)
            if self.interactive_ik_handler:
                self.interactive_ik_handler.set_enabled(enabled)

                # When enabling IK mode, send end-effector information to Unity
                if enabled and hasattr(
                    self.interactive_ik_handler, "end_effector_configs"
                ):
                    self._send_ik_end_effectors_info()
                elif not enabled:
                    # When disabling IK mode, send command to hide IK gizmos
                    self._send_ik_gizmos_command(False, [])

                print(
                    f"[ActionHandler] Interactive IK mode {'enabled' if enabled else 'disabled'}"
                )
                return True
            else:
                print(
                    "[ActionHandler] Warning: No InteractiveIKHandler provided for IK mode control"
                )
                return False

        # Handle other action commands
        callbacks = context.get("callbacks")

        # If there's a custom callback, use it
        if callbacks and "on_action_command" in callbacks:
            callbacks["on_action_command"](cmd)
            return True

        # Otherwise just log
        print(
            f"[ActionHandler] Received action control command: {command_type}, but no on_action_command callback provided"
        )
        return False

    def _send_ik_end_effectors_info(self):
        """Send information about IK end-effectors to Unity"""
        if not self.interactive_ik_handler or not hasattr(
            self.interactive_ik_handler, "end_effector_configs"
        ):
            return

        # Prepare end-effector information
        ee_info_list = []
        for i, config in enumerate(self.interactive_ik_handler.end_effector_configs):
            ee_info = {
                "entity_idx": config["entity_idx"],
                "link_name": config["link_name"],
                "color": self._get_color_for_ee(i),  # Assign colors based on index
            }
            ee_info_list.append(ee_info)

        # Send command to Unity via plugin
        ik_gizmos_cmd = {
            "command_type": "ik_gizmos",
            "enable": True,
            "end_effectors": ee_info_list,
        }

        if self.plugin:
            self.plugin.send_command(ik_gizmos_cmd)
            print(
                f"[ActionHandler] Sent IK gizmos command for {len(ee_info_list)} end-effectors"
            )
        else:
            print(
                f"[ActionHandler] Cannot send IK gizmos command - no plugin available"
            )

    def _send_ik_gizmos_command(self, enable: bool, end_effectors: list):
        """Send IK gizmos command to Unity"""
        ik_gizmos_cmd = {
            "command_type": "ik_gizmos",
            "enable": enable,
            "end_effectors": end_effectors,
        }

        if self.plugin:
            self.plugin.send_command(ik_gizmos_cmd)
            print(f"[ActionHandler] Sent IK gizmos command (enable={enable})")
        else:
            print(
                f"[ActionHandler] Cannot send IK gizmos command - no plugin available"
            )

    def _get_color_for_ee(self, index: int) -> str:
        """Get color name for end-effector based on index"""
        colors = ["red", "green", "blue", "orange", "purple", "yellow"]
        return colors[index % len(colors)]

    @property
    def priority(self) -> int:
        """Action control commands have medium priority"""
        return 2

    @property
    def command_type(self) -> str:
        return "action_command"
