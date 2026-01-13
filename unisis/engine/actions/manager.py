"""
Action Manager

Provides robot action management functionality, including action configuration, execution, auto-play, etc.
"""

from typing import Any, Callable, Dict, Optional

import numpy as np

from unisis.engine.actions.config import Config, Set


class Manager:
    """
    Action Manager

    Provides robot action management functionality, including:
    - Action configuration management
    - Action execution control
    - Auto-play management
    - Unity action command synchronization
    """

    def __init__(self, action_set: Optional[Set] = None):
        """
        Initialize action manager

        Args:
            action_set: Action set (optional, creates empty set if not provided)
        """
        self.action_set = action_set or Set()

        # Action control state
        self.auto_play_enabled = True  # Auto-play enabled by default
        self.current_action_override = (
            None  # Current override action index (None means use auto-play)
        )
        self.action_override_steps = 0  # Remaining steps for action override

        # Auto-play related
        self.auto_play_cycle_step = 0  # Current step within cycle
        self.auto_play_cycle_length = 1000  # Auto-play cycle length (in steps)
        self.auto_play_actions = []  # Auto-play action sequence (executed in order)
        self.auto_play_action_durations = []  # Duration for each action

    def add_action(self, action: Config):
        """
        Add action configuration

        Args:
            action: Config instance
        """
        self.action_set.add_action(action)
        print(
            f"[Manager] Added action: index={action.action_index}, name={action.name}"
        )

    def set_auto_play_sequence(self, action_indices: list, cycle_length: int = 1000):
        """
        Set auto-play sequence

        Args:
            action_indices: Action index list (executed in order)
            cycle_length: Cycle length (in steps, default 1000)
        """
        self.auto_play_actions = action_indices
        self.auto_play_cycle_length = cycle_length

        # Calculate duration for each action (evenly distributed)
        if len(action_indices) > 0:
            duration_per_action = cycle_length // len(action_indices)
            self.auto_play_action_durations = [duration_per_action] * len(
                action_indices
            )
        else:
            self.auto_play_action_durations = []

        print(
            f"[Manager] Set auto-play sequence: {action_indices}, cycle length: {cycle_length}"
        )

    def get_action_command_callback(self) -> Callable[[Dict[str, Any]], None]:
        """
        Get on_action_command callback function

        This callback function can be passed to UnitySyncPlugin.process_commands() callbacks parameter

        Returns:
            Callable: on_action_command callback function
        """
        return self._handle_action_command

    def _handle_action_command(self, cmd: Dict[str, Any]):
        """
        Handle action control command (internal callback function)

        Args:
            cmd: Command dictionary (received from Unity)
        """
        command_type = cmd.get("command_type", "")

        if command_type == "auto_play":
            # Auto-play control
            enable = cmd.get("enable", True)
            self.auto_play_enabled = enable
            self.current_action_override = None  # Clear action override
            self.action_override_steps = 0
            print(f"[Manager] ✓✓✓ Auto-play: {'enabled' if enable else 'disabled'}")

        elif command_type == "execute_action":
            # Immediately execute specified action
            action_index = cmd.get("action_index", 1)
            print(
                f"[Manager] Received execute action command: action_index={action_index}"
            )

            action = self.action_set.get_action(action_index)
            if action:
                self.current_action_override = action_index
                self.action_override_steps = action.duration
                print(
                    f"[Manager] ✓✓✓ Immediately executing action {action_index} ({action.name}), will execute for {action.duration} steps"
                )
            else:
                print(
                    f"[Manager] Warning: Invalid action index: {action_index}, valid range: {list(self.action_set.actions.keys())}"
                )

    def update(self, step: int):
        """
        Update action manager state (called every step)

        Args:
            step: Current step number
        """
        # Update action override steps
        if self.action_override_steps > 0:
            self.action_override_steps -= 1
            if self.action_override_steps <= 0:
                self.current_action_override = None

        # Update auto-play cycle step
        if self.auto_play_enabled:
            self.auto_play_cycle_step = step % self.auto_play_cycle_length

    def get_current_action(self) -> Optional[int]:
        """
        Get current action index that should be executed

        Returns:
            Action index, or None if none
        """
        # If there's an action override, prioritize override action
        if self.current_action_override is not None:
            return self.current_action_override

        # If auto-play is enabled, return action from auto-play sequence
        if self.auto_play_enabled and len(self.auto_play_actions) > 0:
            return self._get_auto_play_action()

        return None

    def _get_auto_play_action(self) -> Optional[int]:
        """
        Get action from auto-play sequence based on current cycle step

        Returns:
            Action index
        """
        if not self.auto_play_actions or not self.auto_play_action_durations:
            return None

        accumulated_steps = 0
        for i, action_index in enumerate(self.auto_play_actions):
            duration = (
                self.auto_play_action_durations[i]
                if i < len(self.auto_play_action_durations)
                else 200
            )
            if self.auto_play_cycle_step < accumulated_steps + duration:
                return action_index
            accumulated_steps += duration

        # If beyond all actions, return last action
        return self.auto_play_actions[-1] if self.auto_play_actions else None

    def execute_action(self, entity, motors_dof_idx: list, action_index: int) -> bool:
        """
        Execute specified action

        Args:
            entity: Robot entity object
            motors_dof_idx: Motor DOF index list
            action_index: Action index

        Returns:
            bool: Whether execution was successful
        """
        action = self.action_set.get_action(action_index)
        if not action:
            return False

        try:
            # If there's a custom control function, use it
            if action.control_func:
                action.control_func(entity, motors_dof_idx, self.action_override_steps)
            else:
                # Use default control logic
                if action.control_type == "position":
                    entity.control_dofs_position(action.target_position, motors_dof_idx)
                elif action.control_type == "velocity":
                    entity.control_dofs_velocity(action.target_position, motors_dof_idx)
                elif action.control_type == "force":
                    entity.control_dofs_force(action.target_position, motors_dof_idx)
                elif action.control_type == "mixed":
                    # Mixed control requires custom function
                    print(f"[Manager] Warning: Mixed control requires control_func")
                    return False
                else:
                    print(
                        f"[Manager] Warning: Unknown control type: {action.control_type}"
                    )
                    return False

            return True
        except Exception as e:
            print(f"[Manager] Failed to execute action: {e}")
            import traceback

            traceback.print_exc()
            return False

    def apply_control(self, entity, motors_dof_idx: list):
        """
        Apply current action control (called in main loop)

        Args:
            entity: Robot entity object
            motors_dof_idx: Motor DOF index list
        """
        action_index = self.get_current_action()
        if action_index is not None:
            self.execute_action(entity, motors_dof_idx, action_index)
