"""
Command Handler Module

Provides implementations of various command handlers.
"""

from unisis.engine.commands.handler.action import ActionHandler
from unisis.engine.commands.handler.camera_sensor_pose import CameraSensorPoseHandler
from unisis.engine.commands.handler.entity import EntityHandler
from unisis.engine.commands.handler.force import ForceHandler
from unisis.engine.commands.handler.handler import Handler
from unisis.engine.commands.handler.interactive_ik import InteractiveIKHandler
from unisis.engine.commands.handler.joint import JointHandler
from unisis.engine.commands.handler.reset_scene import ResetSceneHandler
from unisis.engine.commands.handler.spring_drag import SpringDragHandler
from unisis.engine.commands.handler.target_tracking import TargetTrackingHandler
from unisis.engine.commands.handler.teleop_key import TeleopKeyHandler

# Backward compatibility: keep old class names
CommandHandler = Handler
ForceCommandHandler = ForceHandler
EntityCommandHandler = EntityHandler
ActionCommandHandler = ActionHandler
JointCommandHandler = JointHandler

__all__ = [
    "Handler",
    "ForceHandler",
    "EntityHandler",
    "ActionHandler",
    "JointHandler",
    "TargetTrackingHandler",
    "InteractiveIKHandler",
    "SpringDragHandler",
    "ResetSceneHandler",
    "CameraSensorPoseHandler",
    "TeleopKeyHandler",
    "CommandHandler",
    "ForceCommandHandler",
    "EntityCommandHandler",
    "ActionCommandHandler",
    "JointCommandHandler",
]
