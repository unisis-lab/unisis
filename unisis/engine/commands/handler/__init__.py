"""
Command Handler Module

Provides implementations of various command handlers.
"""

from unisis.engine.commands.handler.action import ActionHandler
from unisis.engine.commands.handler.entity import EntityHandler
from unisis.engine.commands.handler.force import ForceHandler
from unisis.engine.commands.handler.handler import Handler
from unisis.engine.commands.handler.joint import JointHandler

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
    "CommandHandler",
    "ForceCommandHandler",
    "EntityCommandHandler",
    "ActionCommandHandler",
    "JointCommandHandler",
]
