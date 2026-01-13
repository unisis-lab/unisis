"""
Action Management Module

Provides robot action configuration and execution functionality, supports custom actions and Unity action command synchronization.
"""

from unisis.engine.actions.manager import Manager
from unisis.engine.actions.config import Config, Set

# Backward compatibility: keep old class names
ActionManager = Manager
ActionConfig = Config
ActionSet = Set

__all__ = ['Manager', 'Config', 'Set', 'ActionManager', 'ActionConfig', 'ActionSet']

