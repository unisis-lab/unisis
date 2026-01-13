"""
Command Router Module

Provides command routing functionality.
"""

from unisis.engine.commands.router.router import Router

# Backward compatibility: keep old class name
CommandRouter = Router

__all__ = ['Router', 'CommandRouter']

