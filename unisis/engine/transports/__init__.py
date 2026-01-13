"""
Unity Sync Transport Layer Module

Provides unified network communication interface, supports multiple transport methods (TCP, gRPC, HTTP, etc.)
"""

from unisis.engine.transports.base import Transport
from unisis.engine.transports.tcp import TCP

# Backward compatibility: keep old class names
UnitySyncTransport = Transport
TCPTransport = TCP

__all__ = ['Transport', 'TCP', 'UnitySyncTransport', 'TCPTransport']

