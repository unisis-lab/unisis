"""
Recording backend interfaces and implementations.
"""

from .base import RecordingBackend
from .legacy import LegacyRecordingBackend

__all__ = ["LegacyRecordingBackend", "RecordingBackend"]
