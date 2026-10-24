"""
Recording abstractions and backend implementations.
"""

from .api import RecordingSpec, register_standard_recorder
from .backends import (
    LeRobotDatasetBackend,
    RecordingBackend,
)
from .collectors import DefaultObservationCollector
from .controller import RecorderController

__all__ = [
    "DefaultObservationCollector",
    "LeRobotDatasetBackend",
    "RecorderController",
    "RecordingBackend",
    "RecordingSpec",
    "register_standard_recorder",
]
