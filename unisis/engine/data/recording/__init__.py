"""
Recording abstractions and backend implementations.

Standard (SmolVLA / LeRobotDataset v3) entry points:
  - ``RecordingSpec`` / ``RecordingSpec.so101_vla``
  - ``register_standard_recorder``

Legacy JSONL path (``LegacyRecordingBackend``) remains for old CLI only.
"""

from .api import RecordingSpec, register_standard_recorder
from .backends import (
    LegacyRecordingBackend,
    LeRobotDatasetBackend,
    RecordingBackend,
)
from .collectors import DefaultObservationCollector
from .controller import RecorderController
from .schema import (
    DEFAULT_VLA_CAMERA_KEYS,
    SO101_ACTION_NAMES,
    SO101_STATE_NAMES,
    build_lerobot_features,
    build_so101_vla_features,
    image_feature_key,
    normalize_camera_key,
    normalize_camera_keys,
    validate_step_observation,
)

__all__ = [
    "DEFAULT_VLA_CAMERA_KEYS",
    "DefaultObservationCollector",
    "LegacyRecordingBackend",
    "LeRobotDatasetBackend",
    "RecorderController",
    "RecordingBackend",
    "RecordingSpec",
    "SO101_ACTION_NAMES",
    "SO101_STATE_NAMES",
    "build_lerobot_features",
    "build_so101_vla_features",
    "image_feature_key",
    "normalize_camera_key",
    "normalize_camera_keys",
    "register_standard_recorder",
    "validate_step_observation",
]
