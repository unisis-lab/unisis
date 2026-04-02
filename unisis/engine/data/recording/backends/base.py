"""
Base interfaces for recording backends.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class RecordingBackend(ABC):
    """Abstract recording backend used by higher-level workflows such as the CLI."""

    @abstractmethod
    def start_episode(self, episode: int) -> None:
        """Start recording a new episode."""

    @abstractmethod
    def record_step(
        self,
        observation: Dict[str, Any],
        action: Optional[List[float]],
        language_instruction: Optional[str] = None,
    ) -> None:
        """Record a single step."""

    @abstractmethod
    def finish_episode(self) -> int:
        """Finish the current episode and return the number of recorded frames."""

    @abstractmethod
    def record_episode_timing(self, num_frames: int, elapsed_seconds: float) -> None:
        """Record timing information used by exporters."""

    @abstractmethod
    def export_recordings(
        self,
        starting_episode: int,
        total_episodes: int,
        video_keys: List[str],
        camera_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        """Export all recorded episodes and return the dataset output path."""

    @abstractmethod
    def cleanup(self) -> None:
        """Clean up any temporary recording artifacts."""
