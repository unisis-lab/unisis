"""
Base interfaces for recording backends.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class RecordingBackend(ABC):
    """Abstract recording backend used by simulator recording workflows."""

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
    def finalize(self) -> str:
        """Flush the dataset and return its output path."""
