"""
Data recorder for capturing simulation frames in lerobot-compatible format.
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class FrameData:
    """Container for a single frame of recorded data."""

    frame_index: int
    timestamp: float
    language_instruction: str = ""
    observation: Dict[str, Any] = field(default_factory=dict)
    action: List[float] = field(default_factory=list)
    action_armed: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "language_instruction": self.language_instruction,
            "observation": self.observation,
            "action": self.action,
            "action_armed": self.action_armed,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameData":
        """Create from dictionary."""
        return cls(
            frame_index=data.get("frame_index", 0),
            timestamp=data.get("timestamp", 0.0),
            language_instruction=data.get("language_instruction", ""),
            observation=data.get("observation", {}),
            action=data.get("action", []),
            action_armed=data.get("action_armed", True),
        )


class DataRecorder:
    """
    Main recorder class for capturing simulation data in lerobot-compatible format.

    Lerobot format:
    - Each frame contains observation (state, images), action, and metadata
    - Data is stored as JSONL (JSON Lines) for streaming efficiency
    - Supports recording joint states, end-effector states, and actions
    """

    def __init__(
        self,
        output_dir: str = "outputs",
        max_frames: Optional[int] = None,
        language_instruction: str = "",
        save_interval: int = 100,
    ):
        """
        Initialize data recorder.

        Args:
            output_dir: Directory for saving recordings
            max_frames: Maximum number of frames to record (None for unlimited)
            language_instruction: Default language instruction for the task
            save_interval: Save to disk every N frames
        """
        self.output_dir = output_dir
        self.max_frames = max_frames
        self.language_instruction = language_instruction
        self.save_interval = save_interval

        # Recording state
        self._frames: List[FrameData] = []
        self._is_recording = False
        self._frame_index = 0
        self._start_time = 0.0
        self._current_episode = 0

        # Callbacks
        self._state_callback: Optional[Callable] = None
        self._action_callback: Optional[Callable] = None

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

    @property
    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._is_recording

    @property
    def num_frames(self) -> int:
        """Get number of recorded frames."""
        return len(self._frames)

    @property
    def frame_index(self) -> int:
        """Get current frame index."""
        return self._frame_index

    def set_state_callback(self, callback: Callable[[], Dict[str, Any]]):
        """
        Set callback for collecting state observations.

        Args:
            callback: Function that returns state observation dictionary
        """
        self._state_callback = callback

    def set_action_callback(self, callback: Callable[[], List[float]]):
        """
        Set callback for collecting actions.

        Args:
            callback: Function that returns action list
        """
        self._action_callback = callback

    def start(self, episode: int = 0):
        """
        Start recording a new episode.

        Args:
            episode: Episode number for naming output files
        """
        # Create episode subdirectory
        episode_dir = os.path.join(self.output_dir, f"episode_{episode}")
        os.makedirs(episode_dir, exist_ok=True)

        self._current_episode = episode
        self._episode_dir = episode_dir
        self._frame_index = 0
        self._start_time = time.time()
        self._is_recording = True

        print(f"[DataRecorder] Started recording episode {episode}")

    def record_frame(
        self,
        observation: Optional[Dict[str, Any]] = None,
        action: Optional[List[float]] = None,
        language_instruction: Optional[str] = None,
    ):
        """
        Record a single frame.

        Args:
            observation: State observation (uses callback if not provided)
            action: Robot action (uses callback if not provided)
            language_instruction: Optional language instruction override
        """
        if not self._is_recording:
            print("[DataRecorder] Not recording, call start() first")
            return

        # Check max frames limit
        if self.max_frames is not None and self._frame_index >= self.max_frames:
            print(f"[DataRecorder] Max frames ({self.max_frames}) reached, stopping")
            self.stop()
            return

        # Collect observation
        if observation is None and self._state_callback is not None:
            observation = self._state_callback()
        if observation is None:
            observation = {}

        # Collect action
        if action is None and self._action_callback is not None:
            action = self._action_callback()
        if action is None:
            action = []

        # Get language instruction
        instruction = (
            language_instruction
            if language_instruction is not None
            else self.language_instruction
        )

        # Create frame data
        frame = FrameData(
            frame_index=self._frame_index,
            timestamp=time.time() - self._start_time,
            language_instruction=instruction,
            observation=observation,
            action=action,
        )

        self._frames.append(frame)
        self._frame_index += 1

        # Periodic save
        if self._frame_index % self.save_interval == 0:
            self._flush_to_disk()

    def record_state(
        self,
        joint_positions: Optional[List[float]] = None,
        joint_velocities: Optional[List[float]] = None,
        end_effector_pose: Optional[List[float]] = None,
        action: Optional[List[float]] = None,
    ):
        """
        Record frame with robot state data.

        Args:
            joint_positions: List of joint positions
            joint_velocities: List of joint velocities
            end_effector_pose: End-effector position and orientation [x, y, z, qw, qx, qy, qz]
            action: Robot action to execute
        """
        observation = {}

        if joint_positions is not None:
            observation["joint_positions"] = joint_positions
        if joint_velocities is not None:
            observation["joint_velocities"] = joint_velocities
        if end_effector_pose is not None:
            observation["end_effector_pose"] = end_effector_pose

        self.record_frame(observation=observation, action=action)

    def stop(self) -> int:
        """
        Stop recording and save all data.

        Returns:
            Number of frames recorded
        """
        if not self._is_recording:
            return 0

        self._is_recording = False

        # Final save and clear
        num_frames = len(self._frames)
        self._flush_to_disk(clear_after=True)

        print(
            f"[DataRecorder] Stopped recording episode {self._current_episode}, saved {num_frames} frames"
        )

        return num_frames

    def _flush_to_disk(self, clear_after: bool = False):
        """Flush buffered frames to disk.

        Args:
            clear_after: If True, clear frames after flushing (for stop)
        """
        if not self._frames:
            return

        # Save as JSONL in episode directory
        filepath = os.path.join(self._episode_dir, "frames.jsonl")

        with open(filepath, "a") as f:
            for frame in self._frames:
                frame_dict = frame.to_dict()
                f.write(json.dumps(frame_dict) + "\n")

        print(f"[DataRecorder] Flushed {len(self._frames)} frames to {filepath}")

        if clear_after:
            self._frames = []

    def save(self, filepath: Optional[str] = None) -> str:
        """
        Save all recorded frames to a file.

        Args:
            filepath: Output file path (auto-generated if not provided)

        Returns:
            Path to saved file
        """
        if not self._frames:
            print("[DataRecorder] No frames to save")
            return ""

        if filepath is None:
            timestamp = int(time.time())
            filepath = os.path.join(
                self.output_dir, f"episode_{self._current_episode}_{timestamp}.jsonl"
            )

        # Create parent directory if needed
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, "w") as f:
            for frame in self._frames:
                f.write(json.dumps(frame.to_dict()) + "\n")

        print(f"[DataRecorder] Saved {len(self._frames)} frames to {filepath}")
        return filepath

    def load(self, filepath: str) -> int:
        """
        Load frames from file.

        Args:
            filepath: Path to JSONL file

        Returns:
            Number of frames loaded
        """
        self._frames = []

        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    frame_data = json.loads(line)
                    self._frames.append(FrameData.from_dict(frame_data))

        print(f"[DataRecorder] Loaded {len(self._frames)} frames from {filepath}")
        return len(self._frames)

    def get_frames(self) -> List[FrameData]:
        """Get all recorded frames."""
        return self._frames.copy()

    def clear(self):
        """Clear all recorded frames."""
        self._frames = []
        self._frame_index = 0
        print("[DataRecorder] Cleared all frames")
