"""Bounded, incremental episode video encoding (optional PyAV dependency)."""

import os
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..errors import WorkflowError, require


class EpisodeVideo:
    def __init__(self, path: Path, fps: int, max_frames: int):
        self.av = require("av", "video")
        self.path = path
        self.temporary = path.with_suffix(".partial.mp4")
        self.fps = fps
        self.max_frames = max_frames
        self.frames = 0
        self.truncated = False
        self.container = None
        self.stream = None
        self.shape = None

    def append(self, rgb):
        if self.frames >= self.max_frames:
            self.truncated = True
            return
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise WorkflowError(
                "invalid_video_frame", "Video requires uint8 HWC RGB frames"
            )
        if any(n % 2 for n in rgb.shape[:2]):
            raise WorkflowError(
                "invalid_video_frame", "Video height and width must be even"
            )
        if self.shape is not None and rgb.shape != self.shape:
            raise WorkflowError("invalid_video_frame", "Video frame dimensions changed")
        if self.container is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.container = self.av.open(str(self.temporary), mode="w")
            self.stream = self.container.add_stream("libx264", rate=self.fps)
            self.stream.width, self.stream.height = rgb.shape[1], rgb.shape[0]
            self.stream.pix_fmt = "yuv420p"
            self.stream.options = {"preset": "fast", "crf": "23"}
            self.shape = rgb.shape
        frame = self.av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = self.frames
        frame.time_base = Fraction(1, self.fps)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self, *, keep: bool):
        try:
            if self.container is not None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
                self.container.close()
                self.container = None
            if keep and self.frames:
                os.replace(self.temporary, self.path)
                return {
                    "path": str(self.path),
                    "frames": self.frames,
                    "fps": self.fps,
                    "truncated": self.truncated,
                }
            return None
        finally:
            if self.container is not None:
                self.container.close()
                self.container = None
            self.temporary.unlink(missing_ok=True)
