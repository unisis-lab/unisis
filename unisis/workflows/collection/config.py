from pydantic import Field

from ..config import Config
from ..evaluation.config import BenchmarkEvaluationConfig, VideoSpec


class DatasetRecording(Config):
    repo_id: str = Field(default="local/unisis", min_length=1)
    success_only: bool = True


class NativeCollectConfig(BenchmarkEvaluationConfig):
    """Record declared robot observations and applied actions from native tasks."""

    dataset: DatasetRecording = DatasetRecording()
    video: VideoSpec = VideoSpec(mode="none")
