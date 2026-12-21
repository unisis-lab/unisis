"""Native benchmark evaluation has its own task and policy contracts."""

import json
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from ..config import Config
from ..policies.config import PolicySpec
from ..tasks.libero import LiberoTaskConfig


class TaskSpec(Config):
    provider: Literal["libero"] = "libero"
    options: LiberoTaskConfig


class Trial(Config):
    seed: int = Field(ge=0, le=2**32 - 1)
    reset_options: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_reset_options(self):
        if "seed" in self.reset_options:
            raise ValueError("Set seed on the trial, not inside reset_options")
        self.identity()
        return self

    def identity(self):
        """Stable JSON identity, independent of provider option dictionary order."""
        return json.dumps(
            {"seed": self.seed, "reset_options": self.reset_options},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )


class VideoSpec(Config):
    mode: Literal["all", "failures", "none"] = "failures"
    camera: str | None = Field(default=None, min_length=1)
    max_frames: int = Field(default=601, ge=2, le=100000)


class BenchmarkEvaluationConfig(Config):
    task: TaskSpec
    policy: PolicySpec
    trials: tuple[Trial, ...] = Field(min_length=1, max_length=10000)
    video: VideoSpec = VideoSpec()

    @model_validator(mode="after")
    def unique_trials(self):
        if len({trial.identity() for trial in self.trials}) != len(self.trials):
            raise ValueError("trial seed/reset_options combinations must be unique")
        return self
