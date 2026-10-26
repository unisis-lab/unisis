"""Policy adapter selection and explicit execution location."""

from typing import Literal

from pydantic import Field, model_validator

from ..config import Config
from ..tasks.base import TaskContract


class PolicySpec(Config):
    provider: Literal["lerobot"] = "lerobot"
    path: str = Field(min_length=1)
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    device: str = Field(default="auto", min_length=1)
    execution_horizon: int | None = Field(default=None, ge=1)
    contract: TaskContract
    local_files_only: bool = False
    runtime: str | None = Field(default=None, min_length=1)
    endpoint: str | None = Field(default=None, min_length=1)
    options: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def one_execution_location(self):
        if self.runtime is not None and self.endpoint is not None:
            raise ValueError("Choose a local runtime or a remote endpoint, not both")
        return self
