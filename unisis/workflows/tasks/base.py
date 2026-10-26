"""Semantic contracts shared by task and policy adapters; no simulator imports."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaskContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    schema_version: Literal[1] = 1
    robot: str
    control_mode: str
    action_names: tuple[str, ...]
    action_units: tuple[str, ...]
    action_low: tuple[float, ...]
    action_high: tuple[float, ...]
    control_hz: int = Field(gt=0)
    state_names: tuple[str, ...]
    cameras: dict[str, tuple[int, int, int]]
    language_required: bool

    @model_validator(mode="after")
    def dimensions(self):
        count = len(self.action_names)
        if not count or any(
            len(x) != count
            for x in (self.action_units, self.action_low, self.action_high)
        ):
            raise ValueError(
                "Action names, units, and bounds must have equal nonzero length"
            )
        if any(a >= b for a, b in zip(self.action_low, self.action_high, strict=True)):
            raise ValueError("Action bounds must be ordered")
        if any(min(shape) <= 0 or shape[2] != 3 for shape in self.cameras.values()):
            raise ValueError("Camera shapes must be positive HWC RGB dimensions")
        return self
