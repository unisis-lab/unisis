"""
Resolve scene YAML ``position`` fields (fixed lists or per-axis random ranges).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping, Sequence

_AXIS_NAMES = ("x", "y", "z")


@dataclass(frozen=True, slots=True)
class AxisRange:
    low: float
    high: float

    @property
    def is_fixed(self) -> bool:
        return self.low == self.high

    def sample(self, rng: random.Random) -> float:
        if self.is_fixed:
            return self.low
        lo, hi = (
            (self.low, self.high) if self.low <= self.high else (self.high, self.low)
        )
        return rng.uniform(lo, hi)


@dataclass(frozen=True, slots=True)
class PositionRandomSpec:
    x: AxisRange
    y: AxisRange
    z: AxisRange
    seed: int | None = None
    randomize_on_reset: bool = True

    @property
    def has_randomness(self) -> bool:
        return not (self.x.is_fixed and self.y.is_fixed and self.z.is_fixed)

    def sample(self, *, entity_id: str, episode_index: int = 0) -> list[float]:
        rng = _rng_for(self.seed, entity_id=entity_id, episode_index=episode_index)
        return [
            self.x.sample(rng),
            self.y.sample(rng),
            self.z.sample(rng),
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": [self.x.low, self.x.high],
            "y": [self.y.low, self.y.high],
            "z": [self.z.low, self.z.high],
            "seed": self.seed,
            "randomize_on_reset": self.randomize_on_reset,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PositionRandomSpec:
        def axis(key: str) -> AxisRange:
            val = raw[key]
            if isinstance(val, (int, float)):
                f = float(val)
                return AxisRange(f, f)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                return AxisRange(float(val[0]), float(val[1]))
            raise ValueError(
                f"position_random.{key}: expected number or [min, max], got {val!r}"
            )

        seed = raw.get("seed")
        if seed is not None and not isinstance(seed, int):
            raise ValueError(f"position_random.seed must be int, got {seed!r}")
        on_reset = raw.get("randomize_on_reset", True)
        if not isinstance(on_reset, bool):
            raise ValueError(
                f"position_random.randomize_on_reset must be bool, got {on_reset!r}"
            )
        return cls(
            x=axis("x"),
            y=axis("y"),
            z=axis("z"),
            seed=seed,
            randomize_on_reset=on_reset,
        )


def parse_position_spec(value: Any) -> PositionRandomSpec:
    """
    Parse YAML ``position`` value into a spec (fixed axes use low == high).

    Supported forms:
    - ``[x, y, z]`` — fixed (backward compatible)
    - ``{x: a, y: [lo, hi], z: c, seed?: int, randomize_on_reset?: bool}``
    - ``{min: [x0,y0,z0], max: [x1,y1,z1], seed?: ..., randomize_on_reset?: ...}``
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError(f"position must be [x, y, z], got length {len(value)}")
        floats = [float(value[0]), float(value[1]), float(value[2])]
        return PositionRandomSpec(
            x=AxisRange(floats[0], floats[0]),
            y=AxisRange(floats[1], floats[1]),
            z=AxisRange(floats[2], floats[2]),
        )

    if not isinstance(value, dict):
        raise ValueError(
            f"position must be [x, y, z] or a mapping with x/y/z or min/max, got {type(value).__name__}"
        )

    on_reset = value.get("randomize_on_reset", True)
    if not isinstance(on_reset, bool):
        raise ValueError(f"position.randomize_on_reset must be bool, got {on_reset!r}")
    seed = value.get("seed")
    if seed is not None and not isinstance(seed, int):
        raise ValueError(f"position.seed must be int, got {seed!r}")

    if "min" in value or "max" in value:
        lo = _as_vec3(value.get("min"), "position.min")
        hi = _as_vec3(value.get("max"), "position.max")
        return PositionRandomSpec(
            x=AxisRange(lo[0], hi[0]),
            y=AxisRange(lo[1], hi[1]),
            z=AxisRange(lo[2], hi[2]),
            seed=seed,
            randomize_on_reset=on_reset,
        )

    axes: list[AxisRange] = []
    for name in _AXIS_NAMES:
        if name not in value:
            raise ValueError(f"position mapping must include {name!r} (or min/max)")
        val = value[name]
        if isinstance(val, (int, float)):
            f = float(val)
            axes.append(AxisRange(f, f))
        elif isinstance(val, (list, tuple)) and len(val) == 2:
            axes.append(AxisRange(float(val[0]), float(val[1])))
        else:
            raise ValueError(
                f"position.{name}: expected number or [min, max], got {val!r}"
            )

    extra = set(value.keys()) - set(_AXIS_NAMES) - {"seed", "randomize_on_reset"}
    if extra:
        raise ValueError(f"position: unknown keys {sorted(extra)}")

    return PositionRandomSpec(
        x=axes[0],
        y=axes[1],
        z=axes[2],
        seed=seed,
        randomize_on_reset=on_reset,
    )


def resolve_position_in_entity_config(
    entity_cfg: MutableMapping[str, Any],
    *,
    entity_id: str,
    episode_index: int = 0,
) -> PositionRandomSpec | None:
    """
    If ``position`` is present, sample/resolve it in place and optionally stash
    ``position_random`` on the config for reset_scene re-sampling.
    """
    if "position" not in entity_cfg:
        return None

    spec = parse_position_spec(entity_cfg["position"])
    entity_cfg["position"] = spec.sample(
        entity_id=entity_id, episode_index=episode_index
    )

    if spec.has_randomness:
        entity_cfg["position_random"] = spec.to_dict()
    else:
        entity_cfg.pop("position_random", None)

    return spec if spec.has_randomness else None


def entity_has_position_random(entity_config: Mapping[str, Any]) -> bool:
    raw = entity_config.get("position_random")
    if not isinstance(raw, dict):
        return False
    try:
        return PositionRandomSpec.from_dict(raw).has_randomness
    except ValueError:
        return False


def sample_position_from_entity_config(
    entity_config: Mapping[str, Any],
    *,
    entity_id: str,
    episode_index: int = 0,
) -> list[float]:
    raw = entity_config.get("position_random")
    if isinstance(raw, dict):
        return PositionRandomSpec.from_dict(raw).sample(
            entity_id=entity_id, episode_index=episode_index
        )
    if "position" in entity_config:
        return parse_position_spec(entity_config["position"]).sample(
            entity_id=entity_id, episode_index=episode_index
        )
    raise ValueError(f"Entity {entity_id!r}: no position or position_random in config")


def should_randomize_position_on_reset(entity_config: Mapping[str, Any]) -> bool:
    raw = entity_config.get("position_random")
    if isinstance(raw, dict):
        return bool(raw.get("randomize_on_reset", True))
    return False


def _as_vec3(value: Any, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be [x, y, z], got {value!r}")
    return [float(value[0]), float(value[1]), float(value[2])]


def _rng_for(seed: int | None, *, entity_id: str, episode_index: int) -> random.Random:
    if seed is None:
        return random.Random()
    mix = seed ^ (hash(entity_id) & 0xFFFFFFFF) ^ (episode_index * 0x9E3779B1)
    return random.Random(mix & 0xFFFFFFFF)
