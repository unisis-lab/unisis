"""Schema dataclasses for primitive metadata shared by prompts and guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PrimitiveParamSpec:
    name: str
    description: str
    required: bool = True
    scope: str = "direct"
    target_path: tuple[str, ...] = ()
    expose_to_llm: bool = True

    def prompt_token(self) -> str:
        suffix = "" if self.required else "?"
        return f"{self.name}{suffix}"

    def catalog_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "description": self.description,
            "required": self.required,
            "scope": self.scope,
            "expose_to_llm": self.expose_to_llm,
        }
        if self.target_path:
            entry["target_path"] = ".".join(self.target_path)
        return entry


@dataclass(frozen=True, slots=True)
class PrimitiveEngineSpec:
    name: str
    description: str
    init_params: tuple[PrimitiveParamSpec, ...] = ()
    context_params: tuple[PrimitiveParamSpec, ...] = ()

    def prompt_params(self) -> tuple[PrimitiveParamSpec, ...]:
        return tuple(
            param
            for param in (*self.init_params, *self.context_params)
            if param.expose_to_llm
        )

    def prompt_param_pairs(self) -> tuple[tuple[PrimitiveParamSpec, str], ...]:
        return tuple((param, self.name) for param in self.prompt_params())

    def catalog_entry(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "init_params": {
                param.name: param.catalog_entry() for param in self.init_params
            },
            "context_params": {
                param.name: param.catalog_entry() for param in self.context_params
            },
        }


@dataclass(frozen=True, slots=True)
class PrimitiveSpec:
    name: str
    description: str
    params: tuple[PrimitiveParamSpec, ...]
    engines: dict[str, PrimitiveEngineSpec] | None = None
    default_engine: str | None = None
    engine_notes: tuple[str, ...] = ()
    revision_examples: tuple[str, ...] = ()

    def prompt_params(self) -> tuple[PrimitiveParamSpec, ...]:
        params = [param for param, _ in self.prompt_param_pairs()]
        return tuple(params)

    def prompt_param_pairs(self) -> tuple[tuple[PrimitiveParamSpec, str | None], ...]:
        params: list[tuple[PrimitiveParamSpec, str | None]] = [
            (param, None) for param in self.params if param.expose_to_llm
        ]
        if self.engines:
            for engine in self.engines.values():
                params.extend(engine.prompt_param_pairs())
        scope_order = {
            "direct": 0,
            "grasp_context": 1,
            "engine_context": 2,
            "primitive_kwargs": 3,
            "post_action": 4,
        }
        return tuple(
            sorted(params, key=lambda pair: scope_order.get(pair[0].scope, 99))
        )

    def prompt_schema(self) -> str:
        params = ",".join(param.prompt_token() for param in self.prompt_params())
        return f"{self.name}{{{params}}}"

    def catalog_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "params": {param.name: param.catalog_entry() for param in self.params},
        }
        if self.default_engine:
            entry["default_engine"] = self.default_engine
        if self.engines:
            entry["engines"] = {
                name: engine.catalog_entry() for name, engine in self.engines.items()
            }
        if self.engine_notes:
            entry["engine_notes"] = list(self.engine_notes)
        return entry
