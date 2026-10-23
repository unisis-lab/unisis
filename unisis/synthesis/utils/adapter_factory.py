from __future__ import annotations

from typing import Any, Type

from .adapter.base_adapter import RobotAdapter


def resolve_robot_adapter_class(
    config: dict[str, Any],
    *,
    backend: str = "genesis",
) -> Type[RobotAdapter]:
    from .adapter import (
        GenesisFrankaAdapter,
        GenesisR5aAdapter,
        GenesisRealbot29Adapter,
        GenesisRizon4Adapter,
    )

    def _genesis_only(
        adapter_cls: Type[RobotAdapter], robot_name: str
    ) -> Type[RobotAdapter]:
        if backend == "genesis":
            return adapter_cls
        raise ValueError(
            f"Backend {backend!r} does not have a {robot_name} synthesis adapter."
        )

    adapter_name = config.get("robot_adapter")
    if adapter_name is not None:
        adapter_key = str(adapter_name).strip().lower()
        if adapter_key in {"franka", "panda", "genesis_franka", "genesis_panda"}:
            return _genesis_only(GenesisFrankaAdapter, "Franka")
        if adapter_key in {"r5a", "genesis_r5a"}:
            return _genesis_only(GenesisR5aAdapter, "R5a")
        if adapter_key in {"realbot29", "realbots29", "genesis_realbot29"}:
            return _genesis_only(GenesisRealbot29Adapter, "Realbot29")
        if adapter_key in {"rizon", "rizon4", "genesis_rizon", "genesis_rizon4"}:
            return _genesis_only(GenesisRizon4Adapter, "Rizon4")
        raise ValueError(
            f"Unsupported robot_adapter {adapter_name!r} for "
            f"{config.get('id') or config.get('name')!r}"
        )

    asset_marker = " ".join(
        [
            str(config.get("file", "")),
            str(config.get("file_preset", "")),
        ]
    ).lower()
    if "r5a" in asset_marker:
        return _genesis_only(GenesisR5aAdapter, "R5a")
    if "realbot29" in asset_marker or "realbots29" in asset_marker:
        return _genesis_only(GenesisRealbot29Adapter, "Realbot29")
    if "rizon4" in asset_marker or "rizon" in asset_marker:
        return _genesis_only(GenesisRizon4Adapter, "Rizon4")
    if "franka" in asset_marker or "panda" in asset_marker:
        return _genesis_only(GenesisFrankaAdapter, "Franka")

    identity_marker = " ".join(
        [
            str(config.get("id", "")),
            str(config.get("name", "")),
        ]
    ).lower()
    if "r5a" in identity_marker:
        return _genesis_only(GenesisR5aAdapter, "R5a")
    if "realbot29" in identity_marker or "realbots29" in identity_marker:
        return _genesis_only(GenesisRealbot29Adapter, "Realbot29")
    if "rizon4" in identity_marker or "rizon" in identity_marker:
        return _genesis_only(GenesisRizon4Adapter, "Rizon4")
    if "franka" in identity_marker or "panda" in identity_marker:
        return _genesis_only(GenesisFrankaAdapter, "Franka")

    raise ValueError(
        "robot entity requires a known adapter. "
        "Set robot_adapter to franka, r5a, realbot29, or rizon4, or use "
        "id/name/file containing a supported robot name."
    )


def is_robot_entity_config(config: dict[str, Any]) -> bool:
    if bool(config.get("robot", False)):
        return True
    entity_type = str(config.get("type", "")).lower()
    if entity_type not in {"urdf", "mjcf"}:
        return False
    marker = " ".join(
        [
            str(config.get("id", "")),
            str(config.get("name", "")),
            str(config.get("file", "")),
            str(config.get("file_preset", "")),
        ]
    ).lower()
    return any(
        key in marker
        for key in ("franka", "panda", "r5a", "realbot29", "realbots29", "rizon")
    )


def build_robot_adapters_from_yaml_entities(
    entities: dict[str, Any],
    yaml_entities: list[dict[str, Any]],
    *,
    backend: str = "genesis",
) -> dict[str, RobotAdapter]:
    """Build synthesis RobotAdapters for robots materialized via validation/Unisis."""
    configs_by_id: dict[str, dict[str, Any]] = {}
    for raw in yaml_entities:
        entity_id = raw.get("id") or raw.get("name")
        if entity_id is None:
            continue
        configs_by_id[str(entity_id)] = raw

    adapters: dict[str, RobotAdapter] = {}
    for entity_id, entity in entities.items():
        cfg = configs_by_id.get(str(entity_id))
        if cfg is None or not is_robot_entity_config(cfg):
            continue
        adapter_cls = resolve_robot_adapter_class(cfg, backend=backend)
        adapter_kwargs = cfg.get("robot_adapter_kwargs") or {}
        if adapter_kwargs is not None and not isinstance(adapter_kwargs, dict):
            raise ValueError("robot_adapter_kwargs must be a mapping when provided")
        adapters[str(entity_id)] = adapter_cls(entity, **dict(adapter_kwargs))
    return adapters
