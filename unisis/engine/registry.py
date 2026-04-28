"""
Engine registry: supported backends and their classes.
Decouples Unisis from concrete engine names; add new engines here.
"""

from typing import Any, Dict, Optional, Type

# Supported engines: name -> config (engine_class, entity_class, package for optional install).
SUPPORTED_ENGINES: Dict[str, Dict[str, Any]] = {
    "genesis": {
        "engine_class": "GenesisEngine",
        "engine_module": "unisis.engine.genesis_engine",
        "entity_class": "GenesisEntity",
        "entity_module": "unisis.scene.entities.genesis_entity",
        "package": "genesis",
    },
    "mujoco": {
        "engine_class": "MuJoCoEngine",
        "engine_module": "unisis.engine.mujoco_engine",
        "entity_class": "MuJoCoEntity",
        "entity_module": "unisis.scene.entities.mujoco_entity",
        "package": "mujoco",
    },
    "pybullet": {
        "engine_class": "PyBulletEngine",
        "engine_module": "unisis.engine.pybullet_engine",
        "entity_class": "PyBulletEntity",
        "entity_module": "unisis.scene.entities.pybullet_entity",
        "package": "pybullet",
        "uv_extra": "pybullet",
    },
    "newton": {
        "engine_class": "NewtonEngine",
        "engine_module": "unisis.engine.newton_engine",
        "entity_class": "NewtonEntity",
        "entity_module": "unisis.scene.entities.newton_entity",
        "package": "newton",
        "uv_extra": "newton",
    },
    # LIBERO (robosuite + MuJoCo) as a backend adapter. This is NOT raw MuJoCo.
    "libero": {
        "engine_class": "LiberoMuJoCoEngine",
        "engine_module": "unisis.engine.libero_mujoco_engine",
        # No entity support (single env scene); reuse MuJoCoEntity placeholder.
        "entity_class": "MuJoCoEntity",
        "entity_module": "unisis.scene.entities.mujoco_entity",
        "package": "libero",
    },
}


def is_supported(backend: str) -> bool:
    """Return True if backend name is in the supported list."""
    return backend in SUPPORTED_ENGINES


def get_engine_class(backend: str) -> Type:
    """Resolve engine class by backend name. Raises if not supported or import fails."""
    if not is_supported(backend):
        raise ValueError(
            f"Unsupported backend: '{backend}'. Supported: {list(SUPPORTED_ENGINES.keys())}"
        )
    cfg = SUPPORTED_ENGINES[backend]
    mod = cfg["engine_module"]
    cls_name = cfg["engine_class"]
    try:
        import importlib

        m = importlib.import_module(mod)
        return getattr(m, cls_name)
    except Exception as e:
        raise ImportError(
            f"Cannot load engine '{backend}' ({mod}.{cls_name}): {e}"
        ) from e


def get_entity_class(backend: str) -> Type:
    """Resolve entity class by backend name. Raises if not supported or import fails."""
    if not is_supported(backend):
        raise ValueError(
            f"Unsupported backend: '{backend}'. Supported: {list(SUPPORTED_ENGINES.keys())}"
        )
    cfg = SUPPORTED_ENGINES[backend]
    mod = cfg["entity_module"]
    cls_name = cfg["entity_class"]
    try:
        import importlib

        m = importlib.import_module(mod)
        return getattr(m, cls_name)
    except Exception as e:
        raise ImportError(
            f"Cannot load entity class for '{backend}' ({mod}.{cls_name}): {e}"
        ) from e
