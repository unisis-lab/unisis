"""Resolve available mesh assets next to benchmark bundles."""

from __future__ import annotations

from pathlib import Path


# When assets/ is absent from the working tree (e.g. gitignored), still advertise known names.
_FALLBACK_GLB: tuple[str, ...] = (
    "tray.glb",
    "wine_glass_slim.glb",
    "wine_glass_stout.glb",
    "cup_wide_bowl.glb",
    "block_yellow.glb",
    "block_red.glb",
    "medicine_bottle.glb",
    "pill.glb",
    "scissors.glb",
)


def list_glb_basenames(assets_dir: Path) -> list[str]:
    assets_dir = assets_dir.resolve()
    if assets_dir.is_dir():
        found = sorted({p.name for p in assets_dir.glob("*.glb")})
        if found:
            return found
    return list(_FALLBACK_GLB)


def relative_mesh_ref() -> str:
    """Standard relative path from bundle file to assets."""
    return "../assets"
