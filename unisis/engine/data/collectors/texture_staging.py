"""
Copy texture files into outputs/render_mesh_data/textures for HTTP serving to remote Unity clients.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from typing import Optional

from unisis.engine.data.collectors.mesh_cache import mesh_cache_dir


def _staged_texture_name(abs_src: str) -> str:
    """Stable, collision-free filename from source path + content stat."""
    try:
        st = os.stat(abs_src)
        token_src = f"{os.path.abspath(abs_src)}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        token_src = os.path.abspath(abs_src)
    token = hashlib.sha256(token_src.encode("utf-8")).hexdigest()[:16]
    stem, ext = os.path.splitext(os.path.basename(abs_src))
    if not ext:
        ext = ".png"
    return f"{stem}_{token}{ext}"


def stage_texture_for_unity(project_root: str, texture_path: str) -> Optional[str]:
    """
    Ensure a texture file lives under outputs/render_mesh_data/textures and return a project-relative path.

    Staged names include a source fingerprint so different assets never overwrite the same basename.
    Existing files already under outputs/render_mesh_data/textures/ are returned as-is (relative).
    """
    if not project_root or not texture_path:
        return None

    project_root = os.path.abspath(project_root)
    rel = texture_path.replace("\\", "/")
    norm_rel = rel.lstrip("/")
    tex_prefix = "outputs/render_mesh_data/textures/"
    if norm_rel.startswith(tex_prefix):
        abs_candidate = os.path.join(project_root, norm_rel)
        if os.path.isfile(abs_candidate):
            return norm_rel

    abs_src = texture_path
    if not os.path.isabs(abs_src):
        abs_src = os.path.normpath(os.path.join(project_root, texture_path))
    if not os.path.isfile(abs_src):
        return None

    tex_dir = os.path.join(mesh_cache_dir(project_root), "textures")
    os.makedirs(tex_dir, exist_ok=True)
    staged_name = _staged_texture_name(abs_src)
    dst_path = os.path.join(tex_dir, staged_name)
    try:
        if not os.path.isfile(dst_path):
            shutil.copy2(abs_src, dst_path)
    except OSError:
        return None

    return os.path.relpath(dst_path, project_root).replace("\\", "/")
