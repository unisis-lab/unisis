"""
Capture exactly what the Unity sync layer sends on the wire (mesh file message + optional state),
for side-by-side Newton vs Genesis comparison without guessing.

Enable with:
  UNISIS_WIRE_COMPARE=1
  UNISIS_WIRE_COMPARE_BACKEND=newton|genesis

Optional:
  UNISIS_WIRE_COMPARE_STATE_MAX=5   # number of state JSON lines to dump (default 5)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def wire_compare_enabled() -> bool:
    return os.environ.get("UNISIS_WIRE_COMPARE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def wire_compare_backend_tag(mesh_collector: Any) -> str:
    tag = (os.environ.get("UNISIS_WIRE_COMPARE_BACKEND") or "").strip()
    if tag:
        return tag.replace(os.sep, "_")
    cn = type(mesh_collector).__name__
    if "Newton" in cn:
        return "newton"
    if "Genesis" in cn:
        return "genesis"
    return "other"


def semantic_mesh_for_diff(mesh_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Same topology as mesh_data but without huge vertex/face arrays — for diffing protocol/shape.
    """
    out: Dict[str, Any] = {
        "type": mesh_data.get("type"),
        "entity_idx": mesh_data.get("entity_idx"),
        "entity_uid": mesh_data.get("entity_uid"),
        "entity_name": mesh_data.get("entity_name"),
        "links": [],
    }
    for link in mesh_data.get("links") or []:
        if not isinstance(link, dict):
            continue
        row: Dict[str, Any] = {
            "link_idx": link.get("link_idx"),
            "link_idx_local": link.get("link_idx_local"),
            "link_name": link.get("link_name"),
            "geoms": [],
        }
        for g in link.get("geoms") or []:
            if not isinstance(g, dict):
                continue
            v = g.get("vertices")
            f = g.get("faces")
            n_v = len(v) // 3 if isinstance(v, list) else 0
            n_f = len(f) // 3 if isinstance(f, list) else 0
            geom_sem: Dict[str, Any] = {
                "geom_idx": g.get("geom_idx"),
                "n_vertices": n_v,
                "n_triangles": n_f,
                "init_pos": g.get("init_pos"),
                "init_quat": g.get("init_quat"),
                "color": g.get("color"),
                "texture_path": g.get("texture_path"),
            }
            row["geoms"].append(geom_sem)
        out["links"].append(row)
    return out


def write_mesh_wire_capture(
    project_root: str,
    backend_tag: str,
    mesh_data: Dict[str, Any],
    file_msg: Dict[str, Any],
    tcp_json_line: str,
) -> Optional[str]:
    """
    Write under project_root/unisis_wire_compare/<backend_tag>/:
      - mesh_file_message.json   (exact dict passed to create_file_message + mesh_url)
      - mesh_semantic.json       (protocol + per-link geom counts, no vertex buffers)
      - mesh_tcp_line.jsonl      (exact one line sent over TCP for mesh, newline-terminated)
    Returns output directory path.
    """
    safe = backend_tag.strip().replace(os.sep, "_") or "unknown"
    out_dir = os.path.join(project_root, "unisis_wire_compare", safe)
    os.makedirs(out_dir, exist_ok=True)

    idx = mesh_data.get("entity_idx", 0)
    uid = mesh_data.get("entity_uid", "0")

    with open(
        os.path.join(out_dir, "mesh_file_message.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(file_msg, f, ensure_ascii=False, indent=2)

    sem = semantic_mesh_for_diff(mesh_data)
    with open(
        os.path.join(out_dir, f"mesh_semantic_entity_{idx}_{uid}.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(sem, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "mesh_tcp_line.jsonl"), "w", encoding="utf-8") as f:
        f.write(tcp_json_line if tcp_json_line.endswith("\n") else tcp_json_line + "\n")

    logger.info(f"[WireCompare] Captured mesh wire → {out_dir} (file_msg + semantic + tcp line)")
    return out_dir


def write_state_wire_capture(
    project_root: str,
    backend_tag: str,
    json_str: str,
    seq: int,
) -> None:
    """Append one state JSON line as pretty-printed file for diff (links only extraction optional)."""
    safe = backend_tag.strip().replace(os.sep, "_") or "unknown"
    out_dir = os.path.join(project_root, "unisis_wire_compare", safe)
    os.makedirs(out_dir, exist_ok=True)
    try:
        state = json.loads(json_str.strip())
    except json.JSONDecodeError:
        with open(
            os.path.join(out_dir, f"state_wire_raw_{seq}.txt"), "w", encoding="utf-8"
        ) as f:
            f.write(json_str)
        return

    # Slim file: per-entity link idx_local + name (what Unity uses for pose mapping)
    slim: Dict[str, Any] = {
        "frame_id": state.get("frame_id"),
        "timestamp": state.get("timestamp"),
        "entities": [],
    }
    for ent in state.get("entities") or []:
        if not isinstance(ent, dict):
            continue
        eout: Dict[str, Any] = {
            "idx": ent.get("idx"),
            "uid": ent.get("uid"),
            "name": ent.get("name"),
            "shape_type": ent.get("shape_type"),
            "links": [],
        }
        for lk in ent.get("links") or []:
            if not isinstance(lk, dict):
                continue
            eout["links"].append(
                {
                    "idx": lk.get("idx"),
                    "idx_local": lk.get("idx_local"),
                    "name": lk.get("name"),
                }
            )
        slim["entities"].append(eout)

    path = os.path.join(out_dir, f"state_links_wire_{seq:04d}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False, indent=2)

    # Full state for deep diff (can be large)
    with open(
        os.path.join(out_dir, f"state_full_wire_{seq:04d}.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    logger.info(f"[WireCompare] Captured state wire → {path}")
