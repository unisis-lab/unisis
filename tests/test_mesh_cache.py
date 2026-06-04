"""Tests for Unity mesh JSON disk cache."""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unisis.engine.data.collectors.mesh_cache import (
    compute_mesh_content_hash,
    compute_source_fingerprint,
    mesh_meta_path,
    save_mesh_cache,
    sanitize_cache_key,
    try_load_cached_mesh,
)


def test_sanitize_cache_key():
    assert sanitize_cache_key("ceiling_fan_0") == "ceiling_fan_0"
    assert sanitize_cache_key("  wall/x  ") == "wall_x"


def test_mesh_cache_hit_and_write():
    with tempfile.TemporaryDirectory() as tmp:
        mesh_data = {
            "type": "mesh_data",
            "entity_idx": 3,
            "entity_uid": "olduid",
            "entity_name": "Entity_3",
            "links": [
                {
                    "link_idx": 0,
                    "link_idx_local": 0,
                    "link_name": "root",
                    "geoms": [
                        {
                            "vertices": [[0.0, 0.0, 0.0]],
                            "faces": [[0, 0, 0]],
                        }
                    ],
                }
            ],
        }
        fp = compute_source_fingerprint(object(), entity_idx=3)
        path, _rel = save_mesh_cache(tmp, "plant", mesh_data, source_fingerprint=fp)
        assert os.path.isfile(path)
        assert os.path.isfile(mesh_meta_path(tmp, "plant"))

        loaded = try_load_cached_mesh(
            tmp,
            "plant",
            source_fingerprint=fp,
            entity_idx=99,
            entity_uid="newuid",
            entity_name="plant",
        )
        assert loaded is not None
        data, abs_path, _rel = loaded
        assert data["entity_idx"] == 99
        assert data["entity_uid"] == "newuid"
        assert abs_path == path

        stale = try_load_cached_mesh(
            tmp,
            "plant",
            source_fingerprint="different",
            entity_idx=99,
            entity_uid="newuid",
        )
        assert stale is None


def test_content_hash_stable():
    mesh = {
        "links": [{"geoms": [{"vertices": [[1.0, 2.0, 3.0]], "faces": [[0, 0, 0]]}]}]
    }
    assert compute_mesh_content_hash(mesh) == compute_mesh_content_hash(mesh)
