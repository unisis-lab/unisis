"""Offline Unity scene manifest export."""

from __future__ import annotations

import json
import os
import tempfile

from unisis.validation.scene_cache import (
    build_scene_manifest_payload,
    export_offline_scene_manifest,
    scene_manifest_path,
)


class _FakeEntity:
    def __init__(self, idx: int):
        self.idx = idx


def test_build_and_export_scene_manifest():
    raw = {
        "offset": [1.0, 2.0, 3.0],
        "unity": {"cache_profile": "test_env", "click_mode": "god_view"},
        "entities": [
            {
                "id": "floor",
                "type": "plane",
                "position": [0, 0, 0],
                "size": [15, 9],
            },
            {
                "id": "box_a",
                "type": "box",
                "position": [1, 0, 0.5],
                "size": [1, 1, 1],
                "surface_color": [1, 0, 0],
            },
        ],
    }
    entities = {"floor": _FakeEntity(0), "box_a": _FakeEntity(1)}

    with tempfile.TemporaryDirectory() as tmp:
        payload = build_scene_manifest_payload(
            raw,
            profile="test_env",
            project_root=tmp,
            entities_by_id=entities,
        )
        assert payload["click_god_view"] == 1
        assert payload["scene_origin_active"] == 1
        assert len(payload["entities"]) == 2
        assert payload["entities"][0]["shape_type"] == "plane"

        path = export_offline_scene_manifest(
            raw, entities, project_root=tmp, profile="test_env"
        )
        assert path == scene_manifest_path(tmp, "test_env")
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["profile"] == "test_env"
