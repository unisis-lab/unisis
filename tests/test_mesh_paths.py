"""Mesh caches belong to the checkout/workspace, not the Python package."""

import json
import tempfile
import threading
import unittest
from contextlib import chdir
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

from unisis.utils import paths


class ProjectRootTests(unittest.TestCase):
    def test_unity_rgb24_decodes_bottom_left_rows_to_top_left(self):
        import base64

        import numpy as np

        from unisis.engine.sync.server import UnitySyncServer

        raw = bytes([0, 0, 255, 255, 0, 0])  # bottom blue, top red
        rgb, shape = UnitySyncServer.decode_camera_frame_rgb24({
            "format": "rgb24", "width": 1, "height": 2, "channels": 3,
            "data_b64": base64.b64encode(raw).decode(),
        })
        self.assertEqual(shape, (1, 2))
        np.testing.assert_array_equal(rgb[:, 0], [[255, 0, 0], [0, 0, 255]])

    def test_native_backend_cache_tracks_source_and_backend_identity(self):
        from types import SimpleNamespace

        from unisis.engine.data.collectors.mesh_cache import compute_source_fingerprint
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary) / "a.urdf", Path(temporary) / "b.urdf"
            a.write_text("robot a")
            b.write_text("robot b")
            first = MuJoCoEntity("entity_1", "urdf", config={"file": str(a)})
            second = MuJoCoEntity("entity_1", "urdf", config={"file": str(b)})
            fingerprint = lambda entity: compute_source_fingerprint(entity, entity_idx=1)
            initial = fingerprint(first)
            self.assertNotEqual(initial, fingerprint(second))
            self.assertNotEqual(initial, fingerprint(SimpleNamespace(config=first.config)))
            a.write_text("changed robot geometry")
            self.assertNotEqual(initial, fingerprint(first))

    def test_checkout_wins_over_an_unrelated_working_directory(self):
        checkout = Path(paths.__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            Path("pyproject.toml").touch()
            self.assertEqual(paths.resolve_project_root(), str(checkout))

    def test_installed_package_uses_working_directory(self):
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            installed_module = Path(temporary) / "site-packages/unisis/utils/paths.py"
            with patch.object(paths, "__file__", str(installed_module)):
                self.assertEqual(paths.resolve_project_root(), str(Path.cwd()))

    def test_collectors_and_resolvers_share_root_and_honor_overrides(self):
        from unisis.engine.data.collectors.mesh_genesis import GenesisMeshCollector
        from unisis.engine.data.collectors.mesh_newton import NewtonMeshCollector
        from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
        from unisis.engine.data.resolvers.texture import TextureResolver
        from unisis.engine.data.resolvers.urdf_material import URDFMaterialResolver
        from unisis.engine.entities.type import TypeRecognizer

        factories = [
            lambda **kw: GenesisMeshCollector(TypeRecognizer(), **kw),
            NewtonMeshCollector,
            MuJoCoMeshCollector,
            TextureResolver,
            URDFMaterialResolver,
        ]
        checkout = paths.resolve_project_root()
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            for factory in factories:
                with self.subTest(factory=factory):
                    self.assertEqual(factory().project_root, checkout)
                    self.assertEqual(
                        factory(project_root=temporary).project_root, temporary
                    )


class MeshCacheTests(unittest.TestCase):
    def test_each_backend_saves_and_advertises_the_new_relative_path(self):
        from unisis.engine.data.collectors.mesh_genesis import GenesisMeshCollector
        from unisis.engine.data.collectors.mesh_newton import NewtonMeshCollector
        from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
        from unisis.engine.entities.type import TypeRecognizer

        mesh = {
            "entity_idx": 1,
            "entity_uid": "robot",
            "entity_name": "robot",
            "links": [{"link_name": "base", "geoms": []}],
        }
        with tempfile.TemporaryDirectory() as temporary:
            collectors = [
                GenesisMeshCollector(TypeRecognizer(), project_root=temporary),
                NewtonMeshCollector(project_root=temporary),
                MuJoCoMeshCollector(project_root=temporary),
            ]
            for collector in collectors:
                with self.subTest(collector=type(collector).__name__):
                    absolute, relative = collector.save_to_file(mesh)
                    expected = "outputs/render_mesh_data/entity_1_robot.json"
                    self.assertEqual(relative, expected)
                    self.assertEqual(Path(absolute), Path(temporary) / expected)
                    self.assertEqual(json.loads(Path(absolute).read_text()), mesh)
                    message = collector.create_file_message(mesh, absolute, relative)
                    self.assertEqual(message["file_path_relative"], expected)
                    self.assertEqual(message["project_root"], temporary)

    def test_mesh_round_trip_uses_output_directory_and_relative_paths(self):
        from unisis.engine.data.collectors.mesh_cache import (
            save_mesh_cache,
            try_load_cached_mesh,
        )

        mesh = {"links": [{"link_name": "base", "geoms": []}]}
        with tempfile.TemporaryDirectory() as temporary:
            absolute, relative = save_mesh_cache(
                temporary, "robot", mesh, source_fingerprint="source-v1"
            )
            expected = "outputs/render_mesh_data/mesh_robot.json"
            self.assertEqual(relative, expected)
            self.assertEqual(Path(absolute), Path(temporary) / expected)
            self.assertTrue(Path(absolute).with_suffix(".meta.json").is_file())
            cached, loaded_absolute, loaded_relative = try_load_cached_mesh(
                temporary,
                "robot",
                source_fingerprint="source-v1",
                entity_idx=7,
                entity_uid="current-robot",
            )
            self.assertEqual((loaded_absolute, loaded_relative), (absolute, relative))
            self.assertEqual(cached["links"], mesh["links"])
            self.assertEqual(cached["entity_idx"], 7)
            self.assertFalse((Path(temporary) / "render_mesh_data").exists())

    def test_texture_staging_reuses_the_canonical_relative_path(self):
        from unisis.engine.data.collectors.texture_staging import (
            stage_texture_for_unity,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "texture.png"
            source.write_bytes(b"texture-content")
            relative = stage_texture_for_unity(temporary, str(source))
            texture_dir = Path("outputs/render_mesh_data/textures")
            self.assertEqual(Path(relative).parent, texture_dir)
            self.assertEqual((root / relative).read_bytes(), source.read_bytes())
            for texture_path in (str(source), relative, relative.replace("/", "\\")):
                self.assertEqual(
                    stage_texture_for_unity(temporary, texture_path), relative
                )
            self.assertEqual(list((root / texture_dir).iterdir()), [root / relative])

    def test_scene_manifest_and_mesh_references_share_the_cache_directory(self):
        from unisis.validation.scene_cache import (
            build_scene_manifest_payload,
            manifest_exists,
            write_scene_manifest,
        )

        with tempfile.TemporaryDirectory() as temporary:
            payload = build_scene_manifest_payload(
                {"entities": [{"id": "robot", "type": "mesh", "file": "robot.obj"}]},
                profile="test-scene",
                project_root=temporary,
                entities_by_id={},
            )
            written = Path(write_scene_manifest(temporary, "test-scene", payload))
            self.assertEqual(
                written,
                Path(temporary)
                / "outputs/render_mesh_data/scenes/test-scene/manifest.json",
            )
            self.assertTrue(manifest_exists(temporary, "test-scene"))
            self.assertEqual(
                json.loads(written.read_text())["entities"][0]["mesh_json_relative"],
                "outputs/render_mesh_data/mesh_robot.json",
            )

    def test_http_routes_serve_meshes_and_textures_from_the_new_directory(self):
        from unisis.engine.data.collectors.mesh_cache import mesh_cache_dir
        from unisis.engine.sync.server import _make_mesh_file_handler

        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(mesh_cache_dir(temporary))
            self.assertEqual(cache, Path(temporary) / "outputs/render_mesh_data")
            (cache / "textures").mkdir(parents=True)
            (cache / "mesh_robot.json").write_bytes(b'{"links": []}')
            (cache / "textures/test.png").write_bytes(b"texture-content")
            server = HTTPServer(("127.0.0.1", 0), _make_mesh_file_handler(str(cache)))
            worker = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
            )
            worker.start()
            connection = HTTPConnection(*server.server_address, timeout=5)
            try:
                for route, expected, content_type in [
                    ("/mesh/mesh_robot.json", b'{"links": []}', "application/json"),
                    ("/textures/test.png", b"texture-content", "image/png"),
                ]:
                    with self.subTest(route=route):
                        connection.request("GET", route)
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.getheader("Content-Type"), content_type)
                        self.assertEqual(response.read(), expected)
            finally:
                connection.close()
                server.shutdown()
                worker.join(timeout=5)
                server.server_close()


if __name__ == "__main__":
    unittest.main()
