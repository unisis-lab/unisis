"""Gallery evidence gates and preservation of source screenshots."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from examples.gallery.compose import compose_multiview, compose_policy


class GalleryTests(unittest.TestCase):
    def test_multiview_preserves_originals_and_requires_attached_synchronized_views(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = {
                "physics_steps_between_captures": 0,
                "time_s": 2.2,
                "cameras": {"wrist": {"mount": "fr3_hand"}},
            }
            originals = {}
            for name, color in [("front", "red"), ("side", "green"), ("wrist", "blue")]:
                path = root / f"{name}.png"
                Image.new("RGB", (1280, 960), color).save(path)
                originals[path] = path.read_bytes()
            (root / "report.json").write_text(json.dumps(report))
            result = compose_multiview(root, root / "composite.png")
            self.assertEqual(result.size, (1600, 660))
            self.assertEqual(result.getpixel((200, 300)), (255, 0, 0))
            self.assertEqual(result.getpixel((700, 300)), (0, 128, 0))
            self.assertEqual(result.getpixel((1300, 300)), (0, 0, 255))
            for path, data in originals.items():
                self.assertEqual(path.read_bytes(), data)
            for steps, mount in [(1, "fr3_hand"), (0, "world")]:
                report["physics_steps_between_captures"] = steps
                report["cameras"]["wrist"]["mount"] = mount
                (root / "report.json").write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    compose_multiview(root, root / "invalid.png")
                self.assertFalse((root / "invalid.png").exists())

    def test_policy_region_hit_without_release_cannot_be_featured(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "report.json").write_text(
                json.dumps(
                    {
                        "success": True,
                        "backend": "genesis",
                        "released_stable_steps": 0,
                    }
                )
            )
            with self.assertRaises(ValueError):
                compose_policy(root, root / "invalid.png")
            self.assertFalse((root / "invalid.png").exists())


if __name__ == "__main__":
    unittest.main()
