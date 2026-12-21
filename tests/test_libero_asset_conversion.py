"""Native compiler inertia selection must survive visual-group conversion."""

import copy
import importlib.util
import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.policies.convert_libero_assets import (
    ASSETS_ROOT,
    convert_asset,
    main,
    standard_sources,
    validate_visual_asset,
    visual_tree,
)

ROOT = Path(__file__).resolve().parents[1]
NATIVE_BASE = next(
    ROOT.glob("profiles/libero/.venv/lib/python*/site-packages/robosuite/models/assets/base.xml"),
    None,
)


def native_model(source, base):
    """Assemble under robosuite's actual parent compiler, not asset defaults.

    robosuite MujocoXML.merge does not import object compiler elements. Use its
    installed base.xml and copy the object's bodies/assets, resolving resources
    as MujocoXML does. This requires no graphics, simulation steps or policies.
    """
    import mujoco

    root = ET.parse(base).getroot()
    obj = ET.parse(source).getroot()
    source_compiler = obj.find("compiler")
    directories = source_compiler.attrib if source_compiler is not None else {}
    for asset in obj.findall("asset/*"):
        asset = copy.deepcopy(asset)
        if "file" in asset.attrib:
            directory = directories.get("meshdir" if asset.tag == "mesh" else "texturedir", "")
            asset.set("file", str((source.parent / directory / asset.get("file")).resolve()))
        root.find("asset").append(asset)
    root.find("worldbody").extend(copy.deepcopy(list(obj.find("worldbody"))))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def full_inertias(model):
    import mujoco

    result = []
    for inertia, quaternion in zip(model.body_inertia, model.body_iquat):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quaternion)
        rotation = matrix.reshape(3, 3)
        result.append(rotation @ np.diag(inertia) @ rotation.T)
    return np.asarray(result)


@unittest.skipUnless(NATIVE_BASE is not None, "requires synced native LIBERO profile")
class LiberoAssetConversionTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
    def test_all_standard_assets_keep_native_inertia_and_geometry(self):
        import mujoco

        sources = standard_sources(ASSETS_ROOT)
        if not sources:
            self.skipTest("requires LIBERO assets submodule")
        self.assertTrue(any(source.stem == "alphabet_soup" for source in sources))
        self.assertTrue(any(source.stem == "basket" for source in sources))
        with tempfile.TemporaryDirectory() as directory:
            for source in sources:
                with self.subTest(asset=source.stem):
                    output = Path(directory) / source.relative_to(ASSETS_ROOT)
                    convert_asset(source, output, NATIVE_BASE)
                    reference = native_model(source, NATIVE_BASE)
                    converted = mujoco.MjModel.from_xml_path(str(output))
                    # Comparing full tensors avoids principal-axis sign/order ambiguity.
                    for field in ("body_mass", "body_ipos"):
                        np.testing.assert_allclose(
                            getattr(converted, field), getattr(reference, field), rtol=2e-12, atol=1e-14
                        )
                    np.testing.assert_allclose(full_inertias(converted), full_inertias(reference), rtol=2e-12, atol=1e-14)
                    # Inertia correction must not be a geometry/friction/material change.
                    for field in (
                        "geom_type", "geom_dataid", "geom_bodyid", "geom_size", "geom_pos", "geom_quat",
                        "geom_contype", "geom_conaffinity", "geom_friction", "geom_solref", "geom_solimp",
                        "geom_margin", "geom_gap", "geom_rgba", "geom_matid", "site_pos", "site_quat", "site_size",
                    ):
                        np.testing.assert_array_equal(getattr(converted, field), getattr(reference, field))
                    np.testing.assert_array_equal(
                        converted.geom_group, np.where(reference.geom_group == 0, 3, reference.geom_group)
                    )
                    if source.stem == "alphabet_soup":
                        # The old standalone compiler counted the non-colliding visual mesh.
                        old = mujoco.MjModel.from_xml_path(str(source))
                        self.assertGreater(float(old.body_mass.sum()), 2 * float(reference.body_mass.sum()))

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
    def test_explicit_inertial_and_visual_explicit_mass_keep_native_semantics(self):
        import mujoco

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "object.xml"
            source.write_text('''<mujoco><worldbody><body name="explicit"><freejoint/>
              <inertial mass="2" pos=".01 .02 .03" diaginertia=".02 .03 .04"/>
              <geom group="0" type="box" size=".01 .02 .03" density="100"/>
              <geom group="1" type="sphere" size=".04" mass="5" contype="0" conaffinity="0"/>
              <body name="derived" pos=".1 .2 .3">
                <geom group="0" type="box" size=".01 .02 .03" density="100"/>
                <geom group="1" type="sphere" size=".04" mass="5" contype="0" conaffinity="0"/>
              </body></body></worldbody></mujoco>''')
            output = Path(directory) / "converted.xml"
            convert_asset(source, output, NATIVE_BASE)
            reference = native_model(source, NATIVE_BASE)
            converted = mujoco.MjModel.from_xml_path(str(output))
            np.testing.assert_array_equal(converted.body_mass, reference.body_mass)
            np.testing.assert_array_equal(converted.body_ipos, reference.body_ipos)
            np.testing.assert_array_equal(full_inertias(converted), full_inertias(reference))
            self.assertEqual(converted.body("explicit").mass[0], 2)
            self.assertAlmostEqual(converted.body("derived").mass[0], .0048)

    @unittest.skipUnless(importlib.util.find_spec("newton") and importlib.util.find_spec("mujoco"), "requires Newton and MuJoCo")
    def test_real_newton_import_keeps_native_soup_and_basket_inertia(self):
        import newton
        import warp as wp

        with tempfile.TemporaryDirectory() as directory, wp.ScopedDevice("cpu"):
            for source in standard_sources(ASSETS_ROOT):
                if source.stem not in {"alphabet_soup", "basket"}:
                    continue
                with self.subTest(asset=source.stem):
                    output = Path(directory) / source.relative_to(ASSETS_ROOT)
                    convert_asset(source, output, NATIVE_BASE)
                    reference = native_model(source, NATIVE_BASE)
                    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                    builder.add_mjcf(str(output), ignore_names=[])
                    for mesh in builder.shape_source:
                        if mesh is not None and hasattr(mesh, "vertices"):
                            self.assertTrue(np.isfinite(np.asarray(mesh.vertices)).all())
                    model = builder.finalize(device="cpu")
                    index = next(i for i, label in enumerate(model.body_label) if label.split("/")[-1] == "object")
                    native_index = reference.body("object").id
                    np.testing.assert_allclose(model.body_mass.numpy()[index], reference.body_mass[native_index], rtol=2e-6)
                    np.testing.assert_allclose(model.body_com.numpy()[index], reference.body_ipos[native_index], rtol=2e-6, atol=1e-8)
                    np.testing.assert_allclose(model.body_inertia.numpy()[index], full_inertias(reference)[native_index], rtol=2e-5, atol=1e-10)

    def test_read_only_preflight_rejects_old_canonical_but_skips_scene_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "stable_hope_objects/test/test.xml"
            source.parent.mkdir(parents=True)
            source.write_text('<mujoco><worldbody><body><geom group="0" type="sphere" size=".1"/></body></worldbody></mujoco>')
            converted = source.with_name("test_unisis_visual.xml")
            converted.write_text(source.read_text().replace('group="0"', 'group="3"'))
            with self.assertRaisesRegex(ValueError, "convert_libero_assets --in-place"):
                validate_visual_asset(converted)
            convert_asset(source, converted, NATIVE_BASE)
            self.assertTrue(validate_visual_asset(converted))
            self.assertFalse(validate_visual_asset(Path(directory) / "scenes/floor_unisis_visual.xml"))
            self.assertFalse(validate_visual_asset(source.with_name("test_mirror_unisis_visual.xml")))

    def test_check_cli_does_not_count_unsupported_sources_or_load_native_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "stable_hope_objects/test/test.xml"
            source.parent.mkdir(parents=True)
            source.write_text('<mujoco><worldbody><body><geom group="4" type="sphere" size=".1"/></body></worldbody></mujoco>')
            source.with_name("test_unisis_visual.xml").write_text(source.read_text())
            output = io.StringIO()
            with patch("examples.policies.convert_libero_assets.native_base_path", side_effect=AssertionError("must not load native runtime")):
                with redirect_stdout(output):
                    main(["--check", "--assets-root", directory])
                self.assertIn("Skipped unsupported asset:", output.getvalue())
                self.assertIn("for 0 standard objects", output.getvalue())
                with self.assertRaisesRegex(ValueError, "outside the supported"):
                    main(["--check", "--assets-root", directory, "--source", str(source)])

    def test_rejects_ambiguous_sources_and_custom_visual_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "object.xml"
            valid = '<mujoco><worldbody><body><geom group="0" type="sphere" size=".1"/></body></worldbody></mujoco>'
            for invalid in (
                valid.replace('group="0"', 'group="4"'),
                valid.replace('group="0"', ''),
                valid.replace('<worldbody>', '<default><geom group="0"/></default><worldbody>'),
                valid.replace('<body>', '<body><joint/>'),
                valid.replace('<worldbody>', '<compiler inertiafromgeom="true"/><worldbody>'),
            ):
                source.write_text(invalid)
                with self.subTest(xml=invalid), self.assertRaises(ValueError):
                    visual_tree(source, NATIVE_BASE)
            source.write_text(valid)
            converted = source.with_name("object_unisis_visual.xml")
            converted.write_text(valid.replace('group="0"', 'group="3"').replace('size=".1"', 'size=".2"'))
            with self.assertRaisesRegex(ValueError, "custom visual conversion"):
                convert_asset(source, Path(directory) / "new.xml", NATIVE_BASE)
            self.assertIn('size=".2"', converted.read_text())
            with self.assertRaisesRegex(ValueError, "native source"):
                convert_asset(source, source, NATIVE_BASE)


if __name__ == "__main__":
    unittest.main()
