"""Native-frame and rendered-image checks for Newton policy observations."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class NewtonCameraLightingTests(unittest.TestCase):
    def test_invalid_light_directions_are_rejected_before_renderer_creation(self):
        from unisis.engine.newton_camera import NewtonSceneCamera

        for direction in ([0, 0, 0], [0, np.nan, -1], [0, np.inf, -1], [0, -1]):
            with (
                self.subTest(direction=direction),
                self.assertRaisesRegex(ValueError, "light_direction"),
            ):
                NewtonSceneCamera(None, {"light_direction": direction})

    @unittest.skipUnless(importlib.util.find_spec("newton"), "requires Newton")
    def test_explicit_light_changes_rgb_only(self):
        import newton
        import warp as wp

        from unisis.engine.newton_camera import NewtonSceneCamera

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform((0, 0, 0.25), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.15, hy=0.12, hz=0.25, color=(0.6, 0.4, 0.2))
        model = builder.finalize(device="cpu")
        state = model.state()
        scene = SimpleNamespace(model=model, state_0=state, _built=True)
        initial_pose = state.body_q.numpy().copy()
        config = {"pos": [0.8, -1, 0.9], "lookat": [0, 0, 0.15], "res": [64, 48]}
        captures = []
        for lighting in (
            {},
            {"light_direction": [0, -0.15, -1]},
            {"light_direction": [0, -0.15, -1], "light_shadows": True},
        ):
            camera = NewtonSceneCamera(scene, {**config, **lighting})
            self.addCleanup(camera.close)
            rendered = camera.render(True)
            sensor = camera.sensor
            self.assertEqual(
                sensor.default_render_config.enable_shadows,
                lighting.get("light_shadows", False),
            )
            albedo = sensor.allocate_image_albedo(1, camera.width, camera.height)
            shape = sensor.allocate_image_shape_index(1, camera.width, camera.height)
            sensor.update(
                state,
                camera.transforms,
                camera.rays,
                albedo_image=albedo,
                shape_index_image=shape,
            )
            captures.append(
                {
                    **rendered,
                    "albedo": albedo.numpy().copy(),
                    "shape": shape.numpy().copy(),
                }
            )
        ambient, *lit = captures
        for image in lit:
            self.assertGreater(
                float(image["rgb"].mean()), float(ambient["rgb"].mean()) + 10
            )
            for key in ("depth", "albedo", "shape"):
                np.testing.assert_array_equal(image[key], ambient[key])
        np.testing.assert_array_equal(state.body_q.numpy(), initial_pose)

    @unittest.skipUnless(importlib.util.find_spec("newton"), "requires Newton")
    def test_forward_depth_matches_geometric_distance(self):
        import newton
        import warp as wp

        from unisis.engine.newton_camera import NewtonSceneCamera

        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform((0, 0, 0), wp.quat_identity()))
        # Box face along +Y sits at y = 0.25.
        builder.add_shape_box(body, hx=1.0, hy=0.25, hz=1.0)
        model = builder.finalize(device="cpu")
        state = model.state()
        scene = SimpleNamespace(model=model, state_0=state, _built=True)
        camera = NewtonSceneCamera(
            scene,
            {
                "pos": [0.0, 1.25, 0.0],
                "lookat": [0.0, 0.0, 0.0],
                "res": [32, 32],
                "near": 0.2,
                "far": 10.0,
            },
        )
        self.addCleanup(camera.close)
        depth = camera.render(True)["depth"]
        # True optical-axis distance from y=1.25 to box front face y=0.25 is 1.0 m.
        self.assertAlmostEqual(float(depth[16, 16]), 1.0, delta=1e-3)

    @unittest.skipUnless(importlib.util.find_spec("newton"), "requires Newton")
    def test_primitive_surface_color_is_rendered_by_newton_camera(self):
        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig

        sim = Unisis(backend="newton", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        sim.add_entity({"type": "plane"})
        sim.add_entity(
            {
                "type": "box",
                "size": [0.16, 0.16, 0.16],
                "position": [-0.18, 0.0, 0.08],
                "fixed": True,
                "surface_color": [0.9, 0.2, 0.2],
            }
        )
        sim.add_entity(
            {
                "type": "box",
                "size": [0.16, 0.16, 0.16],
                "position": [0.18, 0.0, 0.08],
                "fixed": True,
                "surface_color": [0.2, 0.85, 0.2],
            }
        )
        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(gravity=(0, 0, -9.81)),
        )
        cam = sim.add_scene_camera(
            {
                "pos": [0.0, -0.9, 0.35],
                "lookat": [0.0, 0.0, 0.08],
                "res": [96, 64],
                "fov": 50,
                "output": ["rgb"],
            }
        )
        sim.build_scene()
        rgb = sim.get_sensor_output(cam)["rgb"].astype(np.int16)
        self.assertEqual(rgb.shape, (64, 96, 3))
        left = rgb[:, :48]
        right = rgb[:, 48:]
        red_mask = (
            (left[..., 0] > 80)
            & ((left[..., 0] - left[..., 1]) > 50)
            & ((left[..., 0] - left[..., 2]) > 50)
        )
        green_mask = (
            (right[..., 1] > 80)
            & ((right[..., 1] - right[..., 0]) > 50)
            & ((right[..., 1] - right[..., 2]) > 50)
        )
        self.assertGreater(int(red_mask.sum()), 20)
        self.assertGreater(int(green_mask.sum()), 20)


@unittest.skipUnless(
    importlib.util.find_spec("newton") and importlib.util.find_spec("mujoco"),
    "requires Newton and MuJoCo",
)
class NewtonPolicyCameraTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_mjcf_authored_frames_survive_fixed_collapse_and_multiple_imports(self):
        import mujoco

        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig

        xml = """<mujoco model="frames"><worldbody>
          <body name="root" pos="0.2 -0.3 0.5" quat="0.9238795 0 0 0.3826834">
            <freejoint/><geom type="box" size="0.04 0.03 0.02" mass="1"/>
            <body name="child" pos="0.12 0.03 -0.02" quat="0.9659258 0.258819 0 0">
              <geom type="box" size="0.02 0.01 0.03" mass="0.2"/>
              <site name="goal" pos="0.02 -0.03 0.07"/>
            </body>
          </body></worldbody></mujoco>"""
        path = self.directory / "frames.xml"
        path.write_text(xml)
        native = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(native)
        mujoco.mj_forward(native, data)
        sim = Unisis(backend="newton", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        entities = [
            sim.add_entity(
                {"type": "mjcf", "file": str(path), "collapse_fixed_joints": collapse}
            )
            for collapse in (False, True)
        ]
        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            newton_solver="steel",
            add_ground_plane=False,
            sim_options=SimOptionsConfig(gravity=(0, 0, 0)),
        )
        sim.build_scene(sync_entity_pose=False)
        # Importing/collapsing the second asset must not collapse the first asset.
        self.assertEqual(entities[0]._backend_entity.body_end, 2)
        self.assertEqual(sim.get_scene().model.body_count, 3)
        for entity in entities:
            for name in ("root", "child"):
                with self.subTest(
                    collapse=bool(entity._backend_entity._link_body_indices), name=name
                ):
                    pos, quat = entity.get_link_pose(name)
                    np.testing.assert_allclose(pos, data.body(name).xpos, atol=2e-7)
                    self.assertAlmostEqual(
                        abs(float(quat @ data.body(name).xquat)), 1, places=6
                    )
            pos, quat = entity.get_link_pose("child")
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, quat)
            # Goal checkers compose the XML site's local offset with this frame.
            site = pos + rotation.reshape(3, 3) @ native.site("goal").pos
            np.testing.assert_allclose(site, data.site("goal").xpos, atol=2e-7)
            np.testing.assert_allclose(entity.get_link_pose(0)[0], pos)
            with self.assertRaisesRegex(ValueError, "missing|not found"):
                entity.get_link_pose("not_a_link")

    def _textured_plane(self, *, repeat="3 3", uniform="true", extra=""):
        from PIL import Image

        texture = np.zeros((64, 64, 3), dtype=np.uint8)
        texture[:32, :32] = [255, 0, 0]
        texture[:32, 32:] = [0, 255, 0]
        texture[32:, :32] = [0, 0, 255]
        texture[32:, 32:] = [255, 255, 0]
        Image.fromarray(texture).save(self.directory / "texture.png")
        path = self.directory / "plane.xml"
        path.write_text(f"""<mujoco><visual><headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/></visual>
          <asset><texture name="texture" type="2d" file="texture.png" {extra}/>
            <material name="surface" texture="texture" texrepeat="{repeat}" texuniform="{uniform}" reflectance="0"/></asset>
          <worldbody><camera name="reference" pos="0 0 1.8" quat="1 0 0 0" fovy="60"/>
            <geom name="floor" type="plane" size="3 3 0.1" material="surface"/>
          </worldbody></mujoco>""")
        return path

    def _plane_builder(self, path):
        import newton

        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(path), ignore_names=[])
        return builder

    def test_textured_plane_only_replaces_visible_surface(self):
        import newton

        from unisis.engine.newton_mjcf_visuals import add_textured_plane_visuals

        path = self._textured_plane()
        builder = self._plane_builder(path)
        original_flags = builder.shape_flags[0]
        original_mass = list(builder.body_mass)
        add_textured_plane_visuals(builder, path, 0)
        self.assertEqual(builder.shape_count, 2)
        self.assertEqual(builder.body_mass, original_mass)
        self.assertEqual(
            builder.shape_flags[0], original_flags & ~int(newton.ShapeFlags.VISIBLE)
        )
        self.assertEqual(builder.shape_flags[1], int(newton.ShapeFlags.VISIBLE))
        np.testing.assert_allclose(
            builder.shape_transform[0], builder.shape_transform[1]
        )
        path = self._textured_plane(extra='hflip="true"')
        with self.assertRaisesRegex(ValueError, "unflipped"):
            add_textured_plane_visuals(self._plane_builder(path), path, 0)

    @unittest.skipIf(
        sys.platform.startswith("linux")
        and not (
            os.environ.get("DISPLAY")
            or os.environ.get("MUJOCO_GL") in ("egl", "osmesa")
        ),
        "requires a MuJoCo rendering context",
    )
    def test_floor_uv_matches_native_render_and_camera_pose_updates(self):
        import mujoco
        import newton

        from unisis.engine.newton_camera import NewtonSceneCamera
        from unisis.engine.newton_mjcf_visuals import add_textured_plane_visuals

        path = self._textured_plane()
        native = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(native)
        mujoco.mj_forward(native, data)
        with mujoco.Renderer(native, height=96, width=96) as renderer:
            renderer.update_scene(data, camera="reference")
            reference = renderer.render().copy()
        builder = self._plane_builder(path)
        add_textured_plane_visuals(builder, path, 0)
        model = builder.finalize(device="cpu")
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        camera = NewtonSceneCamera(
            SimpleNamespace(model=model, state_0=state, _built=True),
            {
                "pos": [0, 0, 1.8],
                "lookat": [0, 0, 0],
                "up": [0, 1, 0],
                "res": [96, 96],
                "fov": 60,
            },
        )
        self.addCleanup(camera.close)
        result = camera.render(False)["rgb"]
        colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=float)
        colors /= np.linalg.norm(colors, axis=-1, keepdims=True)

        def color_classes(image):
            values = image.astype(float)
            values /= np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1)
            return np.argmax(values @ colors.T, axis=-1)

        # Native lighting/antialiasing differs; compare color regions, not exposure.
        # This detects flipped UVs, wrong world scale, or a half-tile phase shift.
        self.assertGreater(
            np.mean(color_classes(reference) == color_classes(result)), 0.97
        )
        before = camera.transforms.numpy().copy()
        with self.assertRaisesRegex(ValueError, "parallel"):
            camera.set_pose(pos=[0, 0, 1.8], lookat=[0, 0, 0], up=[0, 0, 1])
        np.testing.assert_array_equal(camera.transforms.numpy(), before)
        camera.set_pose(pos=[0.15, 0, 1.8], lookat=[0.15, 0, 0], up=[0, 1, 0])
        np.testing.assert_allclose(camera.transforms.numpy()[0, :3], [0.15, 0, 1.8])
        moved = camera.render(False)["rgb"]
        self.assertGreater(np.mean(color_classes(moved) != color_classes(result)), 0.25)

    def test_default_and_auto_light_direction_presets_and_config_roundtrip(self):
        from unisis.engine.newton_camera import (
            DEFAULT_LIGHT_DIRECTION,
            NewtonSceneCamera,
        )
        from unisis.sensors.camera import RGBCameraConfig

        expected = np.asarray(DEFAULT_LIGHT_DIRECTION, dtype=np.float64)
        expected /= np.linalg.norm(expected)
        for preset in ("default", "AUTO", " default "):
            cam = NewtonSceneCamera(None, {"light_direction": preset})
            np.testing.assert_allclose(cam.light_direction, expected)
        with self.assertRaisesRegex(ValueError, "light_direction"):
            NewtonSceneCamera(None, {"light_direction": "invalid_preset"})

        plain_cfg = RGBCameraConfig.from_dict({"pos": [0.5, 0.0, 0.5]}).to_dict()
        self.assertNotIn("light_direction", plain_cfg)
        self.assertNotIn("light_shadows", plain_cfg)

        lit_cfg = RGBCameraConfig.from_dict(
            {"light_direction": "default", "light_shadows": True}
        ).to_dict()
        self.assertEqual(lit_cfg["light_direction"], "default")
        self.assertTrue(lit_cfg["light_shadows"])

        vec_cfg = RGBCameraConfig.from_dict(
            {"light_direction": [0.0, -0.15, -1.0], "light_shadows": False}
        ).to_dict()
        self.assertEqual(vec_cfg["light_direction"], [0.0, -0.15, -1.0])
        self.assertFalse(vec_cfg["light_shadows"])
