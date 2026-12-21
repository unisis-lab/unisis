"""Regression tests for upstream updates cleanly adapted into unisis-lab/unisis."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from unisis import Unisis
from unisis.engine.config import Device
from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
from unisis.engine.data.collectors.mujoco_state import MuJoCoStateCollector
from unisis.engine.data.recording.backends import LeRobotDatasetBackend
from unisis.engine.data.recording.backends.lerobot_dataset import (
    drop_interrupted_dataset_files,
)
from unisis.engine.mujoco_engine import (
    entity_config_is_deformable,
    flexcomp_xml_from_entity_config,
)
from unisis.engine.sync.server import UnitySyncServer
from unisis.synthesis.libero_goal_checker.object_states import LiberoRegionState
from unisis.teleop.devices.external_usb_camera import (
    pick_external_usb_camera,
    pick_wrist_usb_camera,
)
from unisis.teleop.devices.so101_remote.local_feetech import (
    WRIST_ROLL_MAX_STEP_DEG,
    So101LocalFeetechDriver,
)
from unisis.teleop.performance_profile import TeleopPerformanceProfile
from unisis.teleop.retarget.franka import (
    FrankaHandTarget,
    FrankaTeleopCalibration,
    LockedWristRoll,
    _control_cardinal,
    _packet_hand_openness,
    _packet_palm_across,
    _palm_rotation,
    apply_palm_depth_forward,
    apply_palm_image_height,
    apply_palm_image_lateral,
    franka_teleop_calibration_for_mount,
)
from unisis.validation.scene import materialize_scene
from unisis.validation.spec import load_scene_yaml


class UpstreamAbsorptionTests(unittest.TestCase):
    def test_flexcomp_xml_and_jelly_flex_scene_simulation_and_collectors(self) -> None:
        xml = flexcomp_xml_from_entity_config(
            {
                "id": "cloth",
                "type": "flex",
                "position": [0.0, 0.0, 0.5],
                "flex": {
                    "kind": "grid",
                    "dim": 2,
                    "count": [4, 4, 1],
                    "spacing": [0.05, 0.05, 0.05],
                    "yield": 0.02,
                    "elasticity": {"young": 1000.0},
                },
            }
        )
        self.assertIn("<flexcomp", xml)
        self.assertIn('yield="0.02"', xml)
        self.assertTrue(entity_config_is_deformable({"type": "flex"}))
        self.assertTrue(entity_config_is_deformable({"soft": True}))

        scene_yaml = Path("examples/synthesis/scene_yaml/soft/jelly_flex.yaml").resolve()
        spec = load_scene_yaml(scene_yaml)
        sim = Unisis(backend="mujoco", service=None, device=Device.CPU)
        sim.initialize()
        entities, _aliases = materialize_scene(
            sim,
            spec,
            bundle_path=scene_yaml,
            show_viewer=False,
            enable_unity_sync=False,
        )
        try:
            scene_wrapper = sim.get_scene()
            import mujoco

            self.assertEqual(int(scene_wrapper.model.nflex), 1)
            self.assertEqual(
                int(scene_wrapper.model.opt.integrator),
                int(mujoco.mjtIntegrator.mjINT_DISCRETE),
            )
            jelly = entities["jelly"]
            mesh_col = MuJoCoMeshCollector()
            self.assertTrue(mesh_col.is_mesh_entity(jelly))
            self.assertTrue(mesh_col.is_deformable_entity(jelly))
            mesh_data = mesh_col.collect_mesh_data(jelly)
            self.assertTrue(any(link.get("deformable") for link in mesh_data["links"]))

            state0 = mesh_col.collect_all_flex_vertex_state(scene_wrapper)
            self.assertIsNotNone(state0)
            z0 = state0["flexes"][0]["vertices"][2::3]
            for _ in range(10):
                sim.step()
            state1 = mesh_col.collect_all_flex_vertex_state(scene_wrapper)
            z1 = state1["flexes"][0]["vertices"][2::3]
            self.assertLess(float(np.mean(z1)), float(np.mean(z0)))

            state_col = MuJoCoStateCollector()
            scene_state = state_col.collect_state(scene_wrapper)
            names = {e["name"] for e in scene_state["entities"]}
            self.assertIn("jelly", names)

            # Verify UnitySyncServer sends deformable_state on connected throttled tick.
            sent: list[str] = []
            server = UnitySyncServer.__new__(UnitySyncServer)
            server.transport = MagicMock()
            server.transport.is_connected.return_value = True
            server.transport.send_immediate.side_effect = lambda s: sent.append(s) or True
            server.mesh_data_collector = mesh_col
            server.state_data_collector = state_col
            server.entities_for_mesh = list(scene_wrapper.entity_refs)
            server._resolve_backend_entity = lambda e: (getattr(e, "_backend_entity", e), getattr(e, "idx", 0))
            ok = server.send_deformable_state(scene_wrapper)
            self.assertTrue(ok)
            self.assertEqual(len(sent), 1)
            payload = json.loads(sent[0])
            self.assertEqual(payload["type"], "deformable_state")
            self.assertEqual(payload["entity_idx"], jelly.get_backend_index())
        finally:
            sim.close_scene()

    def test_mujoco_multi_mjcf_attach_scopes_bodies_and_strips_fixed_freejoint(self) -> None:
        obj_mjcf = """<mujoco model="prop">
          <worldbody>
            <body name="object">
              <freejoint/>
              <geom name="box" type="box" size="0.03 0.03 0.03" rgba="1 0 0 1"/>
            </body>
          </worldbody>
        </mujoco>"""
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "p1.xml"
            p2 = Path(tmpdir) / "p2.xml"
            p1.write_text(obj_mjcf, encoding="utf-8")
            p2.write_text(obj_mjcf, encoding="utf-8")

            sim = Unisis(backend="mujoco", service=None, device=Device.CPU)
            sim.initialize()
            e1 = sim.add_entity(
                {"id": "prop_a", "type": "mjcf", "file": str(p1), "position": [0.2, 0.0, 0.5]}
            )
            e2 = sim.add_entity(
                {
                    "id": "prop_b",
                    "type": "mjcf",
                    "file": str(p2),
                    "position": [-0.2, 0.1, 0.4],
                    "fixed": True,
                }
            )
            sim.create_scene(auto_build=True, show_viewer=False, enable_unity_sync=False)
            try:
                be1 = e1._backend_entity
                be2 = e2._backend_entity
                self.assertTrue(set(be1._body_ids).isdisjoint(set(be2._body_ids)))
                self.assertEqual(len(be1._joint_ids), 1)
                self.assertEqual(len(be2._joint_ids), 0)
                np.testing.assert_allclose(sim.get_scene().data.xpos[be1._body_id], [0.2, 0.0, 0.5], atol=1e-4)
                np.testing.assert_allclose(sim.get_scene().data.xpos[be2._body_id], [-0.2, 0.1, 0.4], atol=1e-4)
            finally:
                sim.close_scene()

    @unittest.skipUnless(
        Path("assets/libero/assets/scenes/libero_tabletop_base_style_unisis_visual.xml").is_file(),
        "requires assets submodule LIBERO scenes",
    )
    def test_libero_spatial_mujoco_scene_builds_and_steps(self) -> None:
        scene_yaml = Path(
            "examples/synthesis/scene_yaml/libero/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.yaml"
        ).resolve()
        spec = load_scene_yaml(scene_yaml)
        sim = Unisis(backend="mujoco", service=None, device=Device.CPU)
        sim.initialize()
        entities, _aliases = materialize_scene(
            sim,
            spec,
            bundle_path=scene_yaml,
            show_viewer=False,
            enable_unity_sync=False,
        )
        try:
            for _ in range(5):
                sim.step()
            r = entities["franka"]._backend_entity
            b1 = entities["akita_black_bowl_1"]._backend_entity
            plate = entities["plate_1"]._backend_entity
            cab = entities["wooden_cabinet_1"]._backend_entity
            self.assertTrue(set(r._body_ids).isdisjoint(set(b1._body_ids)))
            self.assertTrue(set(b1._body_ids).isdisjoint(set(plate._body_ids)))
            cab_quat = sim.get_scene().data.xquat[cab._body_id]
            self.assertFalse(np.allclose(cab_quat, [1.0, 0.0, 0.0, 0.0], atol=1e-2))
        finally:
            sim.close_scene()

    def test_drop_interrupted_dataset_files_and_clean_resume(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "local/ds")
            ep_dir = os.path.join(root, "meta", "episodes", "chunk-000")
            data_dir = os.path.join(root, "data", "chunk-000")
            os.makedirs(ep_dir)
            os.makedirs(data_dir)
            ep_schema = pa.schema(
                [
                    ("episode_index", pa.int64()),
                    ("length", pa.int64()),
                    ("dataset_from_index", pa.int64()),
                    ("dataset_to_index", pa.int64()),
                    ("data/chunk_index", pa.int64()),
                    ("data/file_index", pa.int64()),
                ]
            )
            pq.write_table(
                pa.table(
                    {
                        "episode_index": [0],
                        "length": [2],
                        "dataset_from_index": [0],
                        "dataset_to_index": [2],
                        "data/chunk_index": [0],
                        "data/file_index": [0],
                    },
                    schema=ep_schema,
                ),
                os.path.join(ep_dir, "file-000.parquet"),
            )
            pq.write_table(
                pa.table(
                    {
                        "observation.state": [[0.0], [1.0]],
                        "action": [[0.0], [1.0]],
                        "episode_index": [0, 0],
                        "index": [0, 1],
                    }
                ),
                os.path.join(data_dir, "file-000.parquet"),
            )
            with open(os.path.join(ep_dir, "file-001.parquet"), "wb") as handle:
                handle.write(b"PAR1" + b"\x00" * 32)
            with open(os.path.join(data_dir, "file-001.parquet"), "wb") as handle:
                handle.write(b"PAR1" + b"\x00" * 32)
            info = {
                "fps": 30,
                "total_episodes": 2,
                "total_frames": 5,
                "features": {},
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "splits": {"train": "0:2"},
            }
            info_path = os.path.join(root, "meta", "info.json")
            with open(info_path, "w", encoding="utf-8") as handle:
                json.dump(info, handle)

            # Invalid resume fps must raise BEFORE mutating interrupted files on disk.
            bad_backend = LeRobotDatasetBackend(
                output_dir=tmpdir, repo_id="local/ds", fps=15, resume=True, root=root
            )
            with self.assertRaises(ValueError):
                bad_backend._ensure_dataset()
            self.assertTrue(os.path.exists(os.path.join(ep_dir, "file-001.parquet")))

            drop_interrupted_dataset_files(root)
            with open(info_path, encoding="utf-8") as handle:
                cleaned = json.load(handle)
            self.assertEqual(cleaned["total_episodes"], 1)
            self.assertEqual(cleaned["total_frames"], 2)
            self.assertFalse(os.path.exists(os.path.join(ep_dir, "file-001.parquet")))
            self.assertFalse(os.path.exists(os.path.join(data_dir, "file-001.parquet")))

    def test_libero_region_check_ontop_uses_world_rot_and_aabb(self) -> None:
        class _FakeEnv:
            pass

        class _FakeRegion(LiberoRegionState):
            def __init__(self, pos, rot, size):
                super().__init__(_FakeEnv(), "target", "p", "target_region")
                self._pose = (np.array(pos, float), np.array(rot, float), np.array(size, float))

            @property
            def parent_name(self) -> str:
                return "missing_parent"

            def _region_pose_size(self):
                return self._pose

        class _FakeObj:
            def __init__(self, pos, min_z):
                self._p = np.array(pos, float)
                self._min_z = float(min_z)

            def semantic_position(self):
                return self._p

            def world_aabb(self):
                return (
                    np.array([self._p[0] - 0.02, self._p[1] - 0.02, self._min_z]),
                    np.array([self._p[0] + 0.02, self._p[1] + 0.02, self._p[2] + 0.06]),
                )

        # Rotate thin support region 45 deg around Z; rotmat.T maps world delta -> local.
        angle = np.pi / 4
        rot_z = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        reg = _FakeRegion([1.0, 0.0, 0.8], rot_z, [0.10, 0.04, 0.002])
        # Shift 6cm along rotated local +X; old rotmat @ delta would rotate the wrong way.
        local_pt = np.array([0.06, 0.0, 0.005])
        world_pt = np.array([1.0, 0.0, 0.8]) + rot_z @ local_pt
        tall_seated = _FakeObj([world_pt[0], world_pt[1], 0.90], min_z=world_pt[2])
        self.assertTrue(reg.check_ontop(tall_seated))
        dbg = reg.ontop_debug_region()
        np.testing.assert_allclose(dbg.rotmat, rot_z)

    def test_franka_retarget_enhancements_and_locked_wrist_roll(self) -> None:
        mounted = franka_teleop_calibration_for_mount([-0.66, 0.0], 0.82)
        low = np.array(mounted.workspace_low, dtype=float, copy=True)
        low[2] = -0.07
        cal = replace(mounted, reach_z_low_rel=-0.07, workspace_low=low, ease_lower_frame=True)
        target = FrankaHandTarget(np.array([0.0, 0.0, 1.2]), np.array([1.0, 0.0, 0.0, 0.0]), 0.08, -1.5)
        at_85 = apply_palm_image_height(target, 0.85, cal)
        at_bottom = apply_palm_image_height(target, 1.0, cal)
        self.assertLess(abs(at_85.position[2] - at_bottom.position[2]), 0.04)

        lat_norm = apply_palm_image_lateral(target, 0.8, cal, face_to_face=False)
        lat_flip = apply_palm_image_lateral(target, 0.8, cal, face_to_face=True)
        self.assertAlmostEqual(lat_norm.position[1], -lat_flip.position[1], places=6)

        short_cal = FrankaTeleopCalibration(
            workspace_low=np.array([0.12, -0.3, 0.0]),
            workspace_high=np.array([0.57, 0.3, 0.5]),
        )
        far_short = apply_palm_depth_forward(target, 0.70, short_cal)
        self.assertAlmostEqual(far_short.position[0], 0.12, places=6)

        tracker = LockedWristRoll(hand_gain=1.0, deadband_rad=0.0, time_constant_s=1e-4, max_rate_rad_s=100.0)
        axis = np.array([0.0, 0.0, -1.0])
        tracker.update(axis, np.array([1.0, 0.0, 0.0]), None, screen_angle_rad=0.4)
        self.assertAlmostEqual(tracker.angle_rad, 0.4, places=6)
        # Sudden jump > hand_step_max (pi flip) must be ignored cleanly.
        tracker.update(axis, np.array([-1.0, 0.0, 0.0]), 1.0 / 30.0, screen_angle_rad=0.4 + 2.5)
        self.assertAlmostEqual(tracker.angle_rad, 0.4, places=6)

        # Strict per-hand lookup ignores opposite hand entries.
        ctrl = {"finger_cardinal": {"left": "down"}, "palm_across": {"left": [1, 0, 0]}, "hand_openness": {"left": 0.9}}
        self.assertIsNone(_control_cardinal(ctrl, "right"))
        self.assertIsNone(_packet_palm_across(ctrl, "right"))
        self.assertIsNone(_packet_hand_openness(ctrl, "right"))

        # Unlocked _palm_rotation follows wrist twist without throwing.
        pts = np.zeros((21, 3), dtype=float)
        pts[9] = [0.0, 0.0, 1.0]
        pts[5] = [1.0, 0.0, 0.0]
        pts[17] = [0.0, 0.0, 0.0]
        rot_t = LockedWristRoll()
        f1 = _palm_rotation(pts, np.eye(3), "right", "down", {"orientation_locked": False}, rot_t, None)
        self.assertIsNotNone(f1)

    def test_so101_safety_and_usb_camera_and_perf_profile(self) -> None:
        follower = So101LocalFeetechDriver(
            port="/dev/null", robot_id="test_follower", closed_rad=0.0, open_rad=1.0
        )
        # Must not implicitly call enable() when disabled.
        self.assertIsNone(follower.read_present())

        written: list[dict[str, float]] = []
        bus = MagicMock()
        bus.sync_write.side_effect = lambda _reg, vals, **_kw: written.append(dict(vals))
        follower._bus = bus
        follower._enabled = True
        follower._last_wrist_deg = 0.0
        arm = np.zeros(5, dtype=float)
        arm[4] = np.deg2rad(50.0)
        ok = follower.maybe_send(arm, 0.0, now_mono=10.0, force=True)
        self.assertTrue(ok)
        self.assertAlmostEqual(written[0]["wrist_roll"], WRIST_ROLL_MAX_STEP_DEG, places=6)
        follower.stop()
        self.assertIsNone(follower._last_wrist_deg)

        class _Dev:
            def __init__(self, name: str, uid: str):
                self._n = name
                self._u = uid

            def localizedName(self) -> str:
                return self._n

            def uniqueID(self) -> str:
                return self._u

        devs = [
            _Dev("OBS Virtual Camera", "obs-1"),
            _Dev("Wrist Cam", "usb-1e450209"),
            _Dev("Scene Cam", "usb-0c456368"),
        ]
        self.assertEqual(pick_wrist_usb_camera(devs).localizedName(), "Wrist Cam")
        self.assertEqual(pick_external_usb_camera(devs).localizedName(), "Scene Cam")

        with tempfile.TemporaryDirectory() as tmpdir:
            prof = TeleopPerformanceProfile(tmpdir, duration_s=1.0, warmup_s=0.0)
            prof.command(
                {
                    "frame_ready_ns": 1_000_000,
                    "tracker_done_ns": 2_000_000,
                    "publish_ns": 3_000_000,
                    "received_ns": 4_000_000,
                    "mapping_ms": 0.5,
                },
                ik_ms=1.0,
                submitted_ns=5_000_000,
            )
            prof.close()
            summary = json.loads((Path(tmpdir) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["unique_command_frames"], 1)


if __name__ == "__main__":
    unittest.main()
