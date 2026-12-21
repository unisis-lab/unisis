"""Regression tests covering stabilization fixes across teleop, engine, sync, recording, validation, and workflows."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from unisis.cli_inspect import preflight_workflow, validate_scene_file
from unisis.engine.data.recording.backends.lerobot_dataset import (
    drop_interrupted_dataset_files,
)
from unisis.engine.data.recording.controller import RecorderController
from unisis.engine.geometry import euler_degrees_to_quat_wxyz, rpy_radians_to_quat_wxyz
from unisis.engine.sensor_runtime import (
    SensorRecord,
    add_entity_sensor_impl,
    refresh_entity_sensors_after_build,
)
from unisis.engine.sync.plugin import UnitySyncPlugin
from unisis.engine.sync.server import UnitySyncServer
from unisis.policies.json_rpc.server import (
    LeRobotAsyncInferenceServicer,
    run_async_inference_server,
)
from unisis.scene.manager.entity_manager import EntityManager
from unisis.synthesis.adapters.factory import resolve_robot_adapter_class
from unisis.teleop.camera_calibration import board_pose
from unisis.teleop.devices.so101_remote.local_feetech import (
    ARM_JOINT_MAX_STEP_DEG,
    GRIPPER_MAX_STEP_PCT,
    WRIST_ROLL_MAX_STEP_DEG,
    So101LocalFeetechDriver,
    _limits_from_calibration,
)
from unisis.teleop.devices.so101_remote.sim2real_client import (
    Sim2RealClient,
    So101Sim2RealDriver,
)
from unisis.teleop.devices.so101_remote.state_client import So101RemoteStateClient
from unisis.teleop.retarget.franka import LockedWristRoll, robot_relative_from_camera
from unisis.teleop.retarget.g1_upper_body import (
    G1PalmTarget,
    G1UpperBodyTarget,
    StableG1UpperBodyTarget,
)
from unisis.teleop.retarget.shadow import RelativeShadowPose
from unisis.utils.llm_client import parse_json_object
from unisis.validation.conditions import _cmp
from unisis.validation.evaluator import _uses_tracked_object_signal
from unisis.validation.scene import resolve_entity_surface_texture_files
from unisis.validation.spec import StageSpec, TaskSpec, TerminationSpec, load_scene_yaml
from unisis.workflows.collection.native import collect_native
from unisis.workflows.errors import WorkflowError
from unisis.workflows.policies.lerobot import LeRobotPolicy
from unisis.workflows.policies.rpc.client import RemotePolicy
from unisis.workflows.policies.rpc.server import PolicyService
from unisis.workflows.storage import write_json
from unisis.workflows.tasks.base import TaskContract


def _dummy_contract() -> TaskContract:
    return TaskContract(
        robot="mock",
        control_mode="position",
        action_names=("joint_0",),
        action_units=("rad",),
        action_low=(-1.0,),
        action_high=(1.0,),
        control_hz=20,
        state_names=("joint_0",),
        cameras={},
        language_required=False,
    )


class SO101SafetyStabilizationTests(unittest.TestCase):
    def test_limits_from_calibration_uses_calibrated_ticks_and_falls_back(self):
        narrow = _limits_from_calibration(
            {"shoulder_pan": {"range_min": 1500, "range_max": 2500}},
            closed_rad=0.0,
            open_rad=1.0,
        )
        self.assertGreater(narrow.arm_rad_lo[0], -math.pi)
        self.assertLess(narrow.arm_rad_hi[0], math.pi)
        self.assertAlmostEqual(narrow.arm_rad_lo[1], -math.pi, places=6)

        fallback = _limits_from_calibration({}, closed_rad=0.0, open_rad=1.0)
        np.testing.assert_allclose(fallback.arm_rad_lo, np.full(5, -math.pi))

    def test_local_feetech_slew_limits_disable_on_failure_and_set_torque(self):
        class _FakeBus:
            def __init__(self):
                self.is_connected = True
                self.written: list[dict[str, float]] = []
                self.disable_calls = 0
                self.fail_write = False

            def sync_write(self, _reg, goals, **_kw):
                if self.fail_write:
                    raise OSError("usb unplugged")
                self.written.append(dict(goals))

            def disable_torque(self):
                self.disable_calls += 1

            def enable_torque(self):
                pass

            def disconnect(self, disable_torque=False):
                self.is_connected = False
                if disable_torque:
                    self.disable_calls += 1

        driver = So101LocalFeetechDriver(
            port="/dev/null",
            robot_id="test_arm",
            closed_rad=0.0,
            open_rad=1.0,
            hz=30.0,
        )
        bus = _FakeBus()
        driver._bus = bus
        driver._enabled = True
        driver._last_arm_deg = {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
        }
        driver._last_wrist_deg = 0.0
        driver._last_grip_pct = 0.0

        ok = driver.maybe_send([1.0, 0.0, 0.0, 0.0, 1.0], 1.0, now_mono=1.0, force=True)
        self.assertTrue(ok)
        sent = bus.written[-1]
        self.assertAlmostEqual(sent["shoulder_pan"], ARM_JOINT_MAX_STEP_DEG, places=6)
        self.assertAlmostEqual(sent["wrist_roll"], WRIST_ROLL_MAX_STEP_DEG, places=6)
        self.assertAlmostEqual(sent["gripper"], GRIPPER_MAX_STEP_PCT, places=6)

        bus.fail_write = True
        ok_fail = driver.maybe_send([0.0] * 5, 0.0, now_mono=2.0, force=True)
        self.assertFalse(ok_fail)
        self.assertFalse(driver.enabled)
        self.assertEqual(bus.disable_calls, 1)
        # set_torque(False) must still work even after _enabled became False.
        self.assertTrue(driver.set_torque(False))
        self.assertEqual(bus.disable_calls, 2)
        self.assertFalse(driver.set_torque(True))

        driver.stop(disable=True)
        self.assertEqual(driver._last_arm_deg, {})
        self.assertIsNone(driver._last_grip_pct)
        self.assertIsNone(driver._last_wrist_deg)

    def test_sim2real_client_stop_orders_request_before_clearing_session(self):
        client = Sim2RealClient("http://127.0.0.1:9870")
        client.session = "sess-1"
        observed_sessions: list[str | None] = []

        def _fake_request(path, _payload=None):
            observed_sessions.append(client.session)
            self.assertEqual(path, "/disable")
            return {"ok": True}

        with patch.object(client, "request", side_effect=_fake_request):
            client.stop(disable=True)
        self.assertEqual(observed_sessions, ["sess-1"])
        self.assertIsNone(client.session)

    def test_sim2real_driver_tracks_remote_enabled_after_error_and_retry(self):
        client = Sim2RealClient("http://127.0.0.1:9870")
        driver = So101Sim2RealDriver(client, closed_rad=0.0, open_rad=1.0)
        client.session = "sess-2"
        driver._enabled = True

        with patch.object(client, "send", side_effect=RuntimeError("timeout")):
            self.assertFalse(driver.maybe_send([0.0] * 5, 0.0, now_mono=1.0, force=True))
        self.assertFalse(driver.enabled)
        self.assertTrue(driver._remote_possibly_enabled)

        # First stop(/disable) failure preserves flag so a retry actually fires /disable.
        with patch.object(client, "stop", side_effect=RuntimeError("transient")):
            driver.stop(disable=True)
        self.assertTrue(driver._remote_possibly_enabled)

        with patch.object(client, "stop", return_value={}) as stop_mock:
            driver.stop(disable=True)
        stop_mock.assert_called_once_with(disable=True)
        self.assertFalse(driver._remote_possibly_enabled)


class TeleopRetargetAndStateStabilizationTests(unittest.TestCase):
    def test_robot_relative_from_camera_flips_local_y_before_yaw(self):
        transform = np.array(
            [
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        point = np.array([1.0, 0.0, 0.0])  # raw transform maps this to robot Y=-1
        unrotated = robot_relative_from_camera(point, transform, base_yaw_rad=0.0)
        np.testing.assert_allclose(unrotated, [0.0, 1.0, 0.0], atol=1e-9)

        yaw = math.pi / 2.0
        c, s = math.cos(yaw), math.sin(yaw)
        rot_t = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ transform
        rotated = robot_relative_from_camera(point, rot_t, base_yaw_rad=yaw)
        expected = np.array([c * unrotated[0] - s * unrotated[1], s * unrotated[0] + c * unrotated[1], 0.0])
        np.testing.assert_allclose(rotated, expected, atol=1e-9)

    def test_locked_wrist_roll_seeds_anchor_after_initial_none_frame(self):
        tracker = LockedWristRoll()
        down = np.array([0.0, 0.0, -1.0])
        tracker.update(down, None, dt=0.02)
        self.assertIsNone(tracker._hand_anchor)
        tracker.update(down, np.array([0.0, 1.0, 0.0]), dt=0.02, screen_angle_rad=0.75)
        self.assertAlmostEqual(tracker._hand_anchor, 0.75, places=6)
        self.assertAlmostEqual(tracker.angle_rad, 0.75, places=6)

    def test_shadow_position_gain_not_shared_across_instances(self):
        p1 = RelativeShadowPose()
        p2 = RelativeShadowPose()
        p1.position_gain[0] = 99.0
        self.assertAlmostEqual(p2.position_gain[0], 3.0)

    def test_g1_upper_body_holds_hand_when_untracked(self):
        smoother = StableG1UpperBodyTarget(alpha=0.5)
        palm = G1PalmTarget(
            relative_position=np.array([0.2, 0.1, 0.0]),
            rotation_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        t1 = G1UpperBodyTarget(
            waist=np.zeros(3),
            left_palm=palm,
            right_palm=None,
            left_hand={"thumb": 0.8},
            right_hand={},
            left_hand_tracked=True,
            right_hand_tracked=False,
        )
        out1 = smoother.update(t1)
        self.assertEqual(out1.left_hand["thumb"], 0.8)

        t2 = G1UpperBodyTarget(
            waist=np.zeros(3),
            left_palm=palm,
            right_palm=None,
            left_hand={"thumb": 0.0},
            right_hand={},
            left_hand_tracked=False,
            right_hand_tracked=False,
        )
        out2 = smoother.update(t2)
        self.assertEqual(out2.left_hand["thumb"], 0.8)

    def test_state_client_expires_stale_samples(self):
        client = So101RemoteStateClient(
            base_url="http://127.0.0.1:9870",
            closed_rad=0.0,
            open_rad=1.0,
            accept_stale=False,
            stale_after_s=0.1,
        )
        client._sim_q = (np.zeros(5, dtype=float), 0.25)
        client._last_ok_mono = time.monotonic() - 1.0
        self.assertIsNone(client.latest_sim_q())

        client._last_ok_mono = time.monotonic()
        fresh = client.latest_sim_q()
        self.assertIsNotNone(fresh)

    def test_board_pose_uses_custom_pattern_dimensions(self):
        with (
            patch("cv2.solvePnP", return_value=(True, np.zeros((3, 1)), np.array([[0.0], [0.0], [1.0]]))),
            patch("cv2.projectPoints", return_value=(np.zeros((24, 1, 2)), None)),
        ):
            pose, err = board_pose(
                np.zeros((24, 1, 2), dtype=np.float32),
                np.eye(3),
                np.zeros(5),
                square_m=0.02,
                pattern=(6, 4),
            )
        self.assertEqual(pose.shape, (4, 4))
        self.assertEqual(err, 0.0)


class MuJoCoAndSyncStabilizationTests(unittest.TestCase):
    def test_unity_sync_plugin_send_command_appends_newline(self):
        transport = MagicMock()
        server = SimpleNamespace(transport=transport)
        plugin = UnitySyncPlugin.__new__(UnitySyncPlugin)
        plugin.server = server
        plugin.send_command({"type": "ping"})
        transport.send.assert_called_once_with('{"type":"ping"}\n')

    def test_unity_sync_server_ephemeral_port_and_clear_state(self):
        transport = MagicMock()
        transport.host = "127.0.0.1"
        server = UnitySyncServer(transport=transport, mesh_http_port=0)
        server.mesh_sent_map[0] = "/mesh/a.json"
        server.mesh_sending_map[0] = True
        server._camera_frames["cam_1"] = {"ok": True}
        server._pending_camera_sensors = [{"handle_id": "cam_1"}]

        server.clear_scene_state()
        self.assertEqual(server.mesh_sent_map, {})
        self.assertEqual(server.mesh_sending_map, {})
        self.assertEqual(server._camera_frames, {})
        self.assertIsNone(server._pending_camera_sensors)

        server._start_mesh_http_server()
        try:
            self.assertIsNotNone(server._mesh_http_server)
            actual_port = server._mesh_http_server.server_address[1]
            self.assertGreater(actual_port, 0)
            self.assertEqual(server.mesh_base_url, f"http://127.0.0.1:{actual_port}")
        finally:
            server.stop()

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") is not None,
        "mujoco package not installed",
    )
    def test_mujoco_entity_non_free_pose_scoped_links_and_sync_joints(self):
        import mujoco

        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        xml = """
        <mujoco>
          <worldbody>
            <body name="arm_base" pos="1 2 3">
              <joint name="j0" type="hinge" axis="0 0 1"/>
              <geom type="box" size="0.1 0.1 0.1"/>
              <body name="arm_tip" pos="0 0 0.5">
                <geom type="sphere" size="0.05"/>
              </body>
            </body>
            <body name="other_body" pos="5 5 0">
              <geom type="box" size="0.1 0.1 0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[0] = 0.42
        mujoco.mj_forward(model, data)

        arm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_base")
        ent = MuJoCoEntity(entity_id="arm", entity_type="mjcf")
        ent._bind_mujoco(model, data, body_id=arm_id, joint_ids=[0])

        ent.update_from_backend()
        np.testing.assert_allclose(ent.get_pos(), [1.0, 2.0, 3.0], atol=1e-6)
        self.assertIsNotNone(ent.get_link("arm_tip"))
        self.assertIsNone(ent.get_link("other_body"))

        ent._joints = {"j0": -0.33}
        ent._sync_joints_to_backend()
        self.assertAlmostEqual(float(data.qpos[0]), -0.33, places=6)


class RecordingAndSensorRuntimeTests(unittest.TestCase):
    def test_recorder_controller_collects_once_and_aligns_safely_on_repeat(self):
        collect_calls = 0

        class _Collector:
            def collect(self):
                nonlocal collect_calls
                collect_calls += 1
                return {"observation.state": [float(collect_calls)]}

        backend = MagicMock()
        backend.finish_episode.return_value = 4
        sim = SimpleNamespace(get_sim_dt_seconds=lambda: 0.02)
        controller = RecorderController(
            sim=sim,
            backend=backend,
            collector=_Collector(),
            record_hz=20.0,
            record_clock="wall",
            align_action_with_previous_observation=True,
        )
        controller.set_pending_action(np.array([0.5]))
        controller.start_episode(episode=0, task="pick")
        with patch.object(controller, "_frames_due", return_value=2):
            controller.on_step(sim, step_index=0)
            controller.on_step(sim, step_index=1)

        self.assertEqual(collect_calls, 2)
        self.assertEqual(backend.record_step.call_count, 2)
        recorded_obs = [call.kwargs["observation"] for call in backend.record_step.call_args_list]
        self.assertEqual(recorded_obs[0]["observation.state"], [1.0])
        self.assertEqual(recorded_obs[1]["observation.state"], [1.0])
        self.assertIsNot(recorded_obs[0], recorded_obs[1])

    def test_drop_interrupted_dataset_files_removes_orphan_videos_when_ep0_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta_dir = root / "meta"
            meta_dir.mkdir(parents=True)
            (meta_dir / "info.json").write_text(
                json.dumps(
                    {
                        "total_episodes": 0,
                        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                        "features": {"cam": {"dtype": "video"}},
                    }
                ),
                encoding="utf-8",
            )
            vid = root / "videos" / "cam" / "chunk-000" / "file-000.mp4"
            vid.parent.mkdir(parents=True)
            vid.write_bytes(b"partial-video")

            drop_interrupted_dataset_files(str(root))
            self.assertFalse(vid.exists())

    def test_refresh_entity_sensors_after_build_backfills_indices(self):
        class _FakeEntity:
            def __init__(self):
                self.idx: int | None = None

            def get_backend_index(self):
                return self.idx

            def get_link(self, _name):
                if self.idx is None:
                    return None
                return {"index_local": 7}

        robot = _FakeEntity()
        cube = _FakeEntity()
        sim = SimpleNamespace(
            _scene_manager=SimpleNamespace(
                is_open=lambda: True,
                is_built=lambda: False,
                get_scene=lambda: object(),
            ),
            _backend=SimpleNamespace(add_entity_sensor=lambda *_args, **_kw: object()),
            _sensor_counter=0,
            _sensor_handles={},
            _pending_entity_sensors={},
            get_entity=lambda eid: {"robot": robot, "cube": cube}.get(eid),
        )
        handle_id = add_entity_sensor_impl(
            sim,
            robot,
            {"type": "tactile", "link": "tip", "track_entity_id": ["cube"]},
        )
        rec: SensorRecord = sim._sensor_handles[handle_id]
        self.assertIsNone(rec.entity_idx)
        self.assertIsNone(rec.link_idx_local)
        self.assertNotIn("track_entity_idx", rec.config)

        robot.idx = 1
        cube.idx = 3
        refresh_entity_sensors_after_build(sim)
        rec = sim._sensor_handles[handle_id]
        self.assertEqual(rec.entity_idx, 1)
        self.assertEqual(rec.link_idx_local, 7)
        self.assertEqual(rec.config["track_entity_idx"], [3])


class ValidationSynthesisLLMAndEntityManagerTests(unittest.TestCase):
    def test_validation_conditions_evaluator_spec_and_scene(self):
        self.assertFalse(_cmp("ne", float("nan"), 1.0))
        self.assertFalse(_cmp("eq", float("nan"), float("nan")))

        task = TaskSpec(
            name="tilt",
            description="",
            signals={"tilt": "object.tilt_deg"},
            stages=[StageSpec(name="done", when={"all": []})],  # type: ignore[arg-type]
            success={"all": []},  # type: ignore[arg-type]
            safety_fail=[],
            safety_warn=[],
            termination=TerminationSpec(),
        )
        self.assertTrue(_uses_tracked_object_signal(task))

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text("- not-a-dict\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_scene_yaml(bad)

            cfg = {"surface_texture": "pyproject.toml"}
            bundle_dir = Path(tmp) / "sub"
            bundle_dir.mkdir()
            resolve_entity_surface_texture_files(bundle_dir, cfg)
            self.assertTrue(Path(cfg["surface_texture"]).is_file())

    def test_llm_client_parse_json_object_handles_trailing_braces(self):
        parsed = parse_json_object('Here is result: {"ok": true, "n": 2} trailing {ignore}')
        self.assertEqual(parsed, {"ok": True, "n": 2})

    def test_entity_manager_monotonic_ids_and_no_input_mutation(self):
        class _DummyEntity:
            def __init__(self, entity_id, **_kw):
                self.id = entity_id

        mgr = EntityManager(_DummyEntity)
        raw_cfg = {"type": "box"}
        e0 = mgr.add_entity(raw_cfg)
        self.assertEqual(e0.id, "entity_0")
        self.assertNotIn("id", raw_cfg)
        mgr.remove_entity("entity_0")
        e1 = mgr.add_entity({"type": "box"})
        self.assertEqual(e1.id, "entity_1")

    def test_geometry_extrinsic_xyz_rotation(self):
        q1 = rpy_radians_to_quat_wxyz((0.0, 0.0, math.pi / 2.0))
        q2 = euler_degrees_to_quat_wxyz((0.0, 0.0, 90.0))
        np.testing.assert_allclose(q1, q2, atol=1e-9)

    def test_umi_adapter_registered_in_factory(self):
        from unisis.synthesis.adapters.umi_adapter import GenesisUmiAdapter

        cls = resolve_robot_adapter_class({"robot_adapter": "umi"}, backend="genesis")
        self.assertIs(cls, GenesisUmiAdapter)


class WorkflowsCLIRPCAndJsonRpcTests(unittest.TestCase):
    def test_policy_service_allows_retry_after_load_failure(self):
        attempts = {"count": 0}

        def _factory(_spec, _contract):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("boom on first init")
            return MagicMock()

        svc = PolicyService(factory=_factory)
        contract_json = _dummy_contract().model_dump_json()
        req = svc.pb.PolicySetup(
            spec_json=json.dumps(
                {
                    "provider": "lerobot",
                    "path": "/unused",
                    "contract": json.loads(contract_json),
                }
            ),
            task_contract_json=contract_json,
        )
        ctx1 = MagicMock()
        ctx1.abort.side_effect = RuntimeError("aborted")
        with self.assertRaises(RuntimeError):
            svc.SendPolicyInstructions(req, ctx1)
        ctx1.abort.assert_called()
        self.assertIsNone(svc.session_id)

        ctx2 = MagicMock()
        meta = svc.SendPolicyInstructions(req, ctx2)
        self.assertTrue(svc.session_id)
        self.assertEqual(meta.session_id, svc.session_id)

    def test_remote_policy_close_ignores_workflow_error(self):
        policy = RemotePolicy.__new__(RemotePolicy)
        policy.channel = object()
        policy.session_id = "sess-1"
        policy._stopping = None
        policy.pb = SimpleNamespace(Session=lambda session_id: session_id)
        disconnected = {"called": False}
        policy._disconnect = lambda: disconnected.__setitem__("called", True)

        with patch.object(policy, "_call", side_effect=WorkflowError("rpc_failed", "down")):
            policy.close()
        self.assertTrue(disconnected["called"])

    def test_collect_native_skips_manifest_when_zero_frames_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_path = Path(tmp) / "run"
            run_path.mkdir()
            fake_run = SimpleNamespace(
                path=run_path,
                stopping=False,
                manifest={"run_id": "r1", "artifacts": {}},
                update=MagicMock(),
            )
            fake_sink = SimpleNamespace(
                frames=0,
                episodes=[],
                finalize=MagicMock(),
            )
            cfg = SimpleNamespace(
                dataset=SimpleNamespace(repo_id="repo/id", success_only=True),
                task=SimpleNamespace(provider="mock", options={}),
                policy=SimpleNamespace(contract=_dummy_contract()),
            )
            def _failing_rollout(_cfg, _run, recorder_factory):
                recorder_factory(_dummy_contract())
                raise RuntimeError("rollout boom")

            with (
                patch("unisis.workflows.collection.native.NativeLeRobotSink", return_value=fake_sink),
                patch("unisis.workflows.collection.native.run_trials", side_effect=_failing_rollout),
            ):
                with self.assertRaisesRegex(RuntimeError, "rollout boom"):
                    collect_native(cfg, fake_run)
            self.assertFalse((run_path / "dataset/meta/workflows.json").exists())
            fake_run.update.assert_not_called()

    def test_cli_inspect_missing_assets_and_empty_train_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_yaml = root / "scene.yaml"
            scene_yaml.write_text(
                "\n".join(
                    [
                        "schema: unisis.validation/v1",
                        "scene:",
                        "  entities:",
                        "    - id: missing_mesh",
                        "      type: mesh",
                        "      file: does_not_exist_12345.glb",
                        "task:",
                        "  name: noop",
                        "  signals: {}",
                        "  stages: []",
                        "  success: {all: []}",
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(WorkflowError) as ctx:
                validate_scene_file(scene_yaml)
            self.assertEqual(ctx.exception.code, "invalid_scene")
            self.assertEqual(ctx.exception.stage, "scene.assets")

            ds = root / "empty_ds"
            (ds / "meta").mkdir(parents=True)
            write_json(
                ds / "meta/workflows.json",
                {"contract": _dummy_contract().model_dump(mode="json"), "dataset": {"repo_id": "r/ds"}},
            )
            write_json(ds / "meta/info.json", {"total_frames": 0, "fps": 20})
            train_cfg = SimpleNamespace(
                dataset=str(ds),
                checkpoint=SimpleNamespace(contract=_dummy_contract(), runtime=None, provider="lerobot"),
                runtime=None,
            )
            with self.assertRaises(WorkflowError) as ctx_ds:
                preflight_workflow("train", train_cfg)
            self.assertEqual(ctx_ds.exception.code, "invalid_dataset")

    def test_json_rpc_lock_and_localhost_default(self):
        servicer = LeRobotAsyncInferenceServicer(policy=object(), obs_to_batch=lambda o: o)
        self.assertIsInstance(servicer._inference_lock, type(threading.Lock()))
        sig = inspect.signature(run_async_inference_server)
        self.assertEqual(sig.parameters["host"].default, "127.0.0.1")

    def test_xvla_enforces_pinned_tokenizer_when_preprocessor_uses_remote_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "xvla_ckpt"
            ckpt.mkdir()
            write_json(ckpt / "config.json", {"type": "xvla"})
            write_json(
                ckpt / "policy_preprocessor.json",
                {
                    "steps": [
                        {
                            "registry_name": "tokenizer_processor",
                            "config": {"tokenizer_name": "facebook/bart-large"},
                        }
                    ]
                },
            )
            lang_contract = TaskContract(
                robot="mock",
                control_mode="position",
                action_names=("joint_0",),
                action_units=("rad",),
                action_low=(-1.0,),
                action_high=(1.0,),
                control_hz=20,
                state_names=("joint_0",),
                cameras={},
                language_required=True,
            )
            fake_torch = SimpleNamespace()
            fake_factory = SimpleNamespace()
            fake_cfg = SimpleNamespace(
                chunk_size=4,
                n_action_steps=2,
                max_action_dim=7,
                input_features={},
                output_features={},
            )

            def _fake_require(mod, _extra):
                mapping = {
                    "torch": fake_torch,
                    "lerobot.policies.xvla.configuration_xvla": SimpleNamespace(
                        XVLAConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_cfg)
                    ),
                    "lerobot.policies.factory": fake_factory,
                    "lerobot.policies.xvla.modeling_xvla": SimpleNamespace(),
                    "lerobot.policies.xvla.processor_xvla": SimpleNamespace(),
                }
                return mapping[mod]

            with (
                patch("unisis.workflows.policies.lerobot.require", side_effect=_fake_require),
                patch("unisis.workflows.policies.lerobot._validate_processors"),
                patch("unisis.workflows.policies.lerobot.validate_contract"),
                patch("unisis.workflows.policies.lerobot.validate_features"),
            ):
                with self.assertRaises(WorkflowError) as ctx:
                    LeRobotPolicy(
                        path=str(ckpt),
                        revision=None,
                        device="cpu",
                        execution_horizon=None,
                        contract=lang_contract,
                        task_contract=lang_contract,
                        local_files_only=True,
                        options={},
                    )
            self.assertEqual(ctx.exception.code, "unpinned_tokenizer")

    def test_lerobot_async_refuses_non_loopback_pickle_by_default(self):
        from unisis.policies.lerobot_async.client import (
            AsyncPolicyClient,
            AsyncPolicyClientConfig,
        )
        from unisis.policies.lerobot_async.runtime import (
            is_loopback_address,
            require_safe_pickle_endpoint,
        )

        for addr in ("localhost:5000", "127.0.0.1:5000", "[::1]:5000", "::1", "unix:/tmp/p.sock"):
            self.assertTrue(is_loopback_address(addr), addr)
            require_safe_pickle_endpoint(addr)

        for addr in ("10.0.0.5:5000", "0.0.0.0", "example.com:5000"):
            self.assertFalse(is_loopback_address(addr), addr)
            with self.assertRaises(ValueError):
                require_safe_pickle_endpoint(addr)
            require_safe_pickle_endpoint(addr, allow_remote_pickle=True)

        with self.assertRaises(ValueError):
            AsyncPolicyClient(
                AsyncPolicyClientConfig(
                    server_address="10.0.0.5:5000",
                    pretrained_name_or_path="unused",
                )
            )

    def test_pyproject_packaging_and_loopback_defaults(self):
        pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
        deps = pyproject["project"]["dependencies"]
        self.assertTrue(any(d.startswith("pyyaml") for d in deps))
        self.assertNotIn("index", pyproject.get("tool", {}).get("uv", {}))
        lint_select = set(pyproject["tool"]["ruff"]["lint"]["select"])
        self.assertTrue({"B023", "B904", "PLW1510"}.issubset(lint_select))

        mock_src = Path("unisis/teleop/devices/so101_remote/mock_server.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('parser.add_argument("--udp-host", default="127.0.0.1")', mock_src)


if __name__ == "__main__":
    unittest.main()
