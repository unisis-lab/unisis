from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Add project root directory to path for direct test invocation.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from examples.synthesis.libero.record_libero_dataset import (
    dataset_camera_configs,
    libero_agentview_camera_for_fixtures,
)
from unisis.engine.genesis_engine import GenesisEngine
from unisis.synthesis.utils.adapter import (
    GenesisFrankaAdapter,
    GenesisR5aAdapter,
    GenesisRizon4Adapter,
)
from unisis.synthesis.utils.base_env import BaseEnvConfig, UnisisBaseEnv


class FakeCamera:
    def __init__(self) -> None:
        self.started = False
        self.render_calls = 0
        self.stop_calls: list[tuple[str, float]] = []

    def start_recording(self) -> None:
        self.started = True

    def render(self) -> None:
        self.render_calls += 1

    def stop_recording(self, *, save_to_filename: str, fps: float) -> None:
        self.stop_calls.append((save_to_filename, fps))
        self.started = False


class FakeScene:
    def __init__(self) -> None:
        self.camera = FakeCamera()
        self.add_camera_calls: list[dict] = []

    def add_camera(self, **kwargs):
        self.add_camera_calls.append(kwargs)
        return self.camera


class FakeEntityManager:
    def get_all_entities(self):
        return []


class FakeUnisis:
    def __init__(self, backend: str, service, device) -> None:
        self.backend = backend
        self.service = service
        self.device = device
        self.scene = FakeScene()
        self.scene_open = False
        self.sync_started = False
        self.step_calls = 0
        self.build_scene_calls = 0
        self._sensor_handles = {}
        self._sensor_counter = 0
        self.add_entity_sensor_calls: list[tuple[object, dict]] = []
        self.create_scene_calls: list[dict] = []
        self.register_recorder_calls: list[dict] = []
        self.start_recording_episode_calls: list[dict] = []
        self.stop_recording_episode_calls = 0
        self.finalize_recorder_calls = 0
        self.entity_manager = FakeEntityManager()

    def initialize(self, **kwargs) -> None:
        self.initialize_kwargs = kwargs

    def start_sync(self) -> None:
        self.sync_started = True

    def stop_sync(self) -> None:
        self.sync_started = False

    def create_scene(self, **kwargs) -> None:
        self.create_scene_calls.append(kwargs)
        self.scene_open = True

    def get_scene(self) -> FakeScene:
        return self.scene

    def get_entity_manager(self):
        return self.entity_manager

    def add_scene_camera(self, config):
        self._sensor_counter += 1
        handle = f"scene_cam_{self._sensor_counter}"
        camera = self.scene.add_camera(**config)
        self._sensor_handles[handle] = (camera, config, "scene_camera")
        return handle

    def add_entity_sensor(self, entity, config):
        self._sensor_counter += 1
        handle = f"sensor_{self._sensor_counter}"
        self.add_entity_sensor_calls.append((entity, config))
        self._sensor_handles[handle] = (object(), config, "entity_sensor")
        return handle

    def get_sensor_output(self, handle_id: str):
        camera, _, _ = self._sensor_handles[handle_id]
        camera.render()
        return {"rgb": None, "depth": None}

    def add_entity(self, config):
        return type("Entity", (), {"id": config.get("id"), "type": config["type"]})()

    def build_scene(self, **kwargs) -> None:
        self.build_scene_calls += 1

    def register_recorder(self, **kwargs):
        self.register_recorder_calls.append(
            {
                **kwargs,
                "scene_was_built": self.build_scene_calls > 0,
            }
        )
        return object()

    def start_recording_episode(self, **kwargs) -> None:
        self.start_recording_episode_calls.append(kwargs)

    def stop_recording_episode(self) -> int:
        self.stop_recording_episode_calls += 1
        return 42

    def finalize_recorder(self) -> str:
        self.finalize_recorder_calls += 1
        return "output/unisis/cube_demo"

    def step(self) -> None:
        self.step_calls += 1

    def is_scene_open(self) -> bool:
        return self.scene_open

    def close_scene(self) -> None:
        self.scene_open = False


class DummyEnv(UnisisBaseEnv):
    def setup_robots(self) -> None:
        pass

    def setup_entities(self) -> None:
        pass


class FakeRobotAdapter:
    def __init__(self) -> None:
        self._index = 0
        self._last_index = 0
        self.fingers_dof = [1, 2]
        self._poses = [
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
            ((0.1, 0.2, 0.3), (1.0, 0.0, 0.0, 0.0)),
        ]
        self._qpos = [
            (0.0, 0.0, 0.1),
            (0.0, 0.0, 0.3),
        ]
        self._control_forces = [
            (-2.0, -2.0),
            (3.0, 3.0),
        ]

    def get_ee_pose(self):
        pose = self._poses[self._index]
        self._last_index = self._index
        self._index = min(self._index + 1, len(self._poses) - 1)
        return pose

    def get_current_qpos(self):
        return self._qpos[self._last_index]

    def get_backend_robot(self):
        return self

    def get_ee_link_name(self):
        return "hand"

    def get_dofs_control_force(self, dofs_idx_local):
        return self._control_forces[self._last_index]


class FakeOpenStateRobotAdapter(FakeRobotAdapter):
    def __init__(self) -> None:
        super().__init__()
        self._control_forces = [
            (3.0, 3.0),
            (0.0, 0.0),
        ]


def _resolver_env(backend: str = "genesis") -> UnisisBaseEnv:
    env = object.__new__(UnisisBaseEnv)
    env.config = BaseEnvConfig(backend=backend)
    return env


def test_base_env_resolves_yaml_adapter_explicit_names() -> None:
    env = _resolver_env()

    assert (
        env._resolve_robot_adapter_cls({"robot_adapter": "franka"})
        is GenesisFrankaAdapter
    )
    assert env._resolve_robot_adapter_cls({"robot_adapter": "r5a"}) is GenesisR5aAdapter
    assert (
        env._resolve_robot_adapter_cls({"robot_adapter": "genesis_rizon4"})
        is GenesisRizon4Adapter
    )


def test_base_env_resolves_yaml_adapter_from_robot_markers() -> None:
    env = _resolver_env()

    assert env._resolve_robot_adapter_cls({"id": "r5a_0"}) is GenesisR5aAdapter
    assert (
        env._resolve_robot_adapter_cls({"file": "robot/R5a/urdf/R5a.urdf"})
        is GenesisR5aAdapter
    )
    assert (
        env._resolve_robot_adapter_cls({"file": "robot/rizon4/Rizon4.urdf"})
        is GenesisRizon4Adapter
    )


def test_base_env_resolves_franka_markers_to_genesis_adapter() -> None:
    env = _resolver_env()

    assert (
        env._resolve_robot_adapter_cls({"robot_adapter": "franka"})
        is GenesisFrankaAdapter
    )
    assert (
        env._resolve_robot_adapter_cls({"file": "robot/franka_emika_panda/panda.xml"})
        is GenesisFrankaAdapter
    )


def test_base_env_rejects_genesis_only_adapter_on_other_backends() -> None:
    env = _resolver_env(backend="newton")

    with pytest.raises(ValueError, match="Franka"):
        env._resolve_robot_adapter_cls({"robot_adapter": "franka"})
    with pytest.raises(ValueError, match="R5a"):
        env._resolve_robot_adapter_cls({"robot_adapter": "r5a"})
    with pytest.raises(ValueError, match="Rizon4"):
        env._resolve_robot_adapter_cls({"file": "robot/rizon4/Rizon4.urdf"})


def test_base_env_recording_lifecycle(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(add_recording_camera=True))
    env.create_scene(auto_build=True)

    fake_scene = env.sim.get_scene()
    assert fake_scene.add_camera_calls
    assert env._recording_camera_handle is not None

    env.start_recording()
    env.step()
    env.step(duration_ms=20)
    env.stop_recording(tmp_path / "videos" / "episode.mp4", fps=24)

    assert fake_scene.camera.render_calls == 1
    assert fake_scene.camera.stop_calls == [
        (str(tmp_path / "videos" / "episode.mp4"), 24.0)
    ]


def test_base_env_recording_uses_default_camera_config(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(
        BaseEnvConfig(
            camera_pos=(1.0, 2.0, 3.0),
            camera_lookat=(0.1, 0.2, 0.3),
            camera_fov=55.0,
            recording_camera_res=(640, 360),
            add_recording_camera=True,
        )
    )
    env.create_scene(auto_build=False)

    [camera_kwargs] = env.sim.get_scene().add_camera_calls
    assert camera_kwargs["pos"] == (1.0, 2.0, 3.0)
    assert camera_kwargs["lookat"] == (0.1, 0.2, 0.3)
    assert camera_kwargs["fov"] == 55.0
    assert camera_kwargs["res"] == (640, 360)


def test_base_env_passes_genesis_vis_options(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(
        BaseEnvConfig(
            genesis_vis_options_kwargs={"shadow": False},
        )
    )
    env.create_scene(auto_build=False)

    [create_scene_call] = env.sim.create_scene_calls
    assert create_scene_call["vis_options"] == {"shadow": False}


def test_genesis_engine_applies_camera_shadow_config() -> None:
    sensor_context = SimpleNamespace(shadow=True)
    backend_sensor = SimpleNamespace(
        _shared_metadata=SimpleNamespace(context=sensor_context)
    )
    GenesisEngine._apply_rasterizer_shadow_config(
        backend_sensor,
        {"shadow": False},
    )
    assert sensor_context.shadow is False

    scene_context = SimpleNamespace(shadow=True)
    backend_camera = SimpleNamespace(_visualizer=SimpleNamespace(context=scene_context))
    GenesisEngine._apply_rasterizer_shadow_config(
        backend_camera,
        {"shadow": False},
    )
    assert scene_context.shadow is False


def test_base_env_recording_default_fps_uses_sim_dt(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dt=0.01, recording_fps=50, add_recording_camera=True))
    env.create_scene(auto_build=True)

    env.start_recording()
    env.step()
    env.stop_recording(tmp_path / "videos" / "episode.mp4")

    assert env.sim.get_scene().camera.stop_calls == [
        (str(tmp_path / "videos" / "episode.mp4"), 50.0)
    ]


def test_base_env_recording_renders_at_target_fps(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dt=0.002, recording_fps=60, add_recording_camera=True))
    env.create_scene(auto_build=True)

    env.start_recording()
    env.step(duration_ms=20)

    assert env.sim.get_scene().camera.render_calls == 1


def test_base_env_dataset_recording_lifecycle(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(
        BaseEnvConfig(
            dataset_output_dir="output",
            dataset_repo_id="unisis/cube_demo",
            dataset_task="Observe the cube",
            dataset_fps=30,
            target_update_hz=50,
            recording_camera_res=(320, 240),
        )
    )
    env.create_scene(auto_build=False)

    env.start_dataset_recording(episode=3)
    num_frames, dataset_path = env.stop_dataset_recording()

    [register_call] = env.sim.register_recorder_calls
    assert register_call["scene_was_built"] is False
    assert register_call["backend"] == "lerobot"
    assert register_call["output_dir"] == "output"
    assert register_call["repo_id"] == "unisis/cube_demo"
    assert register_call["task"] == "Observe the cube"
    assert register_call["fps"] == 30
    assert register_call["record_hz"] == 50.0
    assert register_call["record_timing"] == "after"
    assert callable(register_call["action_provider"])
    assert register_call["camera_configs"][0]["key"] == "front"
    assert register_call["camera_configs"][0]["res"] == (320, 240)
    assert register_call["camera_metadata"] == {
        "front": {"width": 320, "height": 240, "channels": 3}
    }
    assert env.sim.build_scene_calls == 1
    assert env.sim.start_recording_episode_calls == [
        {"episode": 3, "task": "Observe the cube"}
    ]
    assert env.sim.stop_recording_episode_calls == 1
    assert env.sim.finalize_recorder_calls == 1
    assert num_frames == 42
    assert dataset_path == "output/unisis/cube_demo"


def test_base_env_dataset_recording_accepts_multiview_cameras(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(
        BaseEnvConfig(
            recording_camera_res=(320, 240),
            dataset_camera_configs=[
                {"key": "front", "kind": "scene"},
                {
                    "key": "wrist",
                    "kind": "entity",
                    "link": "auto",
                    "up": (1.0, 0.0, 0.0),
                },
                {"key": "top", "kind": "scene", "up": (1.0, 0.0, 0.0)},
            ],
        )
    )
    env.create_scene(auto_build=False)
    env.robot = object()
    env.robot_adapter = FakeRobotAdapter()

    env.start_dataset_recording(action_mode="manual")

    [register_call] = env.sim.register_recorder_calls
    assert [config["key"] for config in register_call["camera_configs"]] == [
        "front",
        "top",
    ]
    assert register_call["camera_configs"][1]["pos"] == (0.0, 0.0, 2.0)
    assert register_call["camera_configs"][1]["lookat"] == (0.0, 0.0, 0.3)
    assert register_call["camera_configs"][1]["up"] == (1.0, 0.0, 0.0)
    assert register_call["camera_configs"][1]["fov"] == 45
    assert register_call["camera_handles"] == {"wrist": "sensor_1"}
    assert register_call["camera_metadata"] == {
        "front": {"width": 320, "height": 240, "channels": 3},
        "wrist": {"width": 320, "height": 240, "channels": 3},
        "top": {"width": 320, "height": 240, "channels": 3},
    }

    [(entity, sensor_config)] = env.sim.add_entity_sensor_calls
    assert entity is env.robot
    assert sensor_config["type"] == "camera"
    assert sensor_config["link"] == "hand"
    assert sensor_config["pos"] == (0.0, 0.0, 0.05)
    assert sensor_config["lookat"] == (0.0, 0.0, 0.2)
    assert sensor_config["up"] == (1.0, 0.0, 0.0)
    assert sensor_config["fov"] == 75
    assert sensor_config["near"] == 0.01


def test_libero_dataset_cameras_disable_genesis_shadows() -> None:
    configs = dataset_camera_configs(
        scene_camera={},
        fixture_ids=("floor",),
        camera_keys="front,wrist,top",
        camera_res=(320, 240),
    )

    assert [config["key"] for config in configs] == ["front", "wrist", "top"]
    assert all(config["shadow"] is False for config in configs)


def test_libero_front_dataset_camera_uses_fixture_agentview_pose() -> None:
    [front_config] = dataset_camera_configs(
        scene_camera={
            "camera_pos": (2.0, 0.0, 2.5),
            "camera_lookat": (0.0, 0.0, 0.8),
            "camera_fov": 40,
        },
        fixture_ids=("floor",),
        camera_keys="front",
        camera_res=(320, 240),
    )
    camera = libero_agentview_camera_for_fixtures(("floor",))

    assert front_config["pos"] == camera["pos"]
    assert front_config["lookat"] == camera["lookat"]
    assert front_config["up"] == camera["up"]
    assert front_config["fov"] == camera["fov"]


def test_libero_agentview_camera_varies_by_workspace_fixture() -> None:
    floor_camera = libero_agentview_camera_for_fixtures(("floor",))
    living_room_camera = libero_agentview_camera_for_fixtures(("living_room_table",))
    table_camera = libero_agentview_camera_for_fixtures(("main_table",))
    study_camera = libero_agentview_camera_for_fixtures(("study_table",))

    assert floor_camera["pos"] == (0.8965773716836134, 5.216182733499864e-07, 0.65)
    assert living_room_camera["pos"] == (0.6065773716836134, 0.0, 0.96)
    assert table_camera["pos"] == (0.6586131746834771, 0.0, 1.6103500240372423)
    assert study_camera["pos"] == (0.4586131746834771, 0.0, 1.6103500240372423)


def test_base_env_dataset_recording_manual_action_mode(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dataset_fps=30))
    env.create_scene(auto_build=False)

    env.start_dataset_recording(action_mode="manual", record_hz=10)

    [register_call] = env.sim.register_recorder_calls
    assert register_call["record_hz"] == 10.0
    assert register_call["action_provider"] is None


def test_base_env_dataset_recording_libero_eef_delta_action(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dataset_action_mode="libero_eef_delta"))
    env.robot_adapter = FakeRobotAdapter()
    env.create_scene(auto_build=False)
    env.start_dataset_recording()

    [register_call] = env.sim.register_recorder_calls
    action_provider = register_call["action_provider"]
    assert action_provider(env.sim, 1) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert action_provider(env.sim, 2) == pytest.approx(
        [
            0.1,
            0.2,
            0.3,
            0.0,
            0.0,
            0.0,
            -1.0,
        ]
    )


def test_base_env_dataset_recording_gripper_action_uses_control_force(
    monkeypatch,
) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dataset_action_mode="libero_eef_delta"))
    env.robot_adapter = FakeOpenStateRobotAdapter()
    env.create_scene(auto_build=False)
    env.start_dataset_recording()

    [register_call] = env.sim.register_recorder_calls
    action_provider = register_call["action_provider"]
    assert action_provider(env.sim, 1)[-1] == -1.0
    assert action_provider(env.sim, 2)[-1] == -1.0


def test_base_env_dataset_recording_multiple_episodes(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dataset_task="Observe the cube"))
    env.create_scene(auto_build=False)

    env.start_dataset_recording(episode=0)
    first_frames = env.stop_dataset_recording_episode()
    env.start_dataset_recording_episode(episode=1, task="Second cube episode")
    second_frames = env.stop_dataset_recording_episode()
    dataset_path = env.finalize_dataset_recording()

    assert len(env.sim.register_recorder_calls) == 1
    assert env.sim.start_recording_episode_calls == [
        {"episode": 0, "task": "Observe the cube"},
        {"episode": 1, "task": "Second cube episode"},
    ]
    assert env.sim.stop_recording_episode_calls == 2
    assert env.sim.finalize_recorder_calls == 1
    assert first_frames == 42
    assert second_frames == 42
    assert dataset_path == "output/unisis/cube_demo"


def test_base_env_dataset_recording_rejects_duplicate_start(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig())
    env.create_scene(auto_build=False)
    env.start_dataset_recording()

    with pytest.raises(RuntimeError, match="already been started"):
        env.start_dataset_recording()


def test_base_env_dataset_recording_rejects_second_registration(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig())
    env.create_scene(auto_build=False)
    env.start_dataset_recording()
    env.stop_dataset_recording_episode()

    with pytest.raises(RuntimeError, match="already been registered"):
        env.start_dataset_recording()


def test_base_env_dataset_recording_episode_requires_registered_recorder(
    monkeypatch,
) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig())
    env.create_scene(auto_build=True)

    with pytest.raises(RuntimeError, match="has not been registered"):
        env.start_dataset_recording_episode(episode=1)


def test_base_env_dataset_recording_requires_start_before_stop(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig())
    env.create_scene(auto_build=False)

    with pytest.raises(RuntimeError, match="has not been started"):
        env.stop_dataset_recording()


def test_base_env_dataset_recording_requires_unbuilt_scene(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig())
    env.create_scene(auto_build=True)

    with pytest.raises(RuntimeError, match="before the scene is built"):
        env.start_dataset_recording()
