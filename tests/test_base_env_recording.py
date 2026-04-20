from __future__ import annotations

from pathlib import Path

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


class FakeUnisis:
    def __init__(self, backend: str, service, device) -> None:
        self.backend = backend
        self.service = service
        self.device = device
        self.scene = FakeScene()
        self.scene_open = False
        self.sync_started = False
        self.step_calls = 0
        self._sensor_handles = {}
        self._sensor_counter = 0

    def initialize(self) -> None:
        pass

    def start_sync(self) -> None:
        self.sync_started = True

    def stop_sync(self) -> None:
        self.sync_started = False

    def create_scene(self, **kwargs) -> None:
        self.scene_open = True

    def get_scene(self) -> FakeScene:
        return self.scene

    def add_scene_camera(self, config):
        self._sensor_counter += 1
        handle = f"scene_cam_{self._sensor_counter}"
        camera = self.scene.add_camera(**config)
        self._sensor_handles[handle] = (camera, config, "scene_camera")
        return handle

    def get_sensor_output(self, handle_id: str):
        camera, _, _ = self._sensor_handles[handle_id]
        camera.render()
        return {"rgb": None, "depth": None}

    def add_entity(self, config):
        return type("Entity", (), {"id": config.get("id"), "type": config["type"]})()

    def build_scene(self, **kwargs) -> None:
        pass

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


def test_base_env_recording_lifecycle(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig())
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
        )
    )
    env.create_scene(auto_build=False)

    [camera_kwargs] = env.sim.get_scene().add_camera_calls
    assert camera_kwargs["pos"] == (1.0, 2.0, 3.0)
    assert camera_kwargs["lookat"] == (0.1, 0.2, 0.3)
    assert camera_kwargs["fov"] == 55.0
    assert camera_kwargs["res"] == (640, 360)


def test_base_env_recording_default_fps_uses_sim_dt(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dt=0.01, recording_fps=50))
    env.create_scene(auto_build=True)

    env.start_recording()
    env.step()
    env.stop_recording(tmp_path / "videos" / "episode.mp4")

    assert env.sim.get_scene().camera.stop_calls == [
        (str(tmp_path / "videos" / "episode.mp4"), 50.0)
    ]


def test_base_env_recording_renders_at_target_fps(monkeypatch) -> None:
    monkeypatch.setattr("unisis.synthesis.utils.base_env.Unisis", FakeUnisis)

    env = DummyEnv(BaseEnvConfig(dt=0.002, recording_fps=60))
    env.create_scene(auto_build=True)

    env.start_recording()
    env.step(duration_ms=20)

    assert env.sim.get_scene().camera.render_calls == 1
