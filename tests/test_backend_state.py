"""Tests for Unisis backend snapshots (physics + Genesis control-force overlay)."""

from __future__ import annotations

import os
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from unisis.engine.backend_state import (
    CONTROL_KEY,
    PHYSICS_KEY,
    STEP_INDEX_KEY,
    is_unisis_backend_snapshot,
    pack_backend_snapshot,
    unpack_backend_snapshot,
)
from unisis.engine.base_engine import BaseEngine
from unisis.engine.genesis_engine import GenesisEngine

os.environ.setdefault("UNISIS_DISABLE_UNITY", "1")

FORCE_TOL = 1e-4


class _StubEngine(BaseEngine):
    @property
    def name(self) -> str:
        return "stub"

    def initialize(self, **kwargs) -> None:
        del kwargs

    def is_available(self) -> bool:
        return True

    def create_scene(self, **kwargs):
        del kwargs
        return object()

    def create_entity(self, scene, entity_config):
        del scene, entity_config
        return object()


class _RecordingBackendRobot:
    def __init__(self, forces: list[float]) -> None:
        self._forces = np.asarray(forces, dtype=np.float32)
        self.applied_forces: np.ndarray | None = None

    def get_dofs_control_force(self):
        return self._forces

    def control_dofs_force(self, forces) -> None:
        self.applied_forces = np.asarray(forces, dtype=np.float32)


class _FakeEntity:
    def __init__(self, entity_id: str, *, robot: bool, forces: list[float]) -> None:
        self.id = entity_id
        self.config = {"robot": robot}
        self.backend_entity = _RecordingBackendRobot(forces)


class _FakeEntityManager:
    def __init__(self, entities: list[_FakeEntity]) -> None:
        self._entities = {entity.id: entity for entity in entities}

    def get_all_entities(self):
        return list(self._entities.values())

    def get_entity(self, entity_id: str):
        return self._entities.get(entity_id)


def test_pack_unpack_round_trip() -> None:
    physics = {"qpos": [0.1, 0.2]}
    control = {"franka": [1.0, -2.0, 3.5]}
    packed = pack_backend_snapshot(physics, control=control, step_index=42)

    assert is_unisis_backend_snapshot(packed)
    assert packed[PHYSICS_KEY] is physics
    assert packed[CONTROL_KEY] == control
    assert packed[STEP_INDEX_KEY] == 42

    out_physics, out_control, out_step = unpack_backend_snapshot(packed)
    assert out_physics is physics
    assert out_control == control
    assert out_step == 42


def test_unpack_legacy_simstate_with_step_attr() -> None:
    legacy = SimpleNamespace(qpos=[0.0], _unisis_captured_step_index=17)
    physics, control, step_index = unpack_backend_snapshot(legacy)

    assert physics is legacy
    assert control is None
    assert step_index == 17


def test_genesis_engine_capture_skips_non_robot_entities() -> None:
    engine = GenesisEngine()
    manager = _FakeEntityManager(
        [
            _FakeEntity("box", robot=False, forces=[9.0]),
            _FakeEntity("franka", robot=True, forces=[1.5, -2.5]),
        ]
    )

    snapshot = engine.capture_control_snapshot(object(), manager)

    assert snapshot == {"franka": [1.5, -2.5]}


def test_genesis_engine_restore_control_forces() -> None:
    engine = GenesisEngine()
    robot = _FakeEntity("franka", robot=True, forces=[0.0, 0.0])
    manager = _FakeEntityManager([robot])

    engine.restore_control_snapshot(
        object(),
        manager,
        {"franka": [4.0, -6.0]},
    )

    assert robot.backend_entity.applied_forces is not None
    np.testing.assert_allclose(
        robot.backend_entity.applied_forces,
        [4.0, -6.0],
        atol=FORCE_TOL,
    )


def test_base_engine_control_snapshot_emits_warning() -> None:
    engine = _StubEngine()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert engine.capture_control_snapshot(object(), object()) is None
        engine.restore_control_snapshot(object(), object(), {"franka": [1.0]})

    messages = [str(item.message) for item in caught]
    assert any("control snapshot is not implemented" in msg for msg in messages)
    assert any("control snapshot restore is not implemented" in msg for msg in messages)


def _control_forces(backend_robot) -> np.ndarray:
    forces = backend_robot.get_dofs_control_force()
    if hasattr(forces, "cpu"):
        forces = forces.cpu()
    if hasattr(forces, "numpy"):
        forces = forces.numpy()
    return np.asarray(forces, dtype=np.float64).reshape(-1)


def _build_franka_scene():
    pytest.importorskip("genesis")

    from unisis import Unisis
    from unisis.engine.config import Device, SimOptionsConfig

    sim = Unisis(backend="genesis", device=Device.CPU, service=None)
    sim.initialize(precision="32")
    sim.add_entity({"id": "ground", "type": "plane", "position": [0.0, 0.0, 0.0]})
    robot = sim.add_entity(
        {
            "id": "franka",
            "robot": True,
            "type": "mjcf",
            "file": "xml/franka_emika_panda/panda.xml",
            "position": [0.0, 0.0, 0.0],
        }
    )
    sim.create_scene(
        auto_build=False,
        sim_options=SimOptionsConfig(dt=0.002, gravity=(0.0, 0.0, -9.81)),
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
    )
    sim.build_scene(sync_entity_pose=True)
    return sim, robot


def test_genesis_backend_state_restores_control_forces() -> None:
    sim, robot = _build_franka_scene()
    fingers_dof = [7, 8]
    target_forces = np.array([-5.0, -5.0], dtype=np.float32)
    try:
        backend_robot = robot.backend_entity
        backend_robot.control_dofs_force(target_forces, fingers_dof)
        for _ in range(3):
            sim.step()

        snapshot = sim.get_backend_state()
        assert is_unisis_backend_snapshot(snapshot)
        assert "franka" in snapshot[CONTROL_KEY]
        captured = np.asarray(snapshot[CONTROL_KEY]["franka"], dtype=np.float64)

        backend_robot.control_dofs_force(
            np.zeros(len(fingers_dof), dtype=np.float32),
            fingers_dof,
        )
        for _ in range(2):
            sim.step()
        cleared = _control_forces(backend_robot)[fingers_dof]
        assert np.max(np.abs(cleared)) < 1e-3

        sim.reset_backend_state(snapshot)
        restored = _control_forces(backend_robot)
        np.testing.assert_allclose(
            restored[fingers_dof],
            captured[fingers_dof],
            atol=FORCE_TOL,
        )
        np.testing.assert_allclose(
            restored[fingers_dof],
            target_forces,
            atol=FORCE_TOL,
        )
    finally:
        sim.close_scene()


@pytest.mark.parametrize("restore_kind", ["snapshot", "checkpoint"])
def test_genesis_backend_state_restores_physics_and_step_count(
    tmp_path, restore_kind
) -> None:
    pytest.importorskip("genesis")

    from unisis import Unisis
    from unisis.engine.config import Device, SimOptionsConfig

    sim = Unisis(backend="genesis", device=Device.CPU, service=None)
    sim.initialize(precision="32")
    sim.add_entity({"id": "ground", "type": "plane", "position": [0.0, 0.0, 0.0]})
    box = sim.add_entity(
        {
            "id": "falling_box",
            "type": "box",
            "size": [0.08, 0.08, 0.08],
            "position": [0.0, 0.0, 0.9],
            "density": 400.0,
        }
    )
    sim.create_scene(
        auto_build=False,
        sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, -9.81)),
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
    )
    sim.build_scene(sync_entity_pose=True)
    try:
        original_scene = sim.get_scene()
        original_backend_box = box.backend_entity
        initial_pos = np.asarray(box.get_pos(), dtype=np.float64).copy()
        for _ in range(3):
            sim.step()
        sim.reset_backend_state()
        assert sim.get_step_count() == 0
        np.testing.assert_allclose(box.get_pos(), initial_pos, atol=1e-4)
        for _ in range(15):
            sim.step()

        snapshot = sim.get_backend_state()
        checkpoint = tmp_path / "state.gstraj"
        if restore_kind == "checkpoint":
            sim.save_checkpoint(checkpoint)
        step_at_capture = sim.get_step_count()
        box.update_from_backend()
        pos_at_capture = np.asarray(box.get_pos(), dtype=np.float64).reshape(-1)[:3]

        sim.step()
        box.update_from_backend()
        expected_next_pos = np.asarray(box.get_pos(), dtype=np.float64).copy()
        for _ in range(24):
            sim.step()

        if restore_kind == "checkpoint":
            sim.load_checkpoint(checkpoint)
        else:
            sim.reset_backend_state(snapshot)
        assert sim.get_scene() is original_scene
        assert box.backend_entity is original_backend_box
        box.update_from_backend()
        pos_after_reset = np.asarray(box.get_pos(), dtype=np.float64).reshape(-1)[:3]

        assert sim.get_step_count() == step_at_capture
        np.testing.assert_allclose(
            pos_after_reset,
            pos_at_capture,
            atol=1e-3,
            rtol=0.0,
        )
        sim.step()
        box.update_from_backend()
        assert sim.get_step_count() == step_at_capture + 1
        np.testing.assert_allclose(box.get_pos(), expected_next_pos, atol=1e-4)
        assert sim.get_backend_state()[STEP_INDEX_KEY] == step_at_capture + 1
        if restore_kind == "checkpoint":
            sim.load_checkpoint(checkpoint, sync_step_count=False)
        else:
            sim.reset_backend_state(snapshot, sync_step_count=False)
        assert sim.get_step_count() == step_at_capture + 1
        np.testing.assert_allclose(box.get_pos(), pos_at_capture, atol=1e-4)
    finally:
        sim.close_scene()
