"""reset_scene restores pose and velocities after manual perturbation (Genesis)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from unisis import Unisis
from unisis.engine.config import Device, SimOptionsConfig

os.environ.setdefault("UNISIS_DISABLE_UNITY", "1")

POS_TOL = 1e-3
VEL_TOL = 1e-3
QUAT_TOL = 1e-3

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ALPHABET_SOUP_XML = (
    _REPO_ROOT
    / "assets/libero/assets/stable_hope_objects/alphabet_soup/alphabet_soup.xml"
)


def _to_numpy3(value) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return arr[:3]


def _to_numpy4(value) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return arr[:4]


def _quat_close(actual, expected, *, atol: float = QUAT_TOL) -> bool:
    a = _to_numpy4(actual)
    e = _to_numpy4(expected)
    return bool(np.linalg.norm(a - e) <= atol or np.linalg.norm(a + e) <= atol)


def _set_freejoint_velocity(entity, linear, angular) -> None:
    backend = entity.backend_entity
    if backend is None or not hasattr(backend, "joints"):
        raise RuntimeError(f"Entity {entity.id!r} has no backend joints.")

    linear = _to_numpy3(linear)
    angular = _to_numpy3(angular)
    vel6 = np.concatenate([linear, angular])

    for joint in backend.joints:
        n_joint_dofs = int(getattr(joint, "n_dofs", 0) or 0)
        dofs_idx = getattr(joint, "dofs_idx_local", None)
        if n_joint_dofs != 6 or not dofs_idx or len(dofs_idx) != 6:
            continue
        backend.set_dofs_velocity(vel6, dofs_idx_local=list(dofs_idx))
        return

    raise RuntimeError(f"Entity {entity.id!r} has no 6-DoF free joint.")


def _capture_entity_state(entity) -> dict[str, np.ndarray]:
    entity.update_from_backend()
    return {
        "position": _to_numpy3(entity.get_pos()),
        "rotation": _to_numpy4(entity.get_quat()),
        "linear_velocity": _to_numpy3(entity.backend_entity.get_vel()),
        "angular_velocity": _to_numpy3(entity.get_angular_velocity_world()),
    }


def _build_free_object_scene(entity_config: dict) -> tuple[Unisis, object]:
    sim = Unisis(backend="genesis", device=Device.CPU, service=None)
    sim.initialize(precision="32")

    sim.add_entity({"id": "ground", "type": "plane", "position": [0.0, 0.0, 0.0]})
    entity = sim.add_entity(dict(entity_config))

    sim.create_scene(
        auto_build=False,
        sim_options=SimOptionsConfig(dt=0.002, gravity=(0.0, 0.0, -9.81)),
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
    )
    sim.build_scene(sync_entity_pose=True)
    return sim, entity


def _perturb_entity(entity) -> None:
    entity.set_position(
        [
            float(entity.position[0]) + 0.05,
            float(entity.position[1]) - 0.03,
            float(entity.position[2]) + 0.02,
        ]
    )
    entity.set_rotation([0.9238795, 0.0, 0.3826834, 0.0])  # 45 deg about +X
    _set_freejoint_velocity(
        entity,
        linear=[0.15, -0.08, 0.04],
        angular=[0.6, -0.25, 0.35],
    )
    entity.update_from_backend()


FREE_OBJECT_CONFIGS = [
    pytest.param(
        {
            "id": "free_box",
            "type": "box",
            "size": [0.05, 0.05, 0.05],
            "position": [-0.1, -0.2, 0.92],
            "euler": [0, 0, 0],
            "density": 300.0,
        },
        id="box_euler_zero",
    ),
    pytest.param(
        {
            "id": "alphabet_soup_1",
            "type": "mjcf",
            "file": str(_ALPHABET_SOUP_XML),
            "position": [-0.12, -0.24, 0.92],
            "euler": [0, 0, 0],
        },
        id="alphabet_soup_euler_zero",
        marks=pytest.mark.skipif(
            not _ALPHABET_SOUP_XML.is_file(),
            reason="alphabet_soup asset missing (init assets submodule)",
        ),
    ),
]


@pytest.mark.parametrize("entity_config", FREE_OBJECT_CONFIGS)
def test_reset_scene_restores_pose_and_velocities(entity_config: dict) -> None:
    sim, entity = _build_free_object_scene(entity_config)
    try:
        baseline = _capture_entity_state(entity)
        _perturb_entity(entity)
        for _ in range(5):
            sim.step()

        disturbed = _capture_entity_state(entity)
        assert not np.allclose(
            disturbed["position"], baseline["position"], atol=POS_TOL
        )
        assert not _quat_close(disturbed["rotation"], baseline["rotation"])
        assert not np.allclose(
            disturbed["linear_velocity"],
            baseline["linear_velocity"],
            atol=VEL_TOL,
        )
        assert not np.allclose(
            disturbed["angular_velocity"],
            baseline["angular_velocity"],
            atol=VEL_TOL,
        )

        sim.reset_scene()
        entity.update_from_backend()
        restored = _capture_entity_state(entity)

        assert np.allclose(
            restored["position"], baseline["position"], atol=POS_TOL, rtol=0.0
        ), (
            f"position not restored: baseline={baseline['position']}, "
            f"restored={restored['position']}"
        )
        assert _quat_close(restored["rotation"], baseline["rotation"]), (
            f"rotation not restored: baseline={baseline['rotation']}, "
            f"restored={restored['rotation']}"
        )
        assert np.allclose(
            restored["linear_velocity"],
            baseline["linear_velocity"],
            atol=VEL_TOL,
            rtol=0.0,
        ), (
            f"linear velocity not restored: baseline={baseline['linear_velocity']}, "
            f"restored={restored['linear_velocity']}"
        )
        assert np.allclose(
            restored["angular_velocity"],
            baseline["angular_velocity"],
            atol=VEL_TOL,
            rtol=0.0,
        ), (
            f"angular velocity not restored: baseline={baseline['angular_velocity']}, "
            f"restored={restored['angular_velocity']}"
        )
    finally:
        sim.close_scene()
