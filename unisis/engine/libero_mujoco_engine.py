"""
LIBERO MuJoCo adapter (legacy / not a registered Unisis physics backend).

LIBERO is a benchmark suite. Do not use ``Unisis(backend="libero")`` — that name
was removed from ``SUPPORTED_ENGINES``. Prefer ``backend="genesis"`` (and later
mujoco) with LIBERO scene YAMLs under ``examples/synthesis/libero`` /
``examples/teleop/realsense/libero``.

This module remains for optional direct use of the old robosuite/MuJoCo env wrapper.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device


def _can_import() -> bool:
    # Ensure local LIBERO repo is importable even when not installed as a package.
    # Expected layout: <project_root>/LIBERO/libero/libero/...
    project_root = Path(__file__).resolve().parents[2]
    libero_root = project_root / "LIBERO"
    if libero_root.is_dir() and str(libero_root) not in sys.path:
        sys.path.insert(0, str(libero_root))
    try:
        import bddl  # noqa: F401
        import libero  # noqa: F401
        import libero.libero  # noqa: F401
        import mujoco  # noqa: F401
        import robosuite  # noqa: F401

        return True
    except Exception:
        return False


@dataclass
class LiberoSceneConfig:
    suite: str = "libero_object"
    task_id: int = 7
    # Alternative to suite/task_id: directly provide a bddl file.
    bddl_file: Optional[str] = None
    # robosuite control params
    control_freq: int = 20
    horizon: int = 1000
    ignore_done: bool = False
    # rendering
    camera_heights: int = 256
    camera_widths: int = 256


class LiberoMuJoCoScene:
    def __init__(self, cfg: LiberoSceneConfig):
        self.cfg = cfg
        self.env = None
        self.obs = None
        self._built = False
        # Expose MuJoCo model/data to Unisis sync collectors
        self.model = None
        self.data = None
        self.entity_refs = []
        self._step_count = 0

    def build(self, **kwargs: Any) -> None:
        if self._built:
            return

        import torch
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        if self.cfg.bddl_file:
            bddl = self.cfg.bddl_file
            task_language = ""
        else:
            suite = benchmark.get_benchmark_dict()[self.cfg.suite]()
            task = suite.get_task(self.cfg.task_id)
            task_language = task.language
            bddl = os.path.join(
                get_libero_path("bddl_files"),
                task.problem_folder,
                task.bddl_file,
            )

        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=self.cfg.camera_heights,
            camera_widths=self.cfg.camera_widths,
            control_freq=int(self.cfg.control_freq),
            horizon=int(self.cfg.horizon),
            ignore_done=bool(self.cfg.ignore_done),
        )
        self.env.seed(0)
        self.env.reset()

        # Set LIBERO canonical init state if available (keeps task deterministic)
        if not self.cfg.bddl_file:
            # PyTorch >= 2.6 defaults torch.load(weights_only=True); LIBERO init_states are pickled arrays.
            init_states_path = os.path.join(
                get_libero_path("init_states"),
                task.problem_folder,
                task.init_states_file,
            )
            init_states = torch.load(init_states_path, weights_only=False)
            self.obs = self.env.set_init_state(init_states[0])
            # Convenience fields for demos
            self.task_language = task_language
            self.task_name = task.name
        else:
            self.obs = self.env.reset()
            self.task_language = ""
            self.task_name = os.path.basename(bddl)

        # Bind MuJoCo model/data (robosuite sim) for Unity sync.
        try:
            sim = getattr(self.env, "env", None)
            sim = getattr(sim, "sim", None) if sim is not None else None
            if sim is not None:
                self.model = getattr(sim, "model", None)
                self.data = getattr(sim, "data", None)
        except Exception:
            self.model = None
            self.data = None

        # Bind any placeholder backend entities (MuJoCoEntity) to model/data.
        if self.model is not None and self.data is not None:
            nq = int(getattr(self.model, "nq", 0))
            for i, be in enumerate(list(self.entity_refs)):
                try:
                    if hasattr(be, "_set_idx"):
                        be._set_idx(i)
                    if hasattr(be, "_bind_mujoco"):
                        be._bind_mujoco(
                            self.model,
                            self.data,
                            actuator_indices=list(
                                range(int(getattr(self.model, "nu", 0)))
                            ),
                            qpos_slice=(0, nq),
                        )
                except Exception:
                    continue

        self._built = True

    def step(self, action=None, **kwargs: Any) -> Tuple[Any, float, bool, dict]:
        if not self._built:
            self.build()
        if action is None:
            action = [0, 0, 0, 0, 0, 0, 1]
        self.obs, reward, done, info = self.env.step(action)
        self._step_count += 1
        return self.obs, reward, done, info

    def reset(self) -> Any:
        if not self._built:
            self.build()
        self.obs = self.env.reset()
        return self.obs

    def render_rgb(self) -> Optional[Any]:
        if not self._built or self.obs is None:
            return None
        # robosuite uses upside-down images; caller can flip for display
        return self.obs.get("agentview_image")

    def close(self) -> None:
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
        self.env = None
        self.obs = None
        self._built = False


class LiberoMuJoCoEngine(BaseEngine):
    @property
    def name(self) -> str:
        return "libero"

    def initialize(self, device: Device = Device.CPU, **kwargs) -> None:
        # Device is handled by PyTorch / rendering; simulation itself is CPU.
        self.device = device

    def is_available(self) -> bool:
        return _can_import()

    def create_scene(self, **kwargs) -> LiberoMuJoCoScene:
        cfg = LiberoSceneConfig(
            suite=kwargs.get("suite", "libero_object"),
            task_id=int(kwargs.get("task_id", 7)),
            bddl_file=kwargs.get("bddl_file"),
            control_freq=int(kwargs.get("control_freq", kwargs.get("hz", 20))),
            horizon=int(kwargs.get("horizon", 1000)),
            ignore_done=bool(kwargs.get("ignore_done", False)),
            camera_heights=int(kwargs.get("camera_heights", 256)),
            camera_widths=int(kwargs.get("camera_widths", 256)),
        )
        return LiberoMuJoCoScene(cfg)

    def create_entity(self, scene: Any, entity_config: dict, **kwargs) -> Any:
        """
        Create a placeholder backend entity so Unisis Unity sync can register and send mesh/state.
        LIBERO itself owns the full scene; this entity is just a handle bound to MuJoCo model/data.
        """
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        entity_id = entity_config.get("id", "libero_env")
        entity_type = entity_config.get("type", "mjcf")
        be = MuJoCoEntity(
            entity_id=entity_id,
            entity_type=entity_type,
            position=entity_config.get("position", [0, 0, 0]),
            rotation=entity_config.get("rotation", [1, 0, 0, 0]),
            velocity=entity_config.get("velocity", [0, 0, 0]),
            config={
                k: v
                for k, v in entity_config.items()
                if k not in ["id", "type", "position", "rotation", "velocity"]
            },
            backend_entity=None,
        )
        # Ensure the scene tracks it for collectors
        if not hasattr(scene, "entity_refs") or scene.entity_refs is None:
            scene.entity_refs = []
        scene.entity_refs.append(be)
        return be

    def get_state_collector(self) -> Optional[Any]:
        from unisis.engine.data.collectors.mujoco_state import MuJoCoStateCollector

        return MuJoCoStateCollector()

    def get_mesh_collector(self, project_root: Optional[str] = None) -> Optional[Any]:
        from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector

        return MuJoCoMeshCollector(project_root=project_root)
