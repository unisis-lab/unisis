"""Thin adapter to LeRobot's native LIBERO environment, not a port to another engine."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
from pydantic import Field

from ..config import Config
from ..errors import WorkflowError, require
from .base import TaskContract


class LiberoTaskConfig(Config):
    suite: str = "libero_object"
    task_id: int = Field(default=0, ge=0)
    image_size: int = Field(default=256, ge=32, le=1024)
    horizon: int | None = Field(default=None, ge=1)


def _hash_array(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _prepare_native_config():
    """Avoid upstream's interactive first-import prompt; preserve existing config."""
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise WorkflowError(
            "dependency_unavailable",
            "Install `uv sync --project profiles/libero --locked`",
        )
    root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    # Upstream defaults to a global ~/.libero pointing at one installation. Separate
    # profiles must not inherit stale paths or rewrite another project's settings.
    identity = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    default = Path.home() / ".cache" / "unisis" / "libero" / identity
    config = Path(os.environ.setdefault("LIBERO_CONFIG_PATH", str(default)))
    config.mkdir(parents=True, exist_ok=True)
    paths = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(root.parent / "datasets"),
        "assets": str(root / "assets"),
    }
    try:
        with (config / "config.yaml").open("x") as handle:
            # JSON is valid YAML; no eager PyYAML dependency needed in the workflow.
            json.dump(paths, handle)
    except FileExistsError:
        pass


class LiberoTask:
    def __init__(
        self, *, suite="libero_object", task_id=0, image_size=256, horizon=None
    ):
        if not isinstance(task_id, int) or isinstance(task_id, bool) or task_id < 0:
            raise WorkflowError("invalid_task", "task_id must be a nonnegative integer")
        if not isinstance(image_size, int) or not 32 <= image_size <= 1024:
            raise WorkflowError(
                "invalid_task", "image_size must be an integer from 32 to 1024"
            )
        if horizon is not None and (not isinstance(horizon, int) or horizon < 1):
            raise WorkflowError("invalid_task", "horizon must be a positive integer")
        _prepare_native_config()
        try:
            native = require("lerobot.envs.libero", "libero")
        except RuntimeError as exc:
            # Numba may try to write beside a read-only dependency installation.
            if "cannot cache function" not in str(
                exc
            ) or "no locator available" not in str(exc):
                raise
            raise WorkflowError(
                "cache_unavailable",
                str(exc),
                category="storage",
                stage="task.load",
                details={"exception_type": type(exc).__name__, "cache": "numba"},
                suggested_action=(
                    "Set NUMBA_CACHE_DIR to a writable directory before starting the task "
                    "process. If the error persists, inspect Numba's cache support for the "
                    "reported source file. Do not modify the installed dependency."
                ),
            ) from exc
        try:
            task_suite = native._get_suite(suite)
            if task_id >= len(task_suite.tasks):
                raise ValueError(f"task_id {task_id} exceeds the {suite} task count")
            self.env = native.LiberoEnv(
                task_suite=task_suite,
                task_id=task_id,
                task_suite_name=suite,
                episode_length=horizon,
                obs_type="pixels_agent_pos",
                observation_width=image_size,
                observation_height=image_size,
                init_states=True,
                n_envs=1,
                control_freq=20,
                control_mode="relative",
                num_steps_wait=10,
                hard_reset=True,
            )
        except ValueError as exc:
            raise WorkflowError("invalid_task", str(exc)) from exc
        self.suite = suite
        self.task_id = task_id
        self.horizon = self.env._max_episode_steps
        self.contract = TaskContract(
            robot="franka_panda",
            control_mode="osc_pose_delta",
            action_names=(
                "delta_x",
                "delta_y",
                "delta_z",
                "delta_rot_x",
                "delta_rot_y",
                "delta_rot_z",
                "gripper",
            ),
            action_units=("normalized",) * 7,
            action_low=(-1.0,) * 7,
            action_high=(1.0,) * 7,
            control_hz=20,
            state_names=(
                "eef_x",
                "eef_y",
                "eef_z",
                "eef_axisangle_x",
                "eef_axisangle_y",
                "eef_axisangle_z",
                "gripper_left_qpos",
                "gripper_right_qpos",
            ),
            cameras={
                f"observation.images.{name}": (image_size, image_size, 3)
                for name in ("image", "image2")
            },
            language_required=True,
        )
        self.steps = 0
        self._ready = False
        self._episode = {}
        self._obs = None
        bddl = Path(self.env._task_bddl_file)
        self._assets = {
            "bddl_sha256": hashlib.sha256(bddl.read_bytes()).hexdigest(),
            "initial_states_sha256": _hash_array(self.env._init_states),
        }

    def descriptor(self):
        return {
            "provider": "libero",
            "suite": self.suite,
            "task_id": self.task_id,
            "task": self.env.task,
            "language": self.env.task_description,
            "robot": "franka_panda",
            "engine": "mujoco",
            "controller": "OSC_POSE",
            "control_mode": "relative",
            "control_hz": 20,
            "settle_steps": 10,
            "horizon": self.horizon,
            "initial_state_count": len(self.env._init_states),
            "versions": {
                name: _version(name)
                for name in ("lerobot", "hf-libero", "robosuite", "mujoco")
            },
            "assets": self._assets,
            **self._episode,
        }

    def _format(self, raw):
        # Use the upstream quaternion convention and image rotation exactly once.
        # Passing BCHW uint8 to its image step keeps original pixel values intact.
        torch = require("torch", "libero")
        processor = require(
            "lerobot.processor.env_processor", "libero"
        ).LiberoProcessorStep()
        robot = raw["robot_state"]
        batch = {
            "observation.robot_state": {
                "eef": {
                    "pos": torch.as_tensor(robot["eef"]["pos"])[None],
                    "quat": torch.as_tensor(robot["eef"]["quat"])[None],
                },
                "gripper": {"qpos": torch.as_tensor(robot["gripper"]["qpos"])[None]},
            }
        }
        for key, pixels in raw["pixels"].items():
            batch[f"observation.images.{key}"] = torch.from_numpy(
                np.ascontiguousarray(pixels)
            ).permute(2, 0, 1)[None]
        processed = processor.observation(batch)
        result = {
            "observation.state": processed["observation.state"][0].numpy().copy(),
            "task": self.env.task_description,
        }
        for key in self.contract.cameras:
            result[key] = processed[key][0].permute(1, 2, 0).numpy().copy()
        return result

    def reset(self, *, seed: int, initial_state_index: int):
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise WorkflowError("invalid_seed", "seed must be a nonnegative integer")
        count = len(self.env._init_states)
        if (
            not isinstance(initial_state_index, int)
            or isinstance(initial_state_index, bool)
            or not 0 <= initial_state_index < count
        ):
            raise WorkflowError(
                "invalid_initial_state", f"initial_state_index must be in [0,{count})"
            )
        self._ready = False
        # Native wrapper normally cycles this counter; set it explicitly every reset.
        self.env.init_state_id = initial_state_index
        raw, _ = self.env.reset(seed=seed)
        self.steps = 0
        self._episode = {
            "seed": seed,
            "initial_state_index": initial_state_index,
            "initial_state_sha256": _hash_array(
                self.env._init_states[initial_state_index]
            ),
            "reset_state_sha256": _hash_array(self.snapshot()["sim_state"]),
        }
        self._obs = self._format(raw)
        self._ready = True
        return self.observe()

    def observe(self):
        """Robot sensors and task instruction only, including the terminal observation."""
        if self._obs is None:
            raise WorkflowError("reset_required", "Reset before observing")
        return deepcopy(self._obs)

    def apply_action(self, action):
        """Advance one control step without exposing benchmark reward or success."""
        self.step(action)

    def step(self, action):
        if not self._ready:
            raise WorkflowError(
                "reset_required", "Reset before stepping a task or after episode end"
            )
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise WorkflowError(
                "invalid_action", "LIBERO actions must be seven finite values"
            )
        applied_action = np.clip(action, -1, 1)
        raw, reward, terminated, truncated, info = self.env.step(applied_action)
        self.steps += 1
        truncated = bool(truncated or (self.steps >= self.horizon and not terminated))
        terminated = bool(terminated)
        self._ready = not (terminated or truncated)
        self._obs = self._format(raw)
        return (
            self.observe(),
            float(reward),
            terminated,
            truncated,
            {
                **info,
                "success": bool(info["is_success"]),
                "steps": self.steps,
                "raw_action": action.tolist(),
                "applied_action": applied_action.tolist(),
                "action_clipped": bool(np.any(action != applied_action)),
            },
        )

    def snapshot(self):
        if self.env._env is None:
            raise WorkflowError(
                "reset_required", "Reset before requesting the simulator state"
            )
        return {"sim_state": np.asarray(self.env._env.get_sim_state()).copy()}

    def read_privileged(self):
        """Native exact simulator state, explicitly separate from policy observations.

        This is a MuJoCo state vector, not an object pose map or complete engine
        checkpoint. Its coordinates and component ordering require the same model.
        """
        return {
            "sim_state": self.snapshot()["sim_state"],
            "metadata": {
                "source": "libero.OffScreenRenderEnv.get_sim_state",
                "encoding": "native_mujoco_flattened_state",
                "frame": "model-defined generalized coordinates; not a world-frame pose array",
                "units": (
                    "mixed native SI state components; seconds, metres, radians and velocities"
                ),
                "requires_same_model": True,
                "steps": self.steps,
            },
        }

    def render(self):
        if self._obs is None:
            raise WorkflowError("reset_required", "Reset before rendering")
        return self._obs["observation.images.image"].copy()

    def close(self):
        self._ready = False
        self._obs = None
        self.env.close()


def make_libero_task(**options):
    config = LiberoTaskConfig.model_validate(options)
    return LiberoTask(**config.model_dump())
