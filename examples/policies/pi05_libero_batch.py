"""Strict native LIBERO placement comparisons; run with profiles/libero.

Scene native_reference selects the simulator seed and initial state. --seeds
selects only PI05's independent CPU-noise stream. One official PI05 worker is
reused, with its action queue and noise reset for every episode.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from examples.policies.libero_contract import placement_streak, validate_scene_contract
from examples.policies.prepare_pi05 import CONFIG
from unisis.workflows.observations import policy_observation
from unisis.workflows.policies.config import PolicySpec
from unisis.workflows.tasks.libero import LiberoTask
from unisis.workflows.tasks.libero_bddl import load_bddl_problem

COMPLETION_CRITERION = (
    "native goal + model-commanded release + opening >= 0.07 m + "
    "object motion <= 0.001 m/tick for 20 ticks"
)


def fingerprint(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True)
class EpisodePlan:
    scene: Path
    target: Any
    simulator_seed: int
    policy_seed: int
    initial_state_index: int
    output: Path
    scene_sha256: str


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="PI05 noise seeds only")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--steps", type=int, default=280)
    parser.add_argument("--execution-horizon", type=int, choices=(10,), default=10)
    parser.add_argument("--noise-device", choices=("cpu",), default="cpu")
    parser.add_argument("--check-scene", action="store_true", help="Reset and step native scenes without loading a policy")
    parser.add_argument("--check-steps", type=int, default=2, help="Open-gripper no-op steps in --check-scene only")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be distinct uint32 values")
    if not 1 <= args.steps <= 280:
        parser.error("--steps must be between 1 and 280")
    if not 0 <= args.check_steps <= args.steps:
        parser.error("--check-steps must be between zero and --steps")
    args.scenes = [path.expanduser().resolve() for path in args.scenes]
    args.output = args.output.expanduser().resolve()
    if len({path.stem for path in args.scenes}) != len(args.scenes):
        parser.error("Scene filenames must have distinct stems")
    for path in args.scenes:
        if not path.is_file():
            parser.error(f"Scene does not exist: {path}")
    return args


def native_policy_spec(args):
    config = json.loads(CONFIG.read_text())["policy"]
    config["device"] = args.device
    config["execution_horizon"] = args.execution_horizon
    config["options"]["noise_device"] = args.noise_device
    spec = PolicySpec.model_validate(config)
    if spec.contract.control_mode != "osc_pose_delta" or spec.runtime != "pi05":
        raise ValueError("Native comparison requires the official PI05 worker and source OSC contract")
    return spec


def plan_episodes(args):
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError(f"Batch output is not empty: {args.output}")
    episodes = []
    for scene in args.scenes:
        target = validate_scene_contract(scene)
        reference = target.native_reference
        if not isinstance(reference.get("suite"), str) or not reference["suite"]:
            raise ValueError(f"{scene}: native_reference.suite is required")
        if "reset_seed" in reference and "seed" in reference and reference["reset_seed"] != reference["seed"]:
            raise ValueError(f"{scene}: conflicting native reset seeds")
        simulator_seed = reference.get("reset_seed", reference.get("seed"))
        for name, value in (
            ("task_id", reference.get("task_id")),
            ("initial_state_index", reference.get("initial_state_index")),
            ("seed", simulator_seed),
        ):
            if type(value) is not int or value < 0 or (name == "seed" and value >= 2**32):
                raise ValueError(f"{scene}: native_reference.{name} must be an explicit nonnegative integer")
        scene_hash = fingerprint(scene)["sha256"]
        for policy_seed in args.seeds:
            episodes.append(EpisodePlan(
                scene, target, simulator_seed, policy_seed, reference["initial_state_index"],
                args.output / scene.stem / f"seed-{policy_seed}", scene_hash,
            ))
    return episodes


class NativePlacementEnv:
    """Preserve native reset/observations and continue native physics after success.

    LiberoTask.step intentionally prevents calls after Gym termination. The
    official LiberoEnv.step underneath it allows continuation and does not reset.
    Use that existing API without changing native horizon or ignore_done.
    """

    def __init__(self, plan, *, max_steps):
        self.plan = plan
        self.max_steps = max_steps
        reference = plan.target.native_reference
        self.task = LiberoTask(
            suite=reference["suite"], task_id=reference["task_id"], image_size=256,
        )
        self.steps = 0

    def reset(self):
        observation = self.task.reset(
            seed=self.plan.simulator_seed, initial_state_index=self.plan.initial_state_index,
        )
        self.env = self.task.env
        self.native = self.env._env
        self.domain = self.native.env
        self.steps = 0
        descriptor = self.task.descriptor()
        reference = self.plan.target.native_reference
        for key in ("initial_state_sha256", "reset_state_sha256"):
            if key in reference and reference[key] != descriptor[key]:
                raise ValueError(f"Native {key} differs from the exported scene reference")
        for key, expected in reference.get("assets", {}).items():
            if key not in descriptor["assets"] or descriptor["assets"][key] != expected:
                raise ValueError(f"Native asset {key} differs from the exported scene reference")
        if descriptor["language"] != self.plan.target.language:
            raise ValueError("Native language differs from the scene instruction")
        problem = load_bddl_problem(self.env._task_bddl_file)
        predicates = [(predicate.name.lower(), predicate.args) for predicate in problem.goal_state]
        if predicates != [("in", (self.plan.target.target_object, self.plan.target.region))]:
            raise ValueError("Actual native BDDL does not match the scene placement goal")
        if problem.objects.get(self.plan.target.target_object) != self.plan.target.object_type:
            raise ValueError("Actual native target object type differs from the scene")
        if problem.object_types.get(self.plan.target.receiver) != self.plan.target.receiver_type:
            raise ValueError("Actual native receiver type differs from the scene")
        if self.domain.done or self.domain.horizon - self.domain.timestep < self.max_steps:
            raise ValueError("Native robosuite horizon cannot accommodate the complete requested episode")
        if self.domain.ignore_done:
            raise ValueError("Native comparison requires the unchanged ignore_done=False configuration")
        if not np.isclose(self.domain.control_timestep, .05) or not np.isclose(self.domain.model_timestep, .002):
            raise ValueError("Native comparison requires 20 Hz control and 2 ms physics")
        self.body_id = self.domain.obj_body_id[self.plan.target.target_object]
        controller = self.native.robots[0].controller
        if controller.name != "OSC_POSE" or not controller.use_delta:
            raise ValueError("Native comparison requires the source OSC_POSE relative controller")
        if self.native.check_success():
            raise ValueError("Native placement goal is already satisfied before policy actions")
        self.observation = policy_observation(observation, self.task.contract)
        self.raw = self.env._format_raw_obs(self.domain._get_observations())
        self.descriptor = descriptor
        return self.observation

    def object_position(self):
        position = np.asarray(self.native.sim.data.body_xpos[self.body_id], dtype=np.float64).copy()
        if not np.isfinite(position).all():
            raise RuntimeError("Native object position is not finite")
        return position

    def step(self, action):
        if self.steps >= self.max_steps:
            raise RuntimeError("Native placement runner reached its explicit step limit")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Native policy action must contain seven finite values")
        applied = np.clip(action, -1, 1)
        before_time = float(self.native.sim.data.time)
        before_tick = self.domain.timestep
        raw, reward, terminated, truncated, info = self.env.step(applied)
        self.steps += 1
        # Validate continuation rather than silently accepting a future upstream
        # auto-reset behavior. Do not set done=False or alter the native horizon.
        if self.env._env is not self.native or self.domain.timestep != before_tick + 1:
            raise RuntimeError("Native environment reset unexpectedly during a policy step")
        if not np.isclose(float(self.native.sim.data.time) - before_time, .05, rtol=0, atol=1e-9):
            raise RuntimeError("Native policy step did not advance exactly one 20 Hz control tick")
        if truncated or self.domain.done:
            raise RuntimeError("Native physics horizon ended before the strict placement evaluation")
        goal = bool(self.native.check_success())
        if bool(info["is_success"]) != goal:
            raise RuntimeError("Native step success disagrees with the unchanged native predicate")
        self.raw = raw
        self.observation = policy_observation(self.task._format(raw), self.task.contract)
        opening = float(np.asarray(raw["robot_state"]["gripper"]["qpos"]) @ [1., -1.])
        if not np.isfinite(opening):
            raise RuntimeError("Native gripper opening is not finite")
        return {
            "benchmark_goal": goal,
            "native_terminated": bool(terminated),
            "native_truncated": bool(truncated),
            "native_done": bool(info.get("done", False)),
            "native_physics_timestep": int(self.domain.timestep),
            "native_sim_time": float(self.native.sim.data.time),
            "reward": float(reward),
            "object_position": self.object_position().tolist(),
            "gripper_opening_m": opening,
            "action": action.tolist(),
            "applied_action": applied.tolist(),
            "action_clipped": bool(np.any(action != applied)),
        }

    def close(self):
        self.task.close()


def native_provenance(env, output):
    """Capture actual compiled/model XML and the native source used by this run."""
    from libero.libero.envs.predicates import base_predicates
    from robosuite.environments.base import MujocoEnv

    native = env.native
    xml = {}
    for name, content in (
        ("assembled_model.xml", env.domain.model.get_xml()),
        ("compiled_model.xml", native.sim.model.get_xml()),
    ):
        path = output / name
        path.write_text(content)
        xml[name] = fingerprint(path)
    sources = {
        "runner": __file__,
        "task_adapter": inspect.getsourcefile(type(env.task)),
        "lerobot_environment": inspect.getsourcefile(type(env.env)),
        "native_environment_step": inspect.getsourcefile(env.domain.step),
        "native_wrapper": inspect.getsourcefile(type(native)),
        "robosuite_environment": inspect.getsourcefile(MujocoEnv),
        "controller": inspect.getsourcefile(type(native.robots[0].controller)),
        "gripper": inspect.getsourcefile(type(native.robots[0].gripper)),
        "native_predicates": inspect.getsourcefile(base_predicates),
        "native_object_state": inspect.getsourcefile(type(env.domain.object_states_dict[env.plan.target.region])),
        "native_bddl": env.env._task_bddl_file,
        "scene_bddl": env.plan.target.bddl_path,
        "source_policy_config": CONFIG,
    }
    for key, model in {
        "base_model": env.domain.model,
        "robot": native.robots[0].robot_model,
        "gripper_model": native.robots[0].gripper,
        **env.domain.objects_dict,
        **env.domain.fixtures_dict,
    }.items():
        file = getattr(model, "file", None)
        if file:
            sources[f"model_xml:{key}"] = file
    return {
        "xml": xml,
        "sources": {name: fingerprint(path) for name, path in sources.items()},
        "scope": "actual compiled and assembled XML, loaded top-level object/robot XML and listed source files; mesh/texture bytes excluded",
    }


def save_observation(path, env):
    np.savez(
        path,
        state=env.observation["observation.state"],
        front=env.observation["observation.images.image"],
        wrist=env.observation["observation.images.image2"],
        raw_front=env.raw["pixels"]["image"],
        raw_wrist=env.raw["pixels"]["image2"],
        sim_state=env.task.snapshot()["sim_state"],
        qpos=np.asarray(env.native.sim.data.qpos),
        qvel=np.asarray(env.native.sim.data.qvel),
    )


def run_episode(plan, args, spec, *, policy=None):
    from unisis.workflows.policies import load_policy

    if fingerprint(plan.scene)["sha256"] != plan.scene_sha256:
        raise ValueError("Scene changed after batch preflight")
    plan.output.mkdir(parents=True, exist_ok=True)
    if any(plan.output.iterdir()):
        raise FileExistsError(f"Episode output is not empty: {plan.output}")
    report = {
        "status": "runtime_error", "success": None, "steps": 0,
        "backend": "native_libero", "experimental_sim_transfer": False,
        "scene": str(plan.scene), "scene_sha256": plan.scene_sha256,
        "placement_target": asdict(plan.target),
        "native_reference": plan.target.native_reference,
        "suite": plan.target.native_reference["suite"], "task_id": plan.target.native_reference["task_id"],
        "simulator_reset_seed": plan.simulator_seed, "policy_noise_seed": plan.policy_seed,
        "initial_state_index": plan.initial_state_index,
        "task": plan.target.language,
        "completion_criterion": COMPLETION_CRITERION,
        "max_steps": args.steps, "benchmark_goal": False,
        "first_benchmark_goal_step": None, "released_stable_steps": 0,
        "native_terminated_steps": [],
        "continuation": {
            "step_api": "lerobot.sim.integrations.libero.LiberoEnv.step",
            "reset_api": "unisis.workflows.tasks.libero.LiberoTask.reset",
            "success_termination": "recorded; continue native steps until strict placement or explicit limit",
            "auto_reset": False, "native_horizon_modified": False, "ignore_done_modified": False,
        },
        "control_mode": spec.contract.control_mode,
        "policy_spec": spec.model_dump(mode="json"),
        "model_ran": False,
    }
    env, trace = None, None
    actions, applied_actions = [], []
    owns_policy = policy is None
    try:
        env = NativePlacementEnv(plan, max_steps=args.steps)
        env.reset()
        if env.task.contract != spec.contract:
            raise ValueError("Actual native task contract differs from the pinned checkpoint contract")
        report["native_descriptor"] = env.descriptor
        report["native_provenance"] = native_provenance(env, plan.output)
        report["native_controller"] = {
            "class": type(env.native.robots[0].controller).__module__ + "." + type(env.native.robots[0].controller).__name__,
            "control_hz": 20, "physics_dt_seconds": float(env.domain.model_timestep),
            "horizon": int(env.domain.horizon), "ignore_done": bool(env.domain.ignore_done),
        }
        save_observation(plan.output / "initial_observation.npz", env)
        if not args.check_scene:
            if policy is None:
                policy = load_policy(spec, env.task.contract)
            policy.reset(seed=plan.policy_seed)
        previous_position = env.object_position()
        trace = (plan.output / "trace.jsonl").open("w", buffering=1)
        count = args.check_steps if args.check_scene else args.steps
        for step in range(count):
            observation = env.observation
            started = time.monotonic()
            action = (
                np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
                if args.check_scene else policy.act(observation)
            )
            report["model_ran"] = not args.check_scene
            seconds = time.monotonic() - started
            row = env.step(action)
            actions.append(row["action"])
            applied_actions.append(row["applied_action"])
            position = np.asarray(row["object_position"])
            motion = float(np.linalg.norm(position - previous_position))
            previous_position = position
            report["steps"] = step + 1
            report["benchmark_goal"] = row["benchmark_goal"]
            if row["benchmark_goal"] and report["first_benchmark_goal_step"] is None:
                report["first_benchmark_goal_step"] = step + 1
            if row["native_terminated"]:
                report["native_terminated_steps"].append(step + 1)
            if not args.check_scene:
                report["released_stable_steps"] = placement_streak(
                    report["released_stable_steps"], goal_met=row["benchmark_goal"],
                    gripper_command=float(row["action"][6]), opening_m=row["gripper_opening_m"], motion_m=motion,
                )
                report["success"] = report["released_stable_steps"] >= 20
            row.update({
                "step": step + 1, "object_motion_m": motion,
                "released_stable_steps": report["released_stable_steps"], "success": report["success"],
                "policy_seconds": seconds, "state_before": observation["observation.state"].tolist(),
                "state_after": env.observation["observation.state"].tolist(),
                "action_source": "scene_check_dummy_action" if args.check_scene else "official_pi05_worker",
            })
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            print(
                f"native step={step + 1} goal={row['benchmark_goal']} "
                f"released_stable_steps={report['released_stable_steps']} success={report['success']}", flush=True,
            )
            if report["success"]:
                break
        save_observation(plan.output / "final_observation.npz", env)
        report["status"] = "scene_checked" if args.check_scene else ("completed" if report["success"] else "timeout")
        return report
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        try:
            if trace is not None:
                trace.close()
            np.save(plan.output / "actions.npy", np.asarray(actions, dtype=np.float32).reshape(-1, 7))
            np.save(plan.output / "applied_actions.npy", np.asarray(applied_actions, dtype=np.float32).reshape(-1, 7))
            if policy is not None:
                try:
                    report["policy"] = policy.metadata()
                except Exception as exc:
                    report["policy_metadata_error"] = {"type": type(exc).__name__, "message": str(exc)}
            write_json(plan.output / "report.json", report)
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                if owns_policy and policy is not None:
                    policy.close()


def run_batch(args):
    from unisis.workflows.policies import load_policy

    episodes = plan_episodes(args)
    spec = native_policy_spec(args)
    args.output.mkdir(parents=True, exist_ok=True)
    batch = {
        "status": "running", "backend": "native_libero", "outcomes": [],
        "policy_spec": spec.model_dump(mode="json"), "check_scene": args.check_scene,
        "planned_episodes": [
            {"scene": str(plan.scene), "simulator_reset_seed": plan.simulator_seed,
             "suite": plan.target.native_reference["suite"], "task_id": plan.target.native_reference["task_id"],
             "policy_noise_seed": plan.policy_seed, "initial_state_index": plan.initial_state_index,
             "output": str(plan.output)} for plan in episodes
        ],
    }
    write_json(args.output / "batch.json", batch)
    policy = None
    try:
        if not args.check_scene:
            policy = load_policy(spec, spec.contract)
        for plan in episodes:
            print(
                f"Native episode: {plan.scene.name}, reset seed={plan.simulator_seed}, "
                f"initial state={plan.initial_state_index}, policy noise seed={plan.policy_seed}", flush=True,
            )
            report = run_episode(plan, args, spec, policy=policy)
            batch["outcomes"].append({
                "scene": str(plan.scene), "policy_noise_seed": plan.policy_seed,
                "suite": plan.target.native_reference["suite"], "task_id": plan.target.native_reference["task_id"],
                "simulator_reset_seed": plan.simulator_seed, "initial_state_index": plan.initial_state_index,
                "status": report["status"], "success": report["success"], "steps": report["steps"],
                "first_benchmark_goal_step": report["first_benchmark_goal_step"], "output": str(plan.output),
            })
            write_json(args.output / "batch.json", batch)
        batch["status"] = "scene_checked" if args.check_scene else "completed"
        return batch["outcomes"]
    except BaseException as exc:
        batch["status"] = "runtime_error"
        batch["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        try:
            write_json(args.output / "batch.json", batch)
        finally:
            if policy is not None:
                policy.close()


def main():
    args = parse_args()
    outcomes = run_batch(args)
    if not args.check_scene and not all(item["success"] for item in outcomes):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
