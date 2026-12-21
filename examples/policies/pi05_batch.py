"""Evaluate supported LIBERO rigid-placement transfers across scenes and seeds."""

import argparse
import json
from pathlib import Path

from examples.policies.pi05_genesis import (
    PolicyEpisodeIncomplete,
    policy_spec,
    run_episode,
    validate_scene_contract,
)
from examples.policies.pi05_genesis import (
    parse_args as episode_args,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("genesis", "newton"), default="newton")
    parser.add_argument("--scenes", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--simulation-seed", type=int,
        help="Use one simulator seed for all trials (defaults to each policy seed)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--steps", type=int, default=280)
    parser.add_argument("--noise-device", choices=("cpu", "policy"))
    parser.add_argument("--newton-lighting", choices=("directional", "ambient"))
    parser.add_argument("--arm-controller", choices=("ik", "osc"))
    parser.add_argument("--execution-horizon", type=int)
    args = parser.parse_args(argv)
    if args.arm_controller == "osc" and args.backend != "newton":
        parser.error("--arm-controller osc requires --backend newton")
    if args.newton_lighting is not None and args.backend != "newton":
        parser.error("--newton-lighting requires --backend newton")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be distinct uint32 values")
    if args.simulation_seed is not None and not 0 <= args.simulation_seed < 2**32:
        parser.error("--simulation-seed must be a uint32")
    if args.steps < 1 or (args.execution_horizon is not None and args.execution_horizon < 1):
        parser.error("--steps and --execution-horizon must be positive")
    args.scenes = [path.expanduser().resolve() for path in args.scenes]
    if len({path.stem for path in args.scenes}) != len(args.scenes):
        parser.error("Scene filenames must have distinct stems for separate episode outputs")
    for path in args.scenes:
        if not path.is_file():
            parser.error(f"Scene does not exist: {path}")
    return args


def run_batch(args):
    from examples.synthesis.libero.libero_common import load_libero_scene_spec
    from unisis.workflows.policies import load_policy

    episodes = []
    for scene in args.scenes:
        spec = load_libero_scene_spec(scene)
        validate_scene_contract(spec)
        for seed in args.seeds:
            output = args.output / scene.stem / f"seed-{seed}"
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                raise FileExistsError(f"Episode output is not empty: {output}")
            argv = ["--scene", str(scene), "--seed", str(seed), "--output", str(output),
                    "--device", args.device, "--steps", str(args.steps)]
            if args.simulation_seed is not None:
                argv += ["--simulation-seed", str(args.simulation_seed)]
            if args.arm_controller is not None:
                argv += ["--arm-controller", args.arm_controller]
            if args.noise_device is not None:
                argv += ["--noise-device", args.noise_device]
            if args.newton_lighting is not None:
                argv += ["--newton-lighting", args.newton_lighting]
            if args.execution_horizon is not None:
                argv += ["--execution-horizon", str(args.execution_horizon)]
            episodes.append(episode_args(argv, backend=args.backend))

    # A CLI batch owns its Genesis runtime. Never destroy an embedding caller's
    # initialized runtime or leave later seeds using a previous gs.init seed.
    gs = None
    if args.backend == "genesis":
        import genesis as gs

        if gs._initialized:
            raise RuntimeError("Run the Genesis batch in a fresh process")
    spec = policy_spec(episodes[0])
    policy = load_policy(spec, spec.contract)
    outcomes = []
    try:
        for episode in episodes:
            print(f"Live {args.backend} episode: {episode.scene.name}, seed={episode.seed}", flush=True)
            try:
                report = run_episode(episode, policy=policy)
            except PolicyEpisodeIncomplete as exc:
                report = exc.report
            finally:
                if gs is not None and gs._initialized:
                    gs.destroy()
            outcomes.append({
                "scene": str(episode.scene),
                "suite": report.get("native_reference", {}).get("suite"),
                "task_id": report.get("native_reference", {}).get("task_id"),
                "initial_state_index": report.get("native_reference", {}).get("initial_state_index"),
                "seed": episode.seed,
                "policy_seed": episode.seed,
                "simulation_seed": episode.seed if episode.simulation_seed is None else episode.simulation_seed,
                "success": report["success"],
                "steps": report["steps"],
                "output": str(episode.output),
            })
            print(json.dumps({"outcomes": outcomes}), flush=True)
    finally:
        policy.close()
    return outcomes


def main():
    outcomes = run_batch(parse_args())
    if not all(item["success"] for item in outcomes):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
