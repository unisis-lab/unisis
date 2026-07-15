"""离线诊断 SmolVLA Agent checkpoint 的夹爪输出。

这个脚本不会启动 Genesis，也不会执行或修改数据集。它会读取 LeRobot
数据集中的一个真实观测，将该观测原样送入 checkpoint，并对比：

1. 当前帧及后续帧的数据集 action；
2. checkpoint 对同一个固定观测生成的 action chunk；
3. 每次预测的夹爪值及其 ``open``/``close`` 解释。

如果模型对数据集第 0 帧本身就稳定输出负夹爪值，问题位于训练结果或 policy
推理配置，不在 Genesis、camera capture 或 replay。如果这里输出正值，但在线
eval 输出负值，则应继续检查在线 observation 的相机和 proprio 预处理差异。

使用当前 eval 配置诊断第 0 帧：

    uv run python \
        examples/synthesis/agent/debug/debug_smolvla_gripper.py \
        --policy-path output/train/smolvla_agent_002_living_room/040000 \
        --dataset-root output/agent_datasets/record_data/002_living_room \
        --episode-index 0 \
        --frame-index 0 \
        --chunk-size 20 \
        --n-action-steps 10 \
        --actions-per-sample 10 \
        --samples 3 \
        --device cpu

使用 checkpoint 保存的训练配置（不覆盖 chunk size）：

    uv run python \
        examples/synthesis/agent/debug/debug_smolvla_gripper.py \
        --policy-path output/train/smolvla_agent_002_living_room/040000 \
        --dataset-root output/agent_datasets/record_data/002_living_room \
        --episode-index 0 \
        --frame-index 0 \
        --samples 3

完全离线运行时，可以显式指定已经下载的 SmolVLM snapshot：

    uv run python \
        examples/synthesis/agent/debug/debug_smolvla_gripper.py \
        --policy-path output/train/smolvla_agent_002_living_room/040000 \
        --dataset-root output/agent_datasets/record_data/002_living_room \
        --vlm-path /absolute/path/to/local/SmolVLM/snapshot \
        --local-files-only

参数说明：

- ``--episode-index`` 和 ``--frame-index`` 都是 episode 内的索引；
- ``--samples`` 会在同一个观测上用不同随机种子重新生成 action chunk；
- ``--actions-per-sample`` 控制打印 chunk 前多少条 action；
- ``--chunk-size``/``--n-action-steps`` 不传时使用 checkpoint 配置；
- ``--repo-id`` 默认从 dataset root 最后两级目录推断；
- ``--vlm-path`` 只在内存中覆盖 VLM/tokenizer 路径，不改 checkpoint 文件。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.eval.eval_common import PolicyBundle

DEFAULT_RENAME_MAP = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a SmolVLA checkpoint on an exact recorded Agent dataset frame "
            "and inspect its gripper action chunk."
        )
    )
    parser.add_argument(
        "--policy-path",
        type=Path,
        required=True,
        help="Checkpoint directory or its pretrained_model directory.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Local Agent LeRobot dataset root.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="LeRobot repo id. Defaults to <root-parent>/<root-name>.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="Episode index. Defaults to 0.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Frame index relative to the selected episode. Defaults to 0.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Policy device. Defaults to cpu.",
    )
    parser.add_argument(
        "--empty-cameras",
        type=int,
        default=1,
        help="SmolVLA empty camera count. Defaults to 1.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Optional chunk_size override. Omit to use the checkpoint value.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Optional n_action_steps override. Omit to use the checkpoint value.",
    )
    parser.add_argument(
        "--actions-per-sample",
        type=int,
        default=10,
        help="Number of queued actions to print for each prediction. Defaults to 10.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of predictions with different random seeds. Defaults to 3.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1000,
        help="Base PyTorch random seed. Defaults to 1000.",
    )
    parser.add_argument(
        "--vlm-path",
        type=Path,
        default=None,
        help="Optional local SmolVLM snapshot used by model and tokenizer.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Disallow Hugging Face downloads.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    return resolved.resolve()


def resolve_policy_path(path: str | Path) -> Path:
    resolved = resolve_repo_path(path)
    if (resolved / "config.json").is_file():
        return resolved
    pretrained_model = resolved / "pretrained_model"
    if (pretrained_model / "config.json").is_file():
        return pretrained_model
    raise FileNotFoundError(
        f"Checkpoint config.json not found in {resolved} or {pretrained_model}."
    )


def infer_repo_id(dataset_root: Path) -> str:
    if not dataset_root.name or dataset_root.parent == dataset_root:
        raise ValueError(f"Cannot infer repo id from dataset root: {dataset_root}")
    return f"{dataset_root.parent.name}/{dataset_root.name}"


def validate_args(args: argparse.Namespace) -> None:
    for name in ("episode_index", "frame_index"):
        if int(getattr(args, name)) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative.")
    for name in ("empty_cameras", "actions_per_sample", "samples"):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1.")
    if args.chunk_size is not None and args.chunk_size < 1:
        raise ValueError("--chunk-size must be at least 1.")
    if args.n_action_steps is not None and args.n_action_steps < 1:
        raise ValueError("--n-action-steps must be at least 1.")
    if (
        args.chunk_size is not None
        and args.n_action_steps is not None
        and args.n_action_steps > args.chunk_size
    ):
        raise ValueError("--n-action-steps must be <= --chunk-size.")


def load_dataset(repo_id: str, dataset_root: Path) -> Any:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(repo_id, root=dataset_root)


def episode_bounds(dataset: Any, episode_index: int) -> tuple[int, int]:
    episodes = dataset.meta.episodes
    try:
        start = int(episodes["dataset_from_index"][episode_index])
        end = int(episodes["dataset_to_index"][episode_index])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            f"Could not resolve dataset bounds for episode {episode_index}."
        ) from exc
    if end <= start:
        raise RuntimeError(f"Episode {episode_index} is empty: {start}..{end}.")
    return start, end


def load_policy_bundle(
    args: argparse.Namespace,
    policy_path: Path,
) -> PolicyBundle:
    if args.vlm_path is None:
        return PolicyBundle.load(
            policy_path=policy_path,
            device=args.device,
            rename_map=DEFAULT_RENAME_MAP,
            empty_cameras=args.empty_cameras,
            chunk_size=args.chunk_size,
            n_action_steps=args.n_action_steps,
            local_files_only=args.local_files_only,
        )

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import (
        get_policy_class,
        make_pre_post_processors,
    )

    vlm_path = resolve_repo_path(args.vlm_path)
    if not vlm_path.is_dir():
        raise FileNotFoundError(f"Local VLM path not found: {vlm_path}")

    cli_overrides = [f"--device={args.device}"]
    cli_overrides.append(f"--empty_cameras={args.empty_cameras}")
    if args.chunk_size is not None:
        cli_overrides.append(f"--chunk_size={args.chunk_size}")
    if args.n_action_steps is not None:
        cli_overrides.append(f"--n_action_steps={args.n_action_steps}")

    policy_cfg = PreTrainedConfig.from_pretrained(
        str(policy_path),
        local_files_only=True,
        cli_overrides=cli_overrides,
    )
    policy_cfg.vlm_model_name = str(vlm_path)
    policy_cls = get_policy_class(policy_cfg.type)
    device = torch.device(args.device)
    policy = policy_cls.from_pretrained(
        str(policy_path),
        config=policy_cfg,
        local_files_only=True,
    ).to(device)
    policy.eval()

    preprocess, postprocess = make_pre_post_processors(
        policy_cfg,
        str(policy_path),
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {
                "rename_map": DEFAULT_RENAME_MAP,
            },
            "tokenizer_processor": {
                "tokenizer_name": str(vlm_path),
            },
        },
    )
    return PolicyBundle(
        policy=policy,
        preprocess=preprocess,
        postprocess=postprocess,
        env_preprocessor=None,
        device=device,
    )


def frame_to_policy_observation(frame: dict[str, Any]) -> dict[str, Any]:
    required = (
        "observation.state",
        "observation.images.front",
        "observation.images.wrist",
    )
    missing = [key for key in required if key not in frame]
    if missing:
        raise KeyError(f"Dataset frame is missing: {', '.join(missing)}")
    return {
        "observation.state": frame["observation.state"],
        "observation.images.front": frame["observation.images.front"],
        "observation.images.wrist": frame["observation.images.wrist"],
        "task": str(frame.get("task") or ""),
    }


def action_array(frame: dict[str, Any]) -> np.ndarray:
    action = frame.get("action")
    if action is None:
        raise KeyError("Dataset frame does not contain action.")
    if hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    result = np.asarray(action, dtype=np.float64).reshape(-1)
    if result.size < 7:
        raise ValueError(f"Expected at least 7 action values, got {result.size}.")
    return result[:7]


def gripper_mode(value: float) -> str:
    return "open" if value > 0.0 else "close"


def print_dataset_reference(
    dataset: Any,
    *,
    global_index: int,
    episode_end: int,
    count: int,
) -> None:
    end = min(episode_end, global_index + count)
    actions = [action_array(dict(dataset[index])) for index in range(global_index, end)]
    print(
        "[debug_smolvla_gripper] dataset_gripper="
        + np.array2string(
            np.asarray([action[6] for action in actions]),
            precision=5,
            suppress_small=True,
        ),
        flush=True,
    )
    for offset, action in enumerate(actions):
        print(
            "[debug_smolvla_gripper][dataset] "
            f"offset={offset} mode={gripper_mode(float(action[6]))} "
            f"action={np.array2string(action, precision=5, suppress_small=True)}",
            flush=True,
        )


def predict_chunks(
    bundle: PolicyBundle,
    batch: dict[str, Any],
    *,
    samples: int,
    actions_per_sample: int,
    seed: int,
) -> None:
    for sample_index in range(samples):
        sample_seed = seed + sample_index
        torch.manual_seed(sample_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sample_seed)
        bundle.policy.reset()

        actions: list[np.ndarray] = []
        for _ in range(actions_per_sample):
            actions.append(bundle.infer(batch).action.copy())

        gripper = np.asarray([action[6] for action in actions])
        modes = [gripper_mode(float(value)) for value in gripper]
        print(
            "[debug_smolvla_gripper] "
            f"sample={sample_index} seed={sample_seed} "
            "predicted_gripper="
            + np.array2string(gripper, precision=5, suppress_small=True),
            flush=True,
        )
        print(
            f"[debug_smolvla_gripper] sample={sample_index} modes={modes}",
            flush=True,
        )
        for offset, action in enumerate(actions):
            print(
                "[debug_smolvla_gripper][prediction] "
                f"sample={sample_index} offset={offset} "
                f"mode={modes[offset]} "
                f"action={np.array2string(action, precision=5, suppress_small=True)}",
                flush=True,
            )


def main() -> None:
    args = parse_args()
    validate_args(args)

    dataset_root = resolve_repo_path(args.dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    repo_id = args.repo_id or infer_repo_id(dataset_root)
    policy_path = resolve_policy_path(args.policy_path)

    dataset = load_dataset(repo_id, dataset_root)
    episode_start, episode_end = episode_bounds(dataset, args.episode_index)
    global_index = episode_start + args.frame_index
    if global_index >= episode_end:
        raise IndexError(
            f"Frame {args.frame_index} is outside episode {args.episode_index}; "
            f"episode_length={episode_end - episode_start}."
        )

    frame = dict(dataset[global_index])
    label = action_array(frame)
    state = frame["observation.state"]
    if hasattr(state, "detach"):
        state = state.detach().cpu().numpy()
    state_np = np.asarray(state, dtype=np.float64).reshape(-1)
    print(f"[debug_smolvla_gripper] policy={policy_path}", flush=True)
    print(
        f"[debug_smolvla_gripper] dataset={dataset_root} repo_id={repo_id}",
        flush=True,
    )
    print(
        "[debug_smolvla_gripper] "
        f"episode={args.episode_index} frame={args.frame_index} "
        f"global_index={global_index} task={frame.get('task')!r}",
        flush=True,
    )
    print(
        "[debug_smolvla_gripper] state="
        + np.array2string(state_np, precision=5, suppress_small=True),
        flush=True,
    )
    print(
        "[debug_smolvla_gripper] label="
        f"{np.array2string(label, precision=5, suppress_small=True)} "
        f"mode={gripper_mode(float(label[6]))}",
        flush=True,
    )
    print_dataset_reference(
        dataset,
        global_index=global_index,
        episode_end=episode_end,
        count=args.actions_per_sample,
    )

    bundle = load_policy_bundle(args, policy_path)
    observation = frame_to_policy_observation(frame)
    batch = bundle.preprocess(observation)
    predict_chunks(
        bundle,
        batch,
        samples=args.samples,
        actions_per_sample=args.actions_per_sample,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
