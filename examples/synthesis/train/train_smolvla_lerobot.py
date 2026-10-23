#!/usr/bin/env python
"""
Train SmolVLA on a LeRobot LIBERO-style dataset with an explicit PyTorch loop.

The defaults mirror the current lerobot-train command used for LIBERO finetuning,
but this script keeps the data loading, preprocessing, loss, optimizer, and
checkpoint steps visible for local modification.

Run with the model-specific dependencies:
    uv run --extra train --with 'lerobot[smolvla]>=0.6.1' python \
        examples/synthesis/train/train_smolvla_lerobot.py [options]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

DEFAULT_DATASET_REPO_ID = "lerobot/libero"
DEFAULT_POLICY_PATH = "lerobot/smolvla_base"
DEFAULT_RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
DEFAULT_OUTPUT_DIR = Path("./outputs/train/smolvla_libero_batch64_10k")
DEFAULT_JOB_NAME = "smolvla_libero_batch64"

logger = logging.getLogger("train_smolvla_lerobot")


def parse_int_list(raw: str | None) -> list[int] | None:
    if raw is None or raw.strip() == "":
        return None
    values: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 0:
            raise argparse.ArgumentTypeError("episode indices must be non-negative")
        values.append(value)
    return values or None


def parse_rename_map(raw: str) -> dict[str, str]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f"rename map must be valid JSON: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("rename map must be a JSON object")
    parsed: dict[str, str] = {}
    for key, target in value.items():
        if not isinstance(key, str) or not isinstance(target, str):
            raise argparse.ArgumentTypeError(
                "rename map keys and values must be strings"
            )
        parsed[key] = target
    return parsed


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def positive_int_or_none(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train SmolVLA on a LeRobot LIBERO-style dataset."
    )

    parser.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional local LeRobot dataset root. If omitted, LeRobot uses its cache.",
    )
    parser.add_argument("--dataset-revision", default=None)
    parser.add_argument(
        "--episodes",
        type=parse_int_list,
        default=None,
        help="Comma-separated episode indices, e.g. 0,1,2. Defaults to all episodes.",
    )
    parser.add_argument(
        "--use-imagenet-stats",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to override camera stats with ImageNet stats.",
    )
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--video-backend", default=None)
    parser.add_argument("--tolerance-s", type=float, default=1e-4)

    parser.add_argument("--policy-path", default=DEFAULT_POLICY_PATH)
    parser.add_argument("--policy-repo-id", default=None)
    parser.add_argument(
        "--policy-push-to-hub",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--empty-cameras", type=int, default=1)
    parser.add_argument(
        "--train-expert-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="SmolVLA default: freeze the VLM and train the action expert/projections.",
    )
    parser.add_argument(
        "--freeze-vision-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--train-state-proj",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--rename-map",
        type=parse_rename_map,
        default=json.dumps(DEFAULT_RENAME_MAP),
        help="JSON map applied by LeRobot's RenameObservationsProcessorStep.",
    )

    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--job-name", default=DEFAULT_JOB_NAME)
    parser.add_argument("--steps", type=positive_int_or_none, default=None)
    parser.add_argument("--epochs", type=positive_int_or_none, default=None)
    parser.add_argument("--batch-size", type=positive_int_or_none, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--log-freq", type=int, default=200)
    parser.add_argument("--save-freq", type=int, default=20_000)
    parser.add_argument(
        "--save-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--allow-existing-output-dir",
        action="store_true",
        help="Allow writing checkpoints into an existing output directory.",
    )

    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use local Hugging Face/LeRobot cache only; do not download model or dataset files.",
    )
    parser.add_argument(
        "--inspect-batch",
        action="store_true",
        help="Print raw/preprocessed batch keys, shapes, and run one forward loss.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Exit after --inspect-batch. Requires --inspect-batch.",
    )
    parser.add_argument(
        "--print-config-only",
        action="store_true",
        help="Print parsed config and exit without importing LeRobot dataset/model code.",
    )

    return parser


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if isinstance(args.rename_map, str):
        args.rename_map = parse_rename_map(args.rename_map)
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")
    if args.empty_cameras < 0:
        raise ValueError("--empty-cameras must be >= 0")
    if args.inspect_only and not args.inspect_batch:
        raise ValueError("--inspect-only requires --inspect-batch")
    if args.steps is None and args.epochs is None:
        args.steps = 100_000
    return args


def config_summary(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "dataset": {
            "repo_id": args.dataset_repo_id,
            "root": args.dataset_root,
            "revision": args.dataset_revision,
            "episodes": args.episodes,
            "use_imagenet_stats": args.use_imagenet_stats,
            "streaming": args.streaming,
            "video_backend": args.video_backend,
        },
        "policy": {
            "path": args.policy_path,
            "device": args.device,
            "empty_cameras": args.empty_cameras,
            "train_expert_only": args.train_expert_only,
            "freeze_vision_encoder": args.freeze_vision_encoder,
            "train_state_proj": args.train_state_proj,
            "push_to_hub": args.policy_push_to_hub,
            "repo_id": args.policy_repo_id,
        },
        "preprocessing": {
            "rename_map": args.rename_map,
            "tolerance_s": args.tolerance_s,
        },
        "training": {
            "output_dir": args.output_dir,
            "job_name": args.job_name,
            "steps": args.steps,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "seed": args.seed,
            "log_freq": args.log_freq,
            "save_freq": args.save_freq,
            "save_checkpoint": args.save_checkpoint,
            "local_files_only": args.local_files_only,
        },
    }


def print_config_only(args: argparse.Namespace) -> None:
    print(json.dumps(config_summary(args), indent=2, default=json_default))


def set_hub_offline_if_needed(local_files_only: bool) -> None:
    if not local_files_only:
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def load_policy_config(args: argparse.Namespace):
    from lerobot.configs.policies import PreTrainedConfig

    cli_overrides = [
        f"--device={args.device}",
        f"--empty_cameras={args.empty_cameras}",
        f"--train_expert_only={str(args.train_expert_only).lower()}",
        f"--freeze_vision_encoder={str(args.freeze_vision_encoder).lower()}",
        f"--train_state_proj={str(args.train_state_proj).lower()}",
        f"--push_to_hub={str(args.policy_push_to_hub).lower()}",
    ]
    if args.policy_repo_id:
        cli_overrides.append(f"--repo_id={args.policy_repo_id}")

    policy_cfg = PreTrainedConfig.from_pretrained(
        args.policy_path,
        local_files_only=args.local_files_only,
        cli_overrides=cli_overrides,
    )
    policy_cfg.pretrained_path = Path(args.policy_path)
    policy_cfg.push_to_hub = args.policy_push_to_hub
    if args.policy_repo_id:
        policy_cfg.repo_id = args.policy_repo_id
    return policy_cfg


def make_train_config(args: argparse.Namespace, policy_cfg, steps: int):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig

    dataset_cfg = DatasetConfig(
        repo_id=args.dataset_repo_id,
        root=str(args.dataset_root) if args.dataset_root is not None else None,
        episodes=args.episodes,
        revision=args.dataset_revision,
        use_imagenet_stats=args.use_imagenet_stats,
        video_backend=args.video_backend,
        streaming=args.streaming,
    )
    cfg = TrainPipelineConfig(
        dataset=dataset_cfg,
        policy=policy_cfg,
        output_dir=args.output_dir,
        job_name=args.job_name,
        seed=args.seed,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        steps=steps,
        log_freq=args.log_freq,
        tolerance_s=args.tolerance_s,
        save_checkpoint=args.save_checkpoint,
        save_freq=args.save_freq,
        eval_freq=0,
    )
    cfg.rename_map = dict(args.rename_map)
    cfg.optimizer = policy_cfg.get_optimizer_preset()
    cfg.scheduler = policy_cfg.get_scheduler_preset()
    return cfg


def make_policy_with_local_mode(
    policy_cfg, ds_meta, rename_map: dict[str, str], local_files_only: bool
):
    if not local_files_only:
        from lerobot.policies.factory import make_policy

        return make_policy(cfg=policy_cfg, ds_meta=ds_meta, rename_map=rename_map)

    import torch
    from lerobot.configs.types import FeatureType
    from lerobot.policies.factory import get_policy_class
    from lerobot.policies.utils import validate_visual_features_consistency
    from lerobot.utils.feature_utils import dataset_to_policy_features

    features = dataset_to_policy_features(ds_meta.features)
    policy_cfg.output_features = {
        key: feature
        for key, feature in features.items()
        if feature.type is FeatureType.ACTION
    }
    if not policy_cfg.input_features:
        policy_cfg.input_features = {
            key: feature
            for key, feature in features.items()
            if key not in policy_cfg.output_features
        }

    policy_cls = get_policy_class(policy_cfg.type)
    policy = policy_cls.from_pretrained(
        policy_cfg.pretrained_path,
        config=policy_cfg,
        local_files_only=True,
    )
    policy.to(policy_cfg.device)
    if not rename_map:
        validate_visual_features_consistency(policy_cfg, features)
    assert isinstance(policy, torch.nn.Module)
    return policy


def make_processors(
    policy_cfg, dataset, device, rename_map: dict[str, str], local_files_only: bool
):
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import (
        batch_to_transition,
        policy_action_to_transition,
        transition_to_batch,
        transition_to_policy_action,
    )
    from lerobot.utils.constants import (
        POLICY_POSTPROCESSOR_DEFAULT_NAME,
        POLICY_PREPROCESSOR_DEFAULT_NAME,
    )

    pretrained_path = policy_cfg.pretrained_path
    if pretrained_path is None:
        from lerobot.policies.factory import make_pre_post_processors

        return make_pre_post_processors(
            policy_cfg=policy_cfg,
            dataset_stats=dataset.meta.stats,
        )

    device_name = str(device)
    preprocessor_overrides = {
        "device_processor": {"device": device_name},
        "normalizer_processor": {
            "stats": dataset.meta.stats,
            "features": {**policy_cfg.input_features, **policy_cfg.output_features},
            "norm_map": policy_cfg.normalization_mapping,
        },
        "rename_observations_processor": {"rename_map": rename_map},
    }
    postprocessor_overrides = {
        "unnormalizer_processor": {
            "stats": dataset.meta.stats,
            "features": policy_cfg.output_features,
            "norm_map": policy_cfg.normalization_mapping,
        },
    }

    preprocessor = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=pretrained_path,
        config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
        overrides=preprocessor_overrides,
        local_files_only=local_files_only,
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=pretrained_path,
        config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
        overrides=postprocessor_overrides,
        local_files_only=local_files_only,
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    return preprocessor, postprocessor


def summarize_value(value: Any) -> str:
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        device = getattr(value, "device", None)
        device_text = f", device={device}" if device is not None else ""
        return f"shape={tuple(value.shape)}, dtype={value.dtype}{device_text}"
    if isinstance(value, list):
        preview = value[:2]
        return f"list(len={len(value)}, preview={preview!r})"
    return f"{type(value).__name__}: {value!r}"


def summarize_batch(batch: dict[str, Any], title: str) -> None:
    logger.info("%s", title)
    for key in sorted(batch):
        logger.info("  %s: %s", key, summarize_value(batch[key]))


def log_dataset_summary(dataset) -> None:
    logger.info("Dataset: %s", dataset.repo_id)
    logger.info("Dataset root: %s", dataset.root)
    logger.info(
        "Frames: %s, episodes: %s, fps: %s",
        dataset.num_frames,
        dataset.num_episodes,
        dataset.fps,
    )
    logger.info("Feature keys: %s", sorted(dataset.meta.features))
    logger.info("Camera keys: %s", getattr(dataset.meta, "camera_keys", []))
    logger.info("Video keys: %s", getattr(dataset.meta, "video_keys", []))
    logger.info("Stats keys: %s", sorted(dataset.meta.stats))


def log_parameter_summary(policy) -> None:
    groups = {
        "vlm": [".vlm.", "vlm_with_expert.vlm"],
        "vision": ["vision_model"],
        "expert": ["lm_expert"],
        "state_proj": ["state_proj"],
        "action_proj": ["action_in_proj", "action_out_proj", "action_time_mlp"],
    }
    total = sum(parameter.numel() for parameter in policy.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in policy.parameters()
        if parameter.requires_grad
    )
    logger.info("Parameters: trainable=%s / total=%s", trainable, total)

    named = list(policy.named_parameters())
    for group_name, needles in groups.items():
        group_total = 0
        group_trainable = 0
        for name, parameter in named:
            if any(needle in name for needle in needles):
                group_total += parameter.numel()
                if parameter.requires_grad:
                    group_trainable += parameter.numel()
        if group_total:
            logger.info(
                "  %s: trainable=%s / total=%s",
                group_name,
                group_trainable,
                group_total,
            )


def resolve_total_steps(args: argparse.Namespace, dataloader_len: int) -> int:
    if dataloader_len <= 0:
        raise ValueError("dataloader is empty")
    epoch_steps = args.epochs * dataloader_len if args.epochs is not None else None
    if args.steps is None:
        if epoch_steps is None:
            raise ValueError("either steps or epochs must be set")
        return epoch_steps
    if epoch_steps is None:
        return args.steps
    return min(args.steps, epoch_steps)


def output_dir_guard(args: argparse.Namespace) -> None:
    if args.print_config_only or args.inspect_only:
        return
    if args.output_dir.exists() and not args.allow_existing_output_dir:
        raise FileExistsError(
            f"Output directory already exists: {args.output_dir}. "
            "Pass --allow-existing-output-dir or choose another --output-dir."
        )


def train(args: argparse.Namespace) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_hub_offline_if_needed(args.local_files_only)

    import torch
    from lerobot.common.train_utils import (
        get_step_checkpoint_dir,
        save_checkpoint,
        update_last_checkpoint,
    )
    from lerobot.datasets.factory import make_dataset
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.optim.factory import make_optimizer_and_scheduler
    from lerobot.utils.random_utils import set_seed

    output_dir_guard(args)

    policy_cfg = load_policy_config(args)
    cfg = make_train_config(args, policy_cfg, steps=args.steps or 1)

    if cfg.seed is not None:
        set_seed(cfg.seed)

    logger.info("Creating dataset")
    dataset = make_dataset(cfg)
    log_dataset_summary(dataset)

    logger.info("Creating policy")
    policy = make_policy_with_local_mode(
        policy_cfg=policy_cfg,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
        local_files_only=args.local_files_only,
    )
    device = torch.device(policy_cfg.device)
    log_parameter_summary(policy)

    logger.info("Creating processors")
    preprocessor, postprocessor = make_processors(
        policy_cfg=policy_cfg,
        dataset=dataset,
        device=device,
        rename_map=cfg.rename_map,
        local_files_only=args.local_files_only,
    )

    if hasattr(policy_cfg, "drop_n_last_frames"):
        shuffle = False
        sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=dataset.episodes,
            drop_n_last_frames=policy_cfg.drop_n_last_frames,
            shuffle=True,
        )
    else:
        shuffle = True
        sampler = None

    dataloader_kwargs = {
        "dataset": dataset,
        "num_workers": args.num_workers,
        "batch_size": args.batch_size,
        "shuffle": shuffle and not cfg.dataset.streaming,
        "sampler": sampler,
        "pin_memory": device.type == "cuda",
        "drop_last": False,
    }
    if args.num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = 2
    dataloader = torch.utils.data.DataLoader(**dataloader_kwargs)

    total_steps = resolve_total_steps(args, len(dataloader))
    cfg.steps = total_steps
    logger.info("Training steps: %s", total_steps)
    logger.info("Batch size: %s", args.batch_size)
    logger.info("Dataloader batches per epoch: %s", len(dataloader))

    first_batch = None
    if args.inspect_batch:
        first_batch = next(iter(dataloader))
        summarize_batch(first_batch, "Raw dataloader batch")
        processed = preprocessor(first_batch)
        summarize_batch(processed, "Preprocessed policy batch")
        with torch.no_grad():
            loss, output_dict = policy.forward(processed)
        logger.info("Inspect forward loss: %.6f", float(loss.item()))
        if output_dict:
            logger.info("Inspect forward output: %s", output_dict)
        if args.inspect_only:
            logger.info("Inspect-only requested; exiting before training.")
            return

    logger.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    optimizer.zero_grad(set_to_none=True)
    policy.train()

    start_time = time.perf_counter()
    step = 0
    epoch = 0
    done = False

    while not done:
        epoch += 1
        for raw_batch in dataloader:
            batch_start = time.perf_counter()
            batch = preprocessor(raw_batch)
            dataloading_s = time.perf_counter() - batch_start

            update_start = time.perf_counter()
            policy.train()
            loss, output_dict = policy.forward(batch)
            loss.backward()
            grad_clip_norm = (
                cfg.optimizer.grad_clip_norm if cfg.optimizer is not None else 0.0
            )
            max_grad_norm = grad_clip_norm if grad_clip_norm > 0 else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(),
                max_grad_norm,
                error_if_nonfinite=False,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if lr_scheduler is not None:
                lr_scheduler.step()
            if hasattr(policy, "update"):
                policy.update()
            update_s = time.perf_counter() - update_start

            step += 1
            if args.log_freq > 0 and (step % args.log_freq == 0 or step == 1):
                output_text = ""
                if output_dict:
                    compact = {
                        key: float(value) if isinstance(value, (int, float)) else value
                        for key, value in output_dict.items()
                    }
                    output_text = f", output={compact}"
                logger.info(
                    "step=%s/%s epoch=%s loss=%.6f grad_norm=%.6f lr=%.3e data_s=%.3f update_s=%.3f%s",
                    step,
                    total_steps,
                    epoch,
                    float(loss.item()),
                    float(
                        grad_norm.item() if hasattr(grad_norm, "item") else grad_norm
                    ),
                    optimizer.param_groups[0]["lr"],
                    dataloading_s,
                    update_s,
                    output_text,
                )

            should_save = cfg.save_checkpoint and (
                step == total_steps
                or (args.save_freq > 0 and step % args.save_freq == 0)
            )
            if should_save:
                checkpoint_dir = get_step_checkpoint_dir(
                    args.output_dir, total_steps, step
                )
                logger.info("Saving checkpoint: %s", checkpoint_dir)
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    cfg=cfg,
                    policy=policy,
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                update_last_checkpoint(checkpoint_dir)

            if step >= total_steps:
                done = True
                break

        if args.epochs is not None and epoch >= args.epochs:
            done = True

    elapsed = time.perf_counter() - start_time
    logger.info(
        "Finished training: steps=%s epochs=%s elapsed_s=%.1f", step, epoch, elapsed
    )

    if args.policy_push_to_hub:
        if not policy_cfg.repo_id:
            raise ValueError(
                "--policy-repo-id is required when --policy-push-to-hub=true"
            )
        logger.info("Pushing model and processors to Hub repo: %s", policy_cfg.repo_id)
        policy.push_model_to_hub(cfg)
        preprocessor.push_to_hub(policy_cfg.repo_id)
        postprocessor.push_to_hub(policy_cfg.repo_id)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = normalize_args(parser.parse_args())

    if args.print_config_only:
        print_config_only(args)
        return 0

    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
