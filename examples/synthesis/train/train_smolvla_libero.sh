#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-64}"
STEPS="${STEPS-100000}"
EPOCHS="${EPOCHS-}"
NUM_WORKERS="${NUM_WORKERS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/train/smolvla_libero_batch64_10k}"
DATASET_REPO_ID="${DATASET_REPO_ID:-lerobot/libero}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"
JOB_NAME="${JOB_NAME:-smolvla_libero_batch64}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

CMD=(
  uv run --extra train --with "lerobot[smolvla]>=0.6.1" python examples/synthesis/train/train_smolvla_lerobot.py
  --dataset-repo-id "${DATASET_REPO_ID}"
  --policy-path "${POLICY_PATH}"
  --device "${DEVICE}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --output-dir "${OUTPUT_DIR}"
  --job-name "${JOB_NAME}"
)

if [[ -n "${STEPS}" ]]; then
  CMD+=(--steps "${STEPS}")
fi

if [[ -n "${EPOCHS}" ]]; then
  CMD+=(--epochs "${EPOCHS}")
fi

if [[ "${LOCAL_FILES_ONLY}" == "1" || "${LOCAL_FILES_ONLY}" == "true" ]]; then
  CMD+=(--local-files-only)
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a EXTRA_ARGS_ARRAY <<< "${EXTRA_ARGS}"
  CMD+=("${EXTRA_ARGS_ARRAY[@]}")
fi

CMD+=("$@")

cd "${ROOT_DIR}"
printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n'
exec "${CMD[@]}"
