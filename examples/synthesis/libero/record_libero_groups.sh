#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

EPISODES="${EPISODES:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-output/libero_datasets}"
REPO_NAMESPACE="${REPO_NAMESPACE:-record_data}"
REPO_ID="${REPO_ID:-${REPO_NAMESPACE}/libero}"

LIBERO_GROUPS=(
  "libero_object"
  "libero_spatial"
  "libero_goal"
  "libero_10"
)

cd "${REPO_ROOT}"

for group in "${LIBERO_GROUPS[@]}"; do
  while IFS= read -r task_script; do
    [[ -n "${task_script}" ]] || continue
    echo "[record_libero_groups] Recording ${task_script}"
    record_args=(
      "${task_script}"
      --episodes "${EPISODES}"
      --output-dir "${OUTPUT_DIR}"
      --repo-id "${REPO_ID}"
    )
    if [[ -d "${OUTPUT_DIR}/${REPO_ID}/meta" ]]; then
      record_args+=(--resume)
    fi
    uv run python "examples/synthesis/libero/record_libero_dataset.py" \
      "${record_args[@]}" \
      "$@"
  done < <(find "examples/synthesis/libero/${group}" -maxdepth 1 -type f -name "*.yaml.py" | sort)
done
