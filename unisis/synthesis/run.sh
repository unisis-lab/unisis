#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GENERATED_ROOT_DEFAULT="${SCRIPT_DIR}/generated"
GENERATED_ROOT="${GENERATED_ROOT:-${GENERATED_ROOT_DEFAULT}}"

resolve_latest_module_path() {
  local generated_root="$1"
  local latest_dir
  local latest_code

  if [[ ! -d "${generated_root}" ]]; then
    echo "Generated root does not exist: ${generated_root}" >&2
    return 1
  fi

  latest_dir="$(
    find "${generated_root}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1
  )"

  if [[ -z "${latest_dir}" ]]; then
    echo "No timestamped generation directories found under: ${generated_root}" >&2
    return 1
  fi

  latest_code="$(
    find "${latest_dir}/code" -mindepth 1 -maxdepth 1 -type f -name '*.py' | sort | head -n 1
  )"

  if [[ -z "${latest_code}" ]]; then
    echo "No generated Python files found under: ${latest_dir}/code" >&2
    return 1
  fi

  printf '%s\n' "${latest_code}"
}

MODULE_PATH="${MODULE_PATH:-}"
if [[ -z "${MODULE_PATH}" ]]; then
  MODULE_PATH="$(resolve_latest_module_path "${GENERATED_ROOT}")"
fi

cd "${REPO_ROOT}"
python -m unisis.synthesis.run --module-path "${MODULE_PATH}" "$@"
