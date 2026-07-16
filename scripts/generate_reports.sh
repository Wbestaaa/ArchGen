#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if (( $# < 2 )); then
  echo "Usage: $0 <new-output-dir> <run-dir-or-manifest> [run-dir-or-manifest ...]" >&2
  exit 2
fi

OUTPUT_DIR="$1"
shift
ARGS=(--project-root "${ROOT}" report --output-dir "${OUTPUT_DIR}" --runs "$@")
if [[ "${PLOTS:-0}" == "1" ]]; then
  ARGS+=(--plots)
fi

"${PYTHON_BIN}" -m archgen "${ARGS[@]}"
