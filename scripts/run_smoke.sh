#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "[smoke 1/2] Python: project_cc_python/1590 (mock/cache-only)"
"${PYTHON_BIN}" -m archgen --project-root "${ROOT}" run \
  --config "${ROOT}/configs/smoke/python_smoke.yaml" \
  --task-ids project_cc_python/1590 \
  --workers 1 \
  --output-dir "${ROOT}/runs" \
  --no-api

echo "[smoke 2/2] Java: project_cc_java/102 (mock/cache-only)"
"${PYTHON_BIN}" -m archgen --project-root "${ROOT}" run \
  --config "${ROOT}/configs/smoke/java_smoke.yaml" \
  --task-ids project_cc_java/102 \
  --workers 1 \
  --output-dir "${ROOT}/runs" \
  --no-api
