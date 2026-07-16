#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ROOT}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Refusing to run: bootstrap ${ROOT}/.venv first." >&2
  exit 2
fi

LANGUAGE="${1:-}"
MODE="${2:-}"
case "${LANGUAGE}" in
  python)
    CONFIG="${ROOT}/configs/pilot/python_5.yaml"
    TASK_IDS=(
      project_cc_python/7530
      project_cc_python/7547
      project_cc_python/7510
      project_cc_python/7561
      project_cc_python/7603
    )
    ;;
  java)
    CONFIG="${ROOT}/configs/pilot/java_5.yaml"
    TASK_IDS=(
      project_cc_java/4292
      project_cc_java/4285
      project_cc_java/4324
      project_cc_java/4278
      project_cc_java/4276
    )
    ;;
  *)
    echo "Usage: $0 {python|java} [--dry-run]" >&2
    exit 2
    ;;
esac

if [[ -n "${MODE}" && "${MODE}" != "--dry-run" ]]; then
  echo "Usage: $0 {python|java} [--dry-run]" >&2
  exit 2
fi

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
COMMAND=(
  "${PYTHON_BIN}" -m archgen --project-root "${ROOT}" run
  --config "${CONFIG}"
  --task-ids "${TASK_IDS[@]}"
  --output-dir "${ROOT}/runs"
)

if [[ "${MODE}" == "--dry-run" ]]; then
  exec "${COMMAND[@]}" --dry-run --no-api --max-cost 0
fi

if [[ "${CONFIRM_PILOT_EXPERIMENT:-}" != "YES" ]]; then
  echo "Refusing paid pilot: set CONFIRM_PILOT_EXPERIMENT=YES after approving the dry-run." >&2
  exit 2
fi
if [[ -z "${MAX_COST_USD:-}" ]]; then
  echo "Refusing paid pilot: set a positive per-language MAX_COST_USD hard limit." >&2
  exit 2
fi
if ! "${PYTHON_BIN}" -c 'import math, os, sys; value=float(os.environ["MAX_COST_USD"]); sys.exit(0 if math.isfinite(value) and value > 0 else 1)'; then
  echo "Refusing paid pilot: MAX_COST_USD must be finite and greater than zero." >&2
  exit 2
fi

if [[ -f "${ROOT}/.env" ]]; then
  exec "${PYTHON_BIN}" "${ROOT}/scripts/exec_with_deepseek_env.py" \
    --env-file "${ROOT}/.env" -- "${COMMAND[@]}" --max-cost "${MAX_COST_USD}"
fi
exec "${COMMAND[@]}" --max-cost "${MAX_COST_USD}"
