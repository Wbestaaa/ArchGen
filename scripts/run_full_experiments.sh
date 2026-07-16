#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${CONFIRM_FULL_EXPERIMENT:-}" != "YES" ]]; then
  echo "Refusing to run: set CONFIRM_FULL_EXPERIMENT=YES after completing the reproducibility checklist." >&2
  exit 2
fi

if [[ -z "${MAX_COST_USD:-}" ]]; then
  echo "Refusing to run: set MAX_COST_USD to a positive per-language hard limit." >&2
  exit 2
fi
if ! "${PYTHON_BIN}" -c 'import math, os, sys; value=float(os.environ["MAX_COST_USD"]); sys.exit(0 if math.isfinite(value) and value > 0 else 1)'; then
  echo "Refusing to run: MAX_COST_USD must be a finite number greater than zero." >&2
  exit 2
fi

if [[ ! -f "${ROOT}/.env" && -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "Refusing to run: DEEPSEEK_API_KEY is not set (the local .env may contain this key only)." >&2
  exit 2
fi

LANGUAGE="${1:-}"
case "${LANGUAGE}" in
  python)
    if [[ -z "${HCP_EMBEDDING_API_KEY:-}" ]]; then
      echo "Refusing Python upstream HCP run: export the separately approved HCP_EMBEDDING_API_KEY." >&2
      exit 2
    fi
    CONFIG="${ROOT}/configs/full/crosscodeeval_python.yaml"
    if ! "${PYTHON_BIN}" -c 'import math, pathlib, sys, yaml; raw=yaml.safe_load(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")); methods=[item for item in raw.get("methods", []) if item.get("name") in {"hcp", "hcp_archgen"}]; prices=[item.get("options", {}).get("cost_per_million_tokens") for item in methods]; sys.exit(0 if len(prices) == 2 and all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) > 0 for value in prices) else 1)' "${CONFIG}"; then
      echo "Refusing Python upstream HCP run: confirm pricing and set positive cost_per_million_tokens for hcp and hcp_archgen in the full config." >&2
      exit 2
    fi
    ;;
  java)
    CONFIG="${ROOT}/configs/full/crosscodeeval_java.yaml"
    ;;
  *)
    echo "Usage: MAX_COST_USD=<positive> CONFIRM_FULL_EXPERIMENT=YES $0 {python|java}" >&2
    exit 2
    ;;
esac

COMMAND=(
  "${PYTHON_BIN}" -m archgen --project-root "${ROOT}" run
  --config "${CONFIG}"
  --max-cost "${MAX_COST_USD}"
  --output-dir "${ROOT}/runs"
)
if [[ -f "${ROOT}/.env" ]]; then
  exec "${PYTHON_BIN}" "${ROOT}/scripts/exec_with_deepseek_env.py" \
    --env-file "${ROOT}/.env" -- "${COMMAND[@]}"
fi
exec "${COMMAND[@]}"
