#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${ROOT}"

echo "[1/11] Dependency integrity"
"${PYTHON_BIN}" scripts/preflight_dependency_lock.py --project-root "${ROOT}"
"${PYTHON_BIN}" -m pip check
"${PYTHON_BIN}" scripts/verify_dependency_lock.py --project-root "${ROOT}" \
  --profile runtime --profile models --profile dev --profile reporting
"${PYTHON_BIN}" scripts/check_runtime_dependencies.py
"${PYTHON_BIN}" scripts/check_java_runtime.py --jar "${ROOT}/utils/ENRE-java/enre_java.jar"

echo "[2/11] Compile"
"${PYTHON_BIN}" -m compileall -q src/archgen scripts tests

echo "[3/11] Ruff"
if ! "${PYTHON_BIN}" -m ruff --version >/dev/null 2>&1; then
  echo "Ruff is required. Install development dependencies with:" >&2
  echo "  ${PYTHON_BIN} -m pip install -e '.[dev]'" >&2
  exit 2
fi
"${PYTHON_BIN}" -m ruff check src/archgen tests scripts/*.py

echo "[4/11] mypy"
if ! "${PYTHON_BIN}" -m mypy --version >/dev/null 2>&1; then
  echo "mypy is required. Install development dependencies with:" >&2
  echo "  ${PYTHON_BIN} -m pip install -e '.[dev]'" >&2
  exit 2
fi
"${PYTHON_BIN}" -m mypy src/archgen scripts/*.py

echo "[5/11] Unit tests"
"${PYTHON_BIN}" -m pytest -q tests/unit -m "not integration and not regression and not leakage"

echo "[6/11] Integration tests"
"${PYTHON_BIN}" -m pytest -q tests -m integration

echo "[7/11] Regression tests"
"${PYTHON_BIN}" -m pytest -q tests -m regression

echo "[8/11] Leakage tests"
"${PYTHON_BIN}" -m pytest -q tests -m leakage

echo "[9/11] Secret and publication privacy scans"
"${PYTHON_BIN}" scripts/scan_secrets.py --root "${ROOT}"
"${PYTHON_BIN}" scripts/check_publication_privacy.py --root "${ROOT}"

echo "[10/11] Python no-API smoke"
"${PYTHON_BIN}" -m archgen --project-root "${ROOT}" run \
  --config "${ROOT}/configs/smoke/python_smoke.yaml" \
  --task-ids project_cc_python/1590 \
  --workers 1 \
  --output-dir "${ROOT}/runs" \
  --no-api

echo "[11/11] Java no-API smoke"
"${PYTHON_BIN}" -m archgen --project-root "${ROOT}" run \
  --config "${ROOT}/configs/smoke/java_smoke.yaml" \
  --task-ids project_cc_java/102 \
  --workers 1 \
  --output-dir "${ROOT}/runs" \
  --no-api
