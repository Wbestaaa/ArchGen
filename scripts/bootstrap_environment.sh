#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${ARCHGEN_VENV:-${ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
PACKAGE_INDEX="${ARCHGEN_PIP_INDEX_URL:-https://pypi.org/simple}"
IMPORT_ENV=""
VERIFY_ONLY=0
MANAGED_ENV_VERIFIED=0

usage() {
  cat <<'EOF'
Usage: scripts/bootstrap_environment.sh [options]

Options:
  --import-deepseek-env PATH  Import only DEEPSEEK_API_KEY from an old local .env.
  --verify-only               Perform no installation or download.
  -h, --help                  Show this help.

This script never calls a paid model API and never prints a secret value.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --import-deepseek-env)
      [[ $# -ge 2 ]] || { echo "--import-deepseek-env requires a path" >&2; exit 2; }
      IMPORT_ENV="$2"
      shift 2
      ;;
    --verify-only)
      VERIFY_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ${VERIFY_ONLY} -eq 1 && -n "${IMPORT_ENV}" ]]; then
  echo "--verify-only cannot be combined with --import-deepseek-env" >&2
  exit 2
fi

clean_env() {
  env \
    -u DEEPSEEK_API_KEY \
    -u HCP_EMBEDDING_API_KEY \
    -u OPENAI_API_KEY \
    -u ARK_API_KEY \
    -u ARK_BASE_URL \
    -u ARK_MODEL_ENDPOINT \
    -u HF_TOKEN \
    -u HUGGING_FACE_HUB_TOKEN \
    "$@"
}

cd "${ROOT}"

if [[ ${VERIFY_ONLY} -eq 1 ]]; then
  export PYTHONDONTWRITEBYTECODE=1
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_HUB_DISABLE_TELEMETRY=1
  export GIT_NO_LAZY_FETCH=1
fi

validate_venv() {
  "${VENV}/bin/python" - "${VENV}" <<'PY'
import site
import sys
from pathlib import Path

expected = Path(sys.argv[1]).resolve(strict=True)
if Path(sys.prefix).resolve() != expected:
    raise SystemExit("virtual environment sys.prefix does not match ARCHGEN_VENV")
if Path(sys.base_prefix).resolve() == expected:
    raise SystemExit("ARCHGEN_VENV points to a base/system interpreter")
if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
    raise SystemExit("ArchGen requires an isolated CPython 3.12 virtual environment")
configuration = expected / "pyvenv.cfg"
if not configuration.is_file() or configuration.is_symlink():
    raise SystemExit("ARCHGEN_VENV has no regular pyvenv.cfg")
settings = {}
for line in configuration.read_text(encoding="utf-8").splitlines():
    key, separator, value = line.partition("=")
    if separator:
        settings[key.strip().lower()] = value.strip().lower()
if settings.get("include-system-site-packages") != "false":
    raise SystemExit("ARCHGEN_VENV must disable system site-packages")
if site.ENABLE_USER_SITE:
    raise SystemExit("ARCHGEN_VENV unexpectedly enables the user site-packages directory")
PY
}

dependency_environment_ready() {
  "${VENV}/bin/python" - "${ROOT}" >/dev/null 2>&1 <<'PY' && \
    "${VENV}/bin/python" -m pip check >/dev/null 2>&1 && \
    PYTHONPATH="${ROOT}/src" "${VENV}/bin/python" "${ROOT}/scripts/verify_dependency_lock.py" \
      --project-root "${ROOT}" --profile runtime --profile models --profile dev --profile reporting >/dev/null 2>&1
import importlib.metadata
import json
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

root = Path(sys.argv[1]).resolve(strict=True)
if importlib.metadata.version("pip") != "24.3.1":
    raise SystemExit(1)
distribution = importlib.metadata.distribution("archgen-experiments")
direct_url = json.loads(distribution.read_text("direct_url.json") or "null")
if not isinstance(direct_url, dict) or direct_url.get("dir_info", {}).get("editable") is not True:
    raise SystemExit(1)
parsed = urlparse(str(direct_url.get("url", "")))
if parsed.scheme != "file" or Path(unquote(parsed.path)).resolve() != root:
    raise SystemExit(1)
import archgen
module_path = Path(archgen.__file__).resolve()
module_path.relative_to(root / "src")
PY
}

if [[ ${VERIFY_ONLY} -eq 0 ]]; then
  command -v "${PYTHON_BIN}" >/dev/null 2>&1 || {
    echo "CPython 3.12 is required (set PYTHON_BIN if it has another name)." >&2
    exit 2
  }
  echo "[bootstrap 1/8] Validating the dependency lock before installation"
  "${PYTHON_BIN}" "${ROOT}/scripts/preflight_dependency_lock.py" --project-root "${ROOT}"

  if [[ -n "${IMPORT_ENV}" ]]; then
    "${PYTHON_BIN}" "${ROOT}/scripts/import_deepseek_env.py" \
      --source "${IMPORT_ENV}" \
      --destination "${ROOT}/.env" \
      --allow-existing
    MANAGED_ENV_VERIFIED=1
  fi

  if [[ -L "${VENV}" || ( -e "${VENV}" && ! -d "${VENV}" ) ]]; then
    echo "ARCHGEN_VENV must be a real directory, not a file or symbolic link: ${VENV}" >&2
    exit 2
  fi
  if [[ ! -x "${VENV}/bin/python" ]]; then
    if [[ -d "${VENV}" && -n "$(find "${VENV}" -mindepth 1 -print -quit)" ]]; then
      echo "refusing to initialize a non-empty directory as ARCHGEN_VENV: ${VENV}" >&2
      exit 2
    fi
    echo "[bootstrap 2/8] Creating isolated virtual environment: ${VENV}"
    "${PYTHON_BIN}" -m venv "${VENV}"
  else
    echo "[bootstrap 2/8] Reusing isolated virtual environment: ${VENV}"
  fi
else
  if [[ -L "${VENV}" || ! -x "${VENV}/bin/python" ]]; then
    echo "virtual environment is missing or unsafe: ${VENV}" >&2
    exit 2
  fi
  echo "[verify 1/5] Validating dependency lock and virtual environment"
  "${VENV}/bin/python" "${ROOT}/scripts/preflight_dependency_lock.py" --project-root "${ROOT}"
fi

validate_venv

if [[ ${MANAGED_ENV_VERIFIED} -eq 0 && ( -f "${ROOT}/.env" || -L "${ROOT}/.env" ) ]]; then
  "${VENV}/bin/python" "${ROOT}/scripts/import_deepseek_env.py" --verify-managed "${ROOT}/.env"
fi

if [[ ${VERIFY_ONLY} -eq 0 ]]; then
  AVAILABLE_KIB="$(df -Pk "${ROOT}" | awk 'NR == 2 {print $4}')"
  if [[ "${AVAILABLE_KIB}" -lt $((30 * 1024 * 1024)) ]]; then
    echo "warning: less than 30 GiB is free; CUDA wheels and immutable run artifacts need substantial space" >&2
  fi
  if dependency_environment_ready; then
    echo "[bootstrap 3/8] Exact dependency environment already verified; skipping pip"
  else
    echo "[bootstrap 3/8] Installing exact dependency lock"
    clean_env "${VENV}/bin/python" -m pip install --no-cache-dir --index-url "${PACKAGE_INDEX}" "pip==24.3.1"
    clean_env "${VENV}/bin/python" -m pip install --no-cache-dir --index-url "${PACKAGE_INDEX}" \
      -r "${ROOT}/requirements.lock"
    clean_env "${VENV}/bin/python" -m pip install --no-cache-dir --index-url "${PACKAGE_INDEX}" \
      -e "${ROOT}" --no-deps
  fi

  echo "[bootstrap 4/8] Installing or verifying pinned external assets"
  clean_env "${VENV}/bin/python" "${ROOT}/scripts/fetch_external_assets.py"
  echo "[bootstrap 5/8] Installing or verifying the pinned DeepSeek tokenizer"
  clean_env "${VENV}/bin/python" "${ROOT}/scripts/fetch_pinned_tokenizer.py"
  CONTRACT_LABEL="[bootstrap 6/8]"
  ASSET_LABEL="[bootstrap 7/8]"
  DATASET_LABEL="[bootstrap 8/8]"
else
  echo "[verify 2/5] Verifying pinned external assets without network"
  clean_env "${VENV}/bin/python" "${ROOT}/scripts/fetch_external_assets.py" --verify-only
  echo "[verify 3/5] Verifying the tokenizer from local cache without network"
  clean_env "${VENV}/bin/python" "${ROOT}/scripts/fetch_pinned_tokenizer.py" --verify-only
  CONTRACT_LABEL="[verify 4/5]"
  DATASET_LABEL="[verify 5/5]"
fi

echo "${CONTRACT_LABEL} Verifying Python and Java runtime contracts"
"${VENV}/bin/python" -m pip check
PYTHONPATH="${ROOT}/src" "${VENV}/bin/python" "${ROOT}/scripts/verify_dependency_lock.py" \
  --project-root "${ROOT}" \
  --profile runtime \
  --profile models \
  --profile dev \
  --profile reporting
"${VENV}/bin/python" "${ROOT}/scripts/check_runtime_dependencies.py"
"${VENV}/bin/python" "${ROOT}/scripts/check_java_runtime.py" \
  --jar "${ROOT}/utils/ENRE-java/enre_java.jar"

if [[ ${VERIFY_ONLY} -eq 0 ]]; then
  echo "${ASSET_LABEL} Re-verifying installed assets without network"
  clean_env "${VENV}/bin/python" "${ROOT}/scripts/fetch_external_assets.py" --verify-only
  clean_env "${VENV}/bin/python" "${ROOT}/scripts/fetch_pinned_tokenizer.py" --verify-only
fi

echo "${DATASET_LABEL} Validating both complete datasets in no-API mode"
"${VENV}/bin/python" -m archgen --project-root "${ROOT}" run \
  --config "${ROOT}/configs/full/crosscodeeval_python.yaml" \
  --no-api --validate-only
"${VENV}/bin/python" -m archgen --project-root "${ROOT}" run \
  --config "${ROOT}/configs/full/crosscodeeval_java.yaml" \
  --no-api --validate-only

if [[ ! -f "${ROOT}/.env" && -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "warning: DeepSeek is not configured; rerun with --import-deepseek-env PATH" >&2
fi

echo "ArchGen no-API environment is ready. No paid API request was made."
echo "This does not claim formal-run readiness; formal preflight still requires committed code, sealed baseline artifacts, provider credentials, and an approved positive cost cap."
echo "Next gate: scripts/run_checks.sh"
