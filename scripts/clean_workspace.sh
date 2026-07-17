#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
APPLY=0

usage() {
  cat <<'EOF'
Usage: scripts/clean_workspace.sh [--apply]

Safely remove disposable caches owned by the ArchGen source workspace.
The default is a dry run; pass --apply to perform the listed removals.

The cleanup allowlist contains only:
  - __pycache__, *.pyc, and *.pyo below src/, tests/, scripts/, vendor/, utils/
  - top-level .mypy_cache/, .pytest_cache/, and .ruff_cache/
  - top-level or src-level *.egg-info entries

It never traverses or removes data/, .venv/, runs/, or .env.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply)
      APPLY=1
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

if [[ ! -f "${ROOT}/pyproject.toml" || ! -d "${ROOT}/src/archgen" ]]; then
  echo "refusing to clean: script is not inside an ArchGen source tree" >&2
  exit 2
fi

readonly -a CACHE_SCOPES=(src tests scripts vendor utils)
readonly -a PROTECTED_ROOTS=(data .venv runs .env)

is_allowed_candidate() {
  local relative="$1"
  local scope remainder

  case "${relative}" in
    .mypy_cache|.pytest_cache|.ruff_cache)
      return 0
      ;;
  esac

  if [[ "${relative}" == *.egg-info && "${relative}" != */* ]]; then
    return 0
  fi
  if [[ "${relative}" == src/*.egg-info ]]; then
    remainder="${relative#src/}"
    if [[ "${remainder}" != */* ]]; then
      return 0
    fi
  fi

  for scope in "${CACHE_SCOPES[@]}"; do
    if [[ "${relative}" == "${scope}/__pycache__" || "${relative}" == "${scope}/"*"/__pycache__" ]]; then
      return 0
    fi
    if [[ "${relative}" == "${scope}/"* && ( "${relative}" == *.pyc || "${relative}" == *.pyo ) ]]; then
      return 0
    fi
  done
  return 1
}

declare -a candidates=()

for cache in .mypy_cache .pytest_cache .ruff_cache; do
  if [[ -e "${ROOT}/${cache}" || -L "${ROOT}/${cache}" ]]; then
    candidates+=("${ROOT}/${cache}")
  fi
done

while IFS= read -r -d '' path; do
  candidates+=("${path}")
done < <(
  find "${ROOT}" "${ROOT}/src" \
    -mindepth 1 -maxdepth 1 \
    \( -type d -o -type f -o -type l \) \
    -name '*.egg-info' -print0
)

for scope in "${CACHE_SCOPES[@]}"; do
  scope_path="${ROOT}/${scope}"
  [[ -d "${scope_path}" ]] || continue
  while IFS= read -r -d '' path; do
    candidates+=("${path}")
  done < <(
    find "${scope_path}" \
      -type d -name .git -prune -o \
      \( -type d -o -type l \) -name __pycache__ -prune -print0 -o \
      \( -type f -o -type l \) \( -name '*.pyc' -o -name '*.pyo' \) -print0
  )
done

if [[ ${#candidates[@]} -eq 0 ]]; then
  echo "Workspace caches are already clean."
  exit 0
fi

declare -a ordered=()
while IFS= read -r -d '' path; do
  ordered+=("${path}")
done < <(printf '%s\0' "${candidates[@]}" | LC_ALL=C sort -zu)

for path in "${ordered[@]}"; do
  if [[ "${path}" != "${ROOT}/"* ]]; then
    echo "refusing candidate outside the repository root" >&2
    exit 2
  fi
  relative="${path#"${ROOT}/"}"
  for protected in "${PROTECTED_ROOTS[@]}"; do
    if [[ "${relative}" == "${protected}" || "${relative}" == "${protected}/"* ]]; then
      echo "refusing protected cleanup candidate: ${relative}" >&2
      exit 2
    fi
  done
  if ! is_allowed_candidate "${relative}"; then
    echo "refusing cleanup candidate outside the explicit allowlist: ${relative}" >&2
    exit 2
  fi
done

if [[ ${APPLY} -eq 0 ]]; then
  echo "Dry run: ${#ordered[@]} disposable cache entries would be removed:"
  for path in "${ordered[@]}"; do
    printf '  %q\n' "${path#"${ROOT}/"}"
  done
  echo "No files were changed. Re-run with --apply to remove these entries."
  exit 0
fi

echo "Removing ${#ordered[@]} disposable cache entries:"
for path in "${ordered[@]}"; do
  relative="${path#"${ROOT}/"}"
  printf '  %q\n' "${relative}"
  rm -rf -- "${path}"
done
echo "Workspace cache cleanup complete. Protected data, environments, runs, and credentials were not touched."
