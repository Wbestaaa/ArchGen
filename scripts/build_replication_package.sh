#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-}"
OUTPUT=""
PREFIX=""
umask 022

usage() {
  cat <<'EOF'
Usage: scripts/build_replication_package.sh [options]

Build a source-only ArchGen replication archive from the committed Git tree.

Options:
  --output FILE  Output archive (default: dist/archgen-replication-<commit>.tar.gz).
  --prefix NAME  Top-level directory inside the archive (default matches filename).
  -h, --help     Show this help.

The command refuses dirty worktrees, tracked files matched by .gitignore,
credential findings, workstation-specific absolute paths, unsafe Git entries,
and pre-existing output files. Ignored datasets, models, runs, .env, .venv, and
Git metadata are never copied into the archive.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      [[ $# -ge 2 ]] || { echo "--output requires a file path" >&2; exit 2; }
      OUTPUT="$2"
      shift 2
      ;;
    --prefix)
      [[ $# -ge 2 ]] || { echo "--prefix requires a directory name" >&2; exit 2; }
      PREFIX="$2"
      shift 2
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

command -v git >/dev/null 2>&1 || { echo "git is required" >&2; exit 2; }
command -v gzip >/dev/null 2>&1 || { echo "gzip is required" >&2; exit 2; }
command -v sha256sum >/dev/null 2>&1 || { echo "sha256sum is required" >&2; exit 2; }

git_root="$(git -C "${ROOT}" rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -z "${git_root}" || "$(cd "${git_root}" && pwd -P)" != "${ROOT}" ]]; then
  echo "refusing to package: ${ROOT} is not the root of a Git worktree" >&2
  exit 2
fi

commit="$(git -C "${ROOT}" rev-parse --verify 'HEAD^{commit}')"
short_commit="$(git -C "${ROOT}" rev-parse --short=12 "${commit}")"

if [[ -z "${OUTPUT}" ]]; then
  OUTPUT="${ROOT}/dist/archgen-replication-${short_commit}.tar.gz"
elif [[ "${OUTPUT}" != /* ]]; then
  OUTPUT="${PWD}/${OUTPUT}"
fi
if [[ "${OUTPUT}" != *.tar.gz ]]; then
  echo "--output must end in .tar.gz" >&2
  exit 2
fi

output_name="$(basename "${OUTPUT}")"
if [[ -z "${PREFIX}" ]]; then
  PREFIX="${output_name%.tar.gz}"
fi
if [[ ! "${PREFIX}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "--prefix must be a safe single directory name" >&2
  exit 2
fi

if [[ -n "$(git -C "${ROOT}" status --porcelain=v1 --untracked-files=normal)" ]]; then
  echo "refusing to package: the non-ignored Git worktree is not clean" >&2
  echo "Commit, remove, or ignore pending files before building a replication archive." >&2
  exit 1
fi

mapfile -d '' ignored_tracked < <(git -C "${ROOT}" ls-files -ci --exclude-standard -z)
if [[ ${#ignored_tracked[@]} -ne 0 ]]; then
  echo "refusing to package: ${#ignored_tracked[@]} tracked entries are matched by .gitignore" >&2
  exit 1
fi

mapfile -d '' tree_entries < <(git -C "${ROOT}" ls-tree -r -z "${commit}")
if [[ ${#tree_entries[@]} -eq 0 ]]; then
  echo "refusing to package an empty Git tree" >&2
  exit 1
fi
for entry in "${tree_entries[@]}"; do
  metadata="${entry%%$'\t'*}"
  path="${entry#*$'\t'}"
  mode="${metadata%% *}"
  if [[ "${mode}" != 100644 && "${mode}" != 100755 ]]; then
    echo "refusing to package non-regular Git entry: ${path}" >&2
    exit 1
  fi
  if [[ "${path}" == /* || "${path}" == *$'\n'* || "${path}" == *$'\r'* || "/${path}/" == *'/../'* ]]; then
    echo "refusing unsafe Git path" >&2
    exit 1
  fi
done

if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi
if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
  echo "Python 3 is required for the credential scan (set PYTHON_BIN if needed)" >&2
  exit 2
fi

echo "[1/4] Scanning source and nested remotes for credentials"
PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN}" "${ROOT}/scripts/scan_secrets.py" --root "${ROOT}"

echo "[2/4] Scanning committed text for workstation-specific absolute paths"
PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN}" \
  "${ROOT}/scripts/check_publication_privacy.py" --root "${ROOT}"

output_dir="$(dirname "${OUTPUT}")"
mkdir -p "${output_dir}"
output_dir="$(cd "${output_dir}" && pwd -P)"
OUTPUT="${output_dir}/${output_name}"
checksum_path="${OUTPUT}.sha256"
if [[ -e "${OUTPUT}" || -L "${OUTPUT}" || -e "${checksum_path}" || -L "${checksum_path}" ]]; then
  echo "refusing to overwrite an existing archive or checksum: ${OUTPUT}" >&2
  exit 1
fi

archive_tmp="$(mktemp "${output_dir}/.${output_name}.tmp.XXXXXX")"
checksum_tmp="$(mktemp "${output_dir}/.${output_name}.sha256.tmp.XXXXXX")"
cleanup() {
  rm -f -- "${archive_tmp}" "${checksum_tmp}"
}
trap cleanup EXIT HUP INT TERM

echo "[3/4] Archiving committed source tree ${short_commit}"
LC_ALL=C TZ=UTC git -C "${ROOT}" archive \
  --format=tar \
  --prefix="${PREFIX}/" \
  "${commit}" | gzip -n -9 >"${archive_tmp}"
gzip -t "${archive_tmp}"

digest="$(sha256sum "${archive_tmp}" | awk '{print $1}')"
printf '%s  %s\n' "${digest}" "${output_name}" >"${checksum_tmp}"
chmod 0644 "${archive_tmp}" "${checksum_tmp}"

mv -- "${archive_tmp}" "${OUTPUT}"
mv -- "${checksum_tmp}" "${checksum_path}"
trap - EXIT HUP INT TERM

echo "[4/4] Replication package created"
echo "Archive: ${OUTPUT}"
echo "SHA-256: ${digest}"
echo "Checksum file: ${checksum_path}"
echo "Git commit: ${commit}"
