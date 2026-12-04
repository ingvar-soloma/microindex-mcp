#!/usr/bin/env bash
set -euo pipefail

# Shallow-clone an external open-source repository into benchmarks/oss_targets/
# so you can validate MicroIndex indexing and token savings on a real codebase.

REPO_URL="${1:-https://github.com/fastapi/full-stack-fastapi-template.git}"
TARGET_NAME="${2:-$(basename "${REPO_URL%.git}")}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST_DIR="${SCRIPT_DIR}/oss_targets/${TARGET_NAME}"

mkdir -p "${SCRIPT_DIR}/oss_targets"

if [[ -d "${DEST_DIR}/.git" ]]; then
  echo "Target already cloned at ${DEST_DIR}. Updating..."
  git -C "${DEST_DIR}" pull --ff-only
else
  echo "Shallow-cloning ${REPO_URL} -> ${DEST_DIR}..."
  git clone --depth 1 "${REPO_URL}" "${DEST_DIR}"
fi

echo ""
echo "Ready! Index this repository with:"
echo "  make -C \"${REPO_ROOT}\" index TARGET=\"${DEST_DIR}\""
