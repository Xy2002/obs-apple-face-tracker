#!/usr/bin/env bash
set -euo pipefail

OBS_TAG="${OBS_TAG:-33.0.3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST="${REPO_ROOT}/third_party/obs-studio"

if [[ -f "${DEST}/libobs/obs-module.h" ]]; then
    echo "OBS headers already present at ${DEST}"
    exit 0
fi

echo "Fetching OBS Studio ${OBS_TAG} (libobs & libobs-metal only)..."
mkdir -p "${REPO_ROOT}/third_party"
git clone --depth 1 --branch "${OBS_TAG}" --filter=blob:none --sparse \
    https://github.com/obsproject/obs-studio.git "${DEST}"
git -C "${DEST}" sparse-checkout set libobs libobs-metal
echo "Done: ${DEST}"
