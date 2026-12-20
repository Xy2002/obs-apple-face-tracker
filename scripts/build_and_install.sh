#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
INSTALL_DIR="${HOME}/Library/Application Support/obs-studio/plugins"
PLUGIN_NAME="obs-apple-face-tracker.plugin"

"${SCRIPT_DIR}/fetch_obs_headers.sh"

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "${BUILD_DIR}" --target obs-apple-face-tracker unit_tests metal_ane_benchmark -j

echo "Running unit tests..."
"${BUILD_DIR}/unit_tests"

echo "Signing ${PLUGIN_NAME} (ad-hoc)..."
codesign --force --deep --sign - "${BUILD_DIR}/${PLUGIN_NAME}"

echo "Installing to ${INSTALL_DIR}/${PLUGIN_NAME}..."
mkdir -p "${INSTALL_DIR}"
rm -rf "${INSTALL_DIR}/${PLUGIN_NAME}"
cp -R "${BUILD_DIR}/${PLUGIN_NAME}" "${INSTALL_DIR}/${PLUGIN_NAME}"

codesign --verify --deep --strict "${INSTALL_DIR}/${PLUGIN_NAME}"
echo "Installed and verified: ${INSTALL_DIR}/${PLUGIN_NAME}"
echo "Remember to enable OBS Metal renderer: Settings -> Video -> Renderer: Metal (Experimental), then restart OBS."
