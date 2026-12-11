#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build tools/nr_ssb_windows_file against the already-built srsRAN_4G submodule.
#
# The helper links srsRAN's static PHY libraries (docs/ARCHITECTURE.md D73); it
# does not rebuild srsRAN. Output: build/nr_ssb_windows_file/nr_ssb_windows_file
# (build/ is git-ignored), which cellscan/decoders/nr/native_windows.py looks for.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/build/nr_ssb_windows_file"

cmake -S "${ROOT}/tools/nr_ssb_windows_file" -B "${OUT}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${OUT}" -j"${CELLSCAN_BUILD_JOBS:-$(nproc)}"

echo "built ${OUT}/nr_ssb_windows_file"
