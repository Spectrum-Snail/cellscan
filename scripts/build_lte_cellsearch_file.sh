#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build tools/lte_cellsearch_file against the already-built srsRAN_4G submodule.
#
# The helper links srsRAN's static PHY libraries (docs/LTE_CELLSEARCH.md); it
# does not rebuild srsRAN. Output: build/lte_cellsearch_file/lte_cellsearch_file
# (build/ is git-ignored), which cellscan/survey/lte_cellsearch.py looks for.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/build/lte_cellsearch_file"

cmake -S "${ROOT}/tools/lte_cellsearch_file" -B "${OUT}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${OUT}" -j"${CELLSCAN_BUILD_JOBS:-$(nproc)}"

echo "built ${OUT}/lte_cellsearch_file"
