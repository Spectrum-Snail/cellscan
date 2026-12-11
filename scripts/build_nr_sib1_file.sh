#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build tools/nr_sib1_file against the already-built srsRAN_4G submodule.
#
# M14 (CLAUDE.md section 2, operator authorisation 2026-10-11). The tool links srsRAN's static PHY
# libraries; it does not rebuild srsRAN and modifies nothing under external/.
# Output: build/nr_sib1_file/nr_sib1_file (build/ is git-ignored).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/build/nr_sib1_file"
JOBS="${CELLSCAN_BUILD_JOBS:-4}"

cmake -S "${ROOT}/tools/nr_sib1_file" -B "${OUT}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${OUT}" -j"${JOBS}"

echo "built ${OUT}/nr_sib1_file"
