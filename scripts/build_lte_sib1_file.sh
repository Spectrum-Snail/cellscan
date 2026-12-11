#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build tools/lte_sib1_file against the already-built srsRAN_4G submodule.
#
# M21.1 (docs/ARCHITECTURE.md D61). The tool links srsRAN's static PHY and RRC/ASN.1
# libraries; it does not rebuild srsRAN. Output: build/lte_sib1_file/lte_sib1_file
# (build/ is git-ignored), which cellscan/decoders/lte/sib1_tool.py looks for.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/build/lte_sib1_file"

cmake -S "${ROOT}/tools/lte_sib1_file" -B "${OUT}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${OUT}" -j"${CELLSCAN_BUILD_JOBS:-$(nproc)}"

echo "built ${OUT}/lte_sib1_file"
