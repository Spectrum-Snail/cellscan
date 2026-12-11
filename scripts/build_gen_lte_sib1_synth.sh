#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build the test-only LTE SIB1 fixture generator (tools/lte_sib1_file/gen_lte_sib1_synth.cc) against the
# already-built srsRAN_4G submodule. Output: build/lte_sib1_file/gen_lte_sib1_synth (build/ is git-ignored).
# Not part of any survey or decode path; used only to make the synthetic tests/data/lte_sib1_*.jsonl payloads.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/build/lte_sib1_file"

cmake -S "${ROOT}/tools/lte_sib1_file" -B "${OUT}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${OUT}" --target gen_lte_sib1_synth -j"${CELLSCAN_BUILD_JOBS:-$(nproc)}"

echo "built ${OUT}/gen_lte_sib1_synth"
