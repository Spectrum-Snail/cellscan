#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build gr-gsm (grgsm_decode) against Ubuntu 24.04's PACKAGED GNU Radio.
#
# Build the pinned gr-gsm fork against the system GNU Radio. This script never
# calls sudo: it builds in build/gr-gsm and prints the installation steps.
#
# Step 1 (operator, once):
#   sudo apt install build-essential cmake git pkg-config swig doxygen \
#        gnuradio gnuradio-dev libosmocore-dev libboost-all-dev libcppunit-dev \
#        liblog4cpp5-dev libgmp-dev libgsl-dev libvolk-dev libfmt-dev libspdlog-dev \
#        python3-numpy python3-scipy python3-pybind11 python3-click python3-six
# Step 2: run this script.
# Step 3 (operator): the `sudo make install && sudo ldconfig` line it prints.
set -euo pipefail

GRGSM_URL="https://github.com/bkerler/gr-gsm.git"
GRGSM_BRANCH="maint-3.10_with_multiarfcn"
GRGSM_COMMIT="a5e61786ad9b57f12a97a83c7d4c1743b5eb34ff"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/build/gr-gsm-src"
OUT="${ROOT}/build/gr-gsm-build"
PREFIX="${GRGSM_PREFIX:-/usr/local}"

for tool in git cmake make; do
    command -v "${tool}" >/dev/null || { echo "missing ${tool}: run the apt line in this script's header" >&2; exit 1; }
done
if ! pkg-config --exists gnuradio-runtime 2>/dev/null && [ ! -d /usr/include/gnuradio ] && [ ! -d /usr/local/include/gnuradio ]; then
    echo "GNU Radio development files not found: run the apt line in this script's header" >&2
    exit 1
fi

mkdir -p "${ROOT}/build"
if [ ! -d "${SRC}/.git" ]; then
    git clone --branch "${GRGSM_BRANCH}" "${GRGSM_URL}" "${SRC}"
fi
git -C "${SRC}" fetch --quiet origin "${GRGSM_BRANCH}" || true
git -C "${SRC}" checkout --quiet "${GRGSM_COMMIT}"
test "$(git -C "${SRC}" rev-parse HEAD)" = "${GRGSM_COMMIT}"

cmake -S "${SRC}" -B "${OUT}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${PREFIX}"
cmake --build "${OUT}" -j"${CELLSCAN_BUILD_JOBS:-$(nproc)}"

echo
echo "built gr-gsm ${GRGSM_COMMIT} in ${OUT} (not installed)."
echo "Operator step (root):"
echo "    cd ${OUT} && sudo make install && sudo ldconfig"
echo "Then check:  grgsm_decode --help   and   python3 tools/check_install.py --profile survey"
echo "Compare decoder output on representative captures before using survey results."
