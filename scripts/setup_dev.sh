#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Set up a Python venv with cellscan's dependencies for development.
#
# C++ builds are separate: use the private build script when supplied for
# the OTA capture tool, and scripts/build_srsran.sh for srsRAN_4G.
# The SoapySDR module (docs/HARDWARE_NOTES.md §2) is
# not on the cellscan critical path; it is optional and only useful for
# eyeballing signals in SDR++.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3.12}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: $PYTHON not found on PATH" >&2
    exit 1
fi

"$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[$(if [ -d cellscan/gui ]; then echo dev,gui; else echo dev; fi)]"

echo
echo "venv ready at .venv/ — activate with: source .venv/bin/activate"
