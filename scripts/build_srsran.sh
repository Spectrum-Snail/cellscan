#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Clone and build srsRAN_4G (archived upstream) at the pinned commit below,
# into external/srsRAN_4G. This runs a plain `cmake ..` and `make`: it passes no
# SoapySDR (or any other) option and installs nothing -- RF plugins are whatever
# cmake auto-detects. The commit is pinned (see SRSRAN_COMMIT); upstream is
# archived, so do not track a moving branch.
set -euo pipefail

cd "$(dirname "$0")/.."

REPO_URL="https://github.com/srsran/srsRAN_4G.git"
# Keep this dependency at a known commit for reproducible builds.
SRSRAN_COMMIT="6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16"

mkdir -p external
if [ -d external/srsRAN_4G/.git ]; then
  git -C external/srsRAN_4G checkout "$SRSRAN_COMMIT"
elif [ -f external/srsRAN_4G/.cellscan_srsran_commit ]; then
  # Source tree unpacked from a transfer bundle (docs/PORTABILITY.md): a
  # `git archive` of the pinned commit, so no .git and no network. Refuse a
  # tree whose recorded commit is not the pinned one.
  if [ "$(tr -d '[:space:]' < external/srsRAN_4G/.cellscan_srsran_commit)" != "$SRSRAN_COMMIT" ]; then
    echo "error: external/srsRAN_4G/.cellscan_srsran_commit is not $SRSRAN_COMMIT" >&2
    exit 1
  fi
else
  git clone "$REPO_URL" external/srsRAN_4G
  git -C external/srsRAN_4G checkout "$SRSRAN_COMMIT"
fi

mkdir -p external/srsRAN_4G/build
cd external/srsRAN_4G/build
cmake ..
make -j"${CELLSCAN_BUILD_JOBS:-$(nproc)}"
