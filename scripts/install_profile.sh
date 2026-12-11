#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Target-machine install by profile (docs/PORTABILITY.md, M35 phase 1, D84).
#
#   scripts/install_profile.sh --profile nr|single|survey [--jobs N] [private backend options]
#                              [--no-apt-check] [--no-venv]
#
#   nr      the OTA capture tool (when installed), srsRAN_4G, nr_ssb_windows_file, nr_sib1_file, nr_sib1_asn1
#           (single-frequency `cellscan nr`)
#   single  nr + lte_cellsearch_file + lte_sib1_file (single-frequency `cellscan lte`
#           and `cellscan wcdma`; `cellscan gsm` also needs gr-gsm, NOT covered here)
#   survey  single + gr-gsm (UNTESTED recipe, scripts/build_grgsm.sh; non-fatal if it fails)
#           + a list of what the survey still lacks on a different machine
#
# Never calls sudo: missing system packages are reported as one `sudo apt install`
# line for the operator to run. Stops on the first failure. Idempotent: venv is
# reused, builds are incremental. Everything is logged to build/install_logs/.
# Compiled helpers use -march=native: build them on the machine that will run them.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OTA_BACKEND=ota
PRIVATE_BUILD="scripts/build_${OTA_BACKEND}_capture.sh"
if [ -f "$PRIVATE_BUILD" ]; then
    source "$PRIVATE_BUILD"
fi

PROFILE=""
APT_CHECK=1
DO_VENV=1
CPUS="$(nproc)"
JOBS="$(( CPUS < 8 ? CPUS : 8 ))"

while [ $# -gt 0 ]; do
    case "$1" in
        --profile) PROFILE="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --no-apt-check) APT_CHECK=0; shift ;;
        --no-venv) DO_VENV=0; shift ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *)
            if [ -f "$PRIVATE_BUILD" ] && private_install_option "$1" "${2-}"; then
                shift 2
            else
                echo "error: unknown option $1" >&2; exit 2
            fi ;;
    esac
done
case "$PROFILE" in nr|single|survey) ;; *) echo "error: --profile must be nr, single or survey" >&2; exit 2 ;; esac
export CELLSCAN_BUILD_JOBS="$JOBS"

LOG_DIR="$ROOT/build/install_logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/install_${PROFILE}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
echo "cellscan install, profile=$PROFILE jobs=$JOBS log=$LOG"

# Package names are the ones README.md "System packages" records on the source
# machine; NOT yet confirmed on a clean machine (docs/PORTABILITY.md section 8).
APT_PACKAGES=(build-essential cmake git ca-certificates python3.12 python3.12-venv
    libfftw3-dev libmbedtls-dev libsctp-dev libfmt-dev libconfig++-dev
    libboost-program-options-dev)

STEP=0
CURRENT="preflight"
trap 'rc=$?; [ $rc -ne 0 ] && { echo; echo "FAILED during step: $CURRENT (exit $rc). Log: $LOG"; }' EXIT
step() { STEP=$((STEP + 1)); CURRENT="$1"; echo; echo "=== [$STEP] $1  ($(date -u +%H:%M:%SZ))"; }

step "system packages"
missing=()
if command -v dpkg-query >/dev/null 2>&1; then
    for p in "${APT_PACKAGES[@]}"; do
        dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || missing+=("$p")
    done
else
    echo "warning: dpkg-query not found; this procedure was written for Ubuntu/Debian"
fi
if [ "${#missing[@]}" -gt 0 ]; then
    echo "missing system packages: ${missing[*]}"
    echo "run this yourself (this script never calls sudo), then re-run it:"
    echo "  sudo apt install ${missing[*]}"
    [ "$APT_CHECK" -eq 1 ] && exit 1
    echo "(--no-apt-check given: continuing anyway)"
else
    echo "all required system packages present"
fi
for c in cmake g++ make git; do
    command -v "$c" >/dev/null || { echo "error: $c not on PATH"; exit 1; }
done
if [ -f "$PRIVATE_BUILD" ]; then
    private_install_preflight
fi

if [ "$DO_VENV" -eq 1 ]; then
    step "python venv (.venv) and pip install -e .[dev]  (needs network)"
    command -v python3.12 >/dev/null || { echo "error: python3.12 not on PATH"; exit 1; }
    [ -x .venv/bin/python ] || python3.12 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -e ".[$(if [ -d cellscan/gui ]; then echo dev,gui; else echo dev; fi)]"
fi

if [ -f "$PRIVATE_BUILD" ]; then
    step "the OTA capture tool (needs the vendor SDK directory; FetchContent needs network)"
    "$PRIVATE_BUILD"
fi

step "srsRAN_4G at the pinned commit (long; $JOBS jobs; clones from GitHub unless the bundle carried the source)"
scripts/build_srsran.sh

step "nr_ssb_windows_file";  scripts/build_nr_ssb_windows_file.sh
step "nr_sib1_file";         scripts/build_nr_sib1_file.sh
step "nr_sib1_asn1";         scripts/build_nr_sib1_asn1.sh

if [ "$PROFILE" != "nr" ]; then
    step "lte_cellsearch_file"; scripts/build_lte_cellsearch_file.sh
    step "lte_sib1_file";       scripts/build_lte_sib1_file.sh
fi

if [ "$PROFILE" = "survey" ]; then
    GSM_APT=(gnuradio gnuradio-dev libosmocore-dev libboost-all-dev libcppunit-dev liblog4cpp5-dev
        libgmp-dev libgsl-dev libvolk-dev libspdlog-dev swig doxygen pkg-config
        python3-numpy python3-scipy python3-pybind11 python3-click python3-six)
    step "gr-gsm for GSM -- UNTESTED recipe (scripts/build_grgsm.sh; Ubuntu packaged GNU Radio + pinned fork); a failure here does not stop the install"
    gsm_missing=()
    for p in "${GSM_APT[@]}"; do
        dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || gsm_missing+=("$p")
    done
    if [ "${#gsm_missing[@]}" -gt 0 ]; then
        echo "gr-gsm build packages missing (UNTESTED list): ${gsm_missing[*]}"
        echo "run this yourself, then re-run this script or scripts/build_grgsm.sh:"
        echo "  sudo apt install ${gsm_missing[*]}"
    else
        set +e
        scripts/build_grgsm.sh
        grc=$?
        set -e
        [ "$grc" -eq 0 ] || echo "gr-gsm build FAILED (exit $grc); GSM will not work. See docs/PORTABILITY.md for the source-built GNU Radio fallback."
    fi
fi

step "self-check (tools/check_install.py --profile $PROFILE)"
PY=".venv/bin/python"; [ -x "$PY" ] || PY="python3"
set +e
"$PY" tools/check_install.py --profile "$PROFILE"
check_rc=$?
set -e

echo
echo "=== not covered by this install"
if [ "$PROFILE" != "nr" ]; then
    if [ "$PROFILE" = "survey" ]; then
        echo " - GSM: gr-gsm was built by scripts/build_grgsm.sh but is NOT installed: run the printed"
        echo "   'sudo make install && sudo ldconfig' line yourself. Verify the build on your target system."
    else
        echo " - GSM: grgsm_decode (gr-gsm) is NOT installed by this script (survey profile: scripts/build_grgsm.sh, UNTESTED)."
    fi
    echo " - srsue (LTE fallback decoder): not installed to PATH; cellscan uses external/srsRAN_4G/build/srsue/src/srsue"
    echo "   (version 25.10.0, compared with 23.4.0 on 14 corpus captures only) when none is on PATH."
fi
if [ "$PROFILE" = "survey" ]; then
    echo " - validate a full survey on your target hardware: worker counts adapt to available resources, while"
    echo "   thermal limits and disk requirements should be checked for your system."
    echo "   Next: python tools/host_benchmark.py (needs benchmark_data/ from the bundle's --with-benchmark-data),"
    echo "   then the first survey with the --timeout-scale it recommends (docs/PORTABILITY.md, Phase 2)."
fi
echo
echo "install finished (self-check exit $check_rc). Log: $LOG   <- send this file back if anything failed"
exit "$check_rc"
