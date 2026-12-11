#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Apply (or verify) an Intel RAPL package power cap for cellscan surveys.
# Operator-run, root only. See docs/THERMAL_POWER_CAP.md.
#
#   sudo scripts/thermal/apply_power_cap.sh [PL1_W [PL2_W]]   apply (default 125 150)
#   sudo scripts/thermal/apply_power_cap.sh --restore         write back the saved originals
#   sudo scripts/thermal/apply_power_cap.sh --verify SECONDS  sample PL1/PL2/temp every 2 s
#
# --verify only reads; run it under load to see whether thermald (or anything
# else) moves the limits back.
set -euo pipefail

RAPL_DIR="${CELLSCAN_RAPL_DIR:-/sys/class/powercap/intel-rapl:0}"
STATE_DIR="${CELLSCAN_POWER_CAP_STATE_DIR:-/var/lib/cellscan}"
SAVED_FILE="${STATE_DIR}/rapl_original_limits"
DEFAULT_PL1_W=125
DEFAULT_PL2_W=150
UW_PER_W=1000000
SAMPLE_INTERVAL_S=2

die() { echo "apply_power_cap.sh: $*" >&2; exit 1; }

require_root() {
    [[ ${EUID} -eq 0 ]] || die "must run as root (sudo)"
}

read_uw() { cat "${RAPL_DIR}/constraint_$1_power_limit_uw"; }

package_temp_c() {
    local hwmon label
    for hwmon in /sys/class/hwmon/hwmon*; do
        [[ -r "${hwmon}/name" && "$(cat "${hwmon}/name")" == "coretemp" ]] || continue
        for label in "${hwmon}"/temp*_label; do
            [[ -r "${label}" ]] || continue
            if [[ "$(cat "${label}")" == Package* ]]; then
                echo $(( $(cat "${label/_label/_input}") / 1000 ))
                return 0
            fi
        done
    done
    echo "n/a"
}

check_rapl() {
    [[ -d "${RAPL_DIR}" ]] || die "${RAPL_DIR} not found (intel_rapl not loaded?)"
    [[ "$(cat "${RAPL_DIR}/constraint_0_name")" == "long_term" ]] || die "constraint_0 is not long_term (PL1)"
    [[ "$(cat "${RAPL_DIR}/constraint_1_name")" == "short_term" ]] || die "constraint_1 is not short_term (PL2)"
}

save_originals() {
    mkdir -p "${STATE_DIR}"
    if [[ -e "${SAVED_FILE}" ]]; then
        echo "originals already saved in ${SAVED_FILE} (kept, not overwritten):"
    else
        printf 'pl1_uw=%s\npl2_uw=%s\nsaved_utc=%s\n' \
            "$(read_uw 0)" "$(read_uw 1)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${SAVED_FILE}"
        echo "saved original limits to ${SAVED_FILE}:"
    fi
    sed 's/^/    /' "${SAVED_FILE}"
}

apply() {
    local pl1_w="$1" pl2_w="$2"
    [[ "${pl1_w}" =~ ^[0-9]+$ && "${pl2_w}" =~ ^[0-9]+$ ]] || die "PL1/PL2 must be whole watts"
    (( pl1_w > 0 && pl2_w >= pl1_w )) || die "need 0 < PL1 <= PL2 (got ${pl1_w}/${pl2_w})"
    check_rapl
    save_originals
    echo "${pl1_w}$(printf '%06d' 0)" >"${RAPL_DIR}/constraint_0_power_limit_uw"
    echo "${pl2_w}$(printf '%06d' 0)" >"${RAPL_DIR}/constraint_1_power_limit_uw"
    echo "now: PL1=$(( $(read_uw 0) / UW_PER_W )) W PL2=$(( $(read_uw 1) / UW_PER_W )) W"
    echo "thermald may overwrite this; confirm under load with: $0 --verify 300"
}

restore() {
    check_rapl
    [[ -r "${SAVED_FILE}" ]] || die "no saved originals at ${SAVED_FILE}"
    local pl1_uw pl2_uw
    pl1_uw="$(sed -n 's/^pl1_uw=//p' "${SAVED_FILE}")"
    pl2_uw="$(sed -n 's/^pl2_uw=//p' "${SAVED_FILE}")"
    [[ "${pl1_uw}" =~ ^[0-9]+$ && "${pl2_uw}" =~ ^[0-9]+$ ]] || die "malformed ${SAVED_FILE}"
    echo "${pl1_uw}" >"${RAPL_DIR}/constraint_0_power_limit_uw"
    echo "${pl2_uw}" >"${RAPL_DIR}/constraint_1_power_limit_uw"
    echo "restored: PL1=$(( pl1_uw / UW_PER_W )) W PL2=$(( pl2_uw / UW_PER_W )) W"
}

verify() {
    local seconds="$1"
    [[ "${seconds}" =~ ^[0-9]+$ ]] || die "--verify needs whole seconds"
    check_rapl
    local start now first_pl1 first_pl2 pl1 pl2 changed=0
    start="$(date +%s)"
    first_pl1="$(read_uw 0)"
    first_pl2="$(read_uw 1)"
    echo "verifying for ${seconds} s (start PL1=$(( first_pl1 / UW_PER_W )) W PL2=$(( first_pl2 / UW_PER_W )) W)"
    while :; do
        now="$(date +%s)"
        (( now - start >= seconds )) && break
        pl1="$(read_uw 0)"
        pl2="$(read_uw 1)"
        printf '%4ds  PL1=%s W  PL2=%s W  pkg=%s C\n' "$(( now - start ))" \
            "$(( pl1 / UW_PER_W ))" "$(( pl2 / UW_PER_W ))" "$(package_temp_c)"
        if [[ "${pl1}" != "${first_pl1}" || "${pl2}" != "${first_pl2}" ]]; then
            echo "CHANGED at $(( now - start )) s: PL1 ${first_pl1} -> ${pl1} uW, PL2 ${first_pl2} -> ${pl2} uW"
            changed=1
            first_pl1="${pl1}"
            first_pl2="${pl2}"
        fi
        sleep "${SAMPLE_INTERVAL_S}"
    done
    if (( changed )); then
        echo "RESULT: limits were changed during the window (thermald or another agent); the cap is NOT stable"
        return 2
    fi
    echo "RESULT: limits stayed constant for ${seconds} s"
}

main() {
    require_root
    case "${1:-}" in
        --verify) [[ $# -eq 2 ]] || die "usage: $0 --verify SECONDS"; verify "$2" ;;
        --restore) restore ;;
        -h|--help) sed -n '2,11p' "$0" ;;
        *) apply "${1:-${DEFAULT_PL1_W}}" "${2:-${DEFAULT_PL2_W}}" ;;
    esac
}

main "$@"
