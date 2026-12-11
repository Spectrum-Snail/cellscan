#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build tools/nr_sib1_asn1 against the already-built srsRAN_4G submodule.
#
# M11 Stage E. The tool is a thin driver over srsRAN's TS 38.331 ASN.1
# (docs/NR_DECODER.md section 6.4); it links the static libraries
# scripts/build_srsran.sh already produced and does not rebuild srsRAN.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRSRAN="${ROOT}/external/srsRAN_4G"
BUILD="${SRSRAN}/build"
OUT="${ROOT}/build/nr_sib1_asn1"

for lib in \
  "${BUILD}/lib/src/asn1/librrc_nr_asn1.a" \
  "${BUILD}/lib/src/asn1/libasn1_utils.a" \
  "${BUILD}/lib/src/support/libsupport.a" \
  "${BUILD}/lib/src/srslog/libsrslog.a"; do
  if [[ ! -f "${lib}" ]]; then
    echo "missing ${lib} -- run scripts/build_srsran.sh first" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "${OUT}")"
g++ -std=c++14 -O2 \
  -I "${SRSRAN}/lib/include" \
  -I "${BUILD}/lib/include" \
  "${ROOT}/tools/nr_sib1_asn1/nr_sib1_asn1.cc" \
  -o "${OUT}" \
  "${BUILD}/lib/src/asn1/librrc_nr_asn1.a" \
  "${BUILD}/lib/src/asn1/libasn1_utils.a" \
  "${BUILD}/lib/src/support/libsupport.a" \
  "${BUILD}/lib/src/srslog/libsrslog.a" \
  -lpthread -lfmt

echo "built ${OUT}"
