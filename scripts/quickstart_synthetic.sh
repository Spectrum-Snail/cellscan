#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Quickstart: generate -> import -> decode, with no radio.
#
# 1. Generate a SYNTHETIC NR recording with srsRAN's own transmit functions
#    (build/nr_sib1_file/gen_nr_sib1_synth, scripts/build_nr_sib1_file.sh).
#    Its identity is srsRAN's test network (PLMN 001-01, TAC 100, NCI 0x001234501),
#    not an observed network. A decode shows only that srsRAN's encoder and decoder
#    agree with each other and with this project's glue.
# 2. Import it with `cellscan import-sigmf`, asserting the sample rate, centre and
#    time the generator did not write into a SigMF header (rule 3: never assumed,
#    recorded as an operator assertion).
# 3. Decode it with `cellscan nr --input`, which runs the NR MIB and SIB1 path.
#
# usage: scripts/quickstart_synthetic.sh [OUT_DIR]     (default ./quickstart_out)
#
# Writes only under OUT_DIR. Nothing under ota_dataset/, survey_out/ or evidence_corpus/
# is read or written. Needs no hardware and no network.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-./quickstart_out}"
OUT="$(mkdir -p "${OUT}" && cd "${OUT}" && pwd)"

# Radio-free NR parameters. The plugin with --sib1 declares 30.72 MS/s and recordings
# are never resampled, so the recording must be generated at exactly that rate.
SAMPLE_RATE_HZ="30.72e6"
CENTRE_HZ="2640.00e6"
STEM="synth_nr"

GEN="${ROOT}/build/nr_sib1_file/gen_nr_sib1_synth"
SIB1="${ROOT}/build/nr_sib1_file/nr_sib1_file"
ASN1="${ROOT}/build/nr_sib1_asn1"
SSB_TEST="${ROOT}/external/srsRAN_4G/build/lib/src/phy/sync/test/ssb_file_test"

require() {
  local path="$1" script="$2" what="$3"
  if [[ ! -x "${path}" ]]; then
    echo "quickstart: ${what} is not built: ${path}" >&2
    echo "quickstart: build it with ${script}" >&2
    exit 1
  fi
}
require "${GEN}" "scripts/build_nr_sib1_file.sh" "the synthetic generator gen_nr_sib1_synth"
require "${SIB1}" "scripts/build_nr_sib1_file.sh" "the SIB1 tool nr_sib1_file"
require "${ASN1}" "scripts/build_nr_sib1_asn1.sh" "the SIB1 ASN.1 helper nr_sib1_asn1"
if [[ ! -x "${SSB_TEST}" ]]; then
  echo "quickstart: srsRAN's ssb_file_test is not built: ${SSB_TEST}" >&2
  echo "quickstart: build srsRAN with scripts/build_srsran.sh" >&2
  exit 1
fi

# Use the project venv when present (the documented setup), else python3 on PATH.
if [[ -n "${CELLSCAN_PYTHON:-}" ]]; then
  PY="${CELLSCAN_PYTHON}"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
else
  PY="python3"
fi
if ! (cd "${ROOT}" && "${PY}" -c 'import cellscan.cli') >/dev/null 2>&1; then
  echo "quickstart: cannot import cellscan with ${PY}; run scripts/setup_dev.sh or set CELLSCAN_PYTHON" >&2
  exit 1
fi
cellscan() { (cd "${ROOT}" && "${PY}" -m cellscan.cli "$@"); }

REC_DIR="${OUT}/recording"
IMPORT_DIR="${OUT}/imported"
WORK_DIR="${OUT}/work"
mkdir -p "${REC_DIR}" "${IMPORT_DIR}" "${WORK_DIR}"

# 1. Generate. The generator writes samples only; the minimal SigMF header below
#    carries the datatype and no rate, centre or time, so import-sigmf must be told them.
echo "quickstart: 1/3 generate synthetic NR SIB1 recording -> ${REC_DIR}"
"${GEN}" -o "${REC_DIR}/${STEM}.sigmf-data" -r "${SAMPLE_RATE_HZ}" -f "${CENTRE_HZ}" -F "${CENTRE_HZ}" \
  --ssb-scs 30 --pdcch-scs 30 --pattern C --pci 257 --ssb-idx 1 --k-ssb 6 \
  --frames 6 --delay 5321 --cfo-hz 350 --n0-db -62 --ncrb 100 \
  --coreset0-idx 11 --coreset0-nrb 48 --coreset0-nsymb 1 --coreset0-offset-rb 14 \
  >"${REC_DIR}/generator.log" 2>&1 || {
    echo "quickstart: generator failed; see ${REC_DIR}/generator.log" >&2
    exit 1
  }
cat >"${REC_DIR}/${STEM}.sigmf-meta" <<'EOF'
{
  "global": {
    "core:datatype": "cf32_le",
    "core:version": "1.0.0"
  },
  "captures": [
    {"core:sample_start": 0}
  ],
  "annotations": []
}
EOF

# 2. Import. The generation time is the only time available, so it is asserted as such.
echo "quickstart: 2/3 import with cellscan import-sigmf -> ${IMPORT_DIR}"
GEN_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cellscan import-sigmf "${REC_DIR}/${STEM}.sigmf-meta" \
  --assert-sample-rate "${SAMPLE_RATE_HZ}" \
  --assert-centre-freq "${CENTRE_HZ}" \
  --assert-datetime "${GEN_TIME}" \
  --output-dir "${IMPORT_DIR}"
IMPORTED_META="${IMPORT_DIR}/${STEM}.imported.sigmf-meta"

# 3. Decode. Output stays under OUT_DIR, never the default cellscan_output.* in the repo.
echo "quickstart: 3/3 decode with cellscan nr --input"
# Start from empty sinks so a re-run does not append to an earlier report.
rm -f "${OUT}/cells.jsonl" "${OUT}/cells.sqlite3"
cellscan nr --centre-freq "${CENTRE_HZ}" --input "${IMPORTED_META}" \
  --output "${OUT}/cells.jsonl" \
  --sqlite-output "${OUT}/cells.sqlite3" \
  --output-root "${WORK_DIR}"

echo "quickstart: done. Cell report: ${OUT}/cells.jsonl"
echo "quickstart: identity is srsRAN's test network (PLMN 001-01, TAC 100), synthetic, not an observed network."
