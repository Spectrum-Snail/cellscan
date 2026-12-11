# Decoder implementations

cellscan drives external decoders and in-repo helpers, then normalises
their results into [CellReport](PLUGIN_CONTRACT.md). Unknown values remain
null. A configured band is capture provenance, never decoded identity.
See [capture](CAPTURE.md) for input-rate and integrity requirements.

## Builds

Run `scripts/build_srsran.sh` first. It fetches srsRAN_4G into
`external/srsRAN_4G`, checks out
`6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16`, and runs CMake and make in
its `build/` directory. It installs nothing and lets CMake detect optional
components. An existing source archive is accepted only with the matching
`.cellscan_srsran_commit` marker.

| Script | Built output / purpose |
| --- | --- |
| `scripts/build_lte_cellsearch_file.sh` | `build/lte_cellsearch_file/lte_cellsearch_file`, LTE search/MIB helper |
| `scripts/build_lte_sib1_file.sh` | `build/lte_sib1_file/lte_sib1_file`, LTE MIB/SIB1 helper |
| `scripts/build_gen_lte_sib1_synth.sh` | `build/lte_sib1_file/gen_lte_sib1_synth`, test-only SIB1 payload fixture generator |
| `scripts/build_nr_ssb_windows_file.sh` | `build/nr_ssb_windows_file/nr_ssb_windows_file`, many-window SSB/MIB helper |
| `scripts/build_nr_sib1_file.sh` | `build/nr_sib1_file/nr_sib1_file` and `gen_nr_sib1_synth` beside it |
| `scripts/build_nr_sib1_asn1.sh` | `build/nr_sib1_asn1`, NR ASN.1 driver |
| `scripts/build_grgsm.sh` | Builds gr-gsm separately; prints manual installation steps |

The LTE/NR helpers link existing static srsRAN libraries rather than
rebuilding the dependency. Their CMake files require FFTW and, for the LTE
SIB1 helper, crypto/SCTP libraries; the ASN.1 build script also links fmt.
The gr-gsm script is explicitly **untested** as a fresh-machine build route.
A distribution package providing `grgsm_decode` is another installation
route. Python WCDMA code needs no C/C++ helper build; it uses the Python
dependencies declared in `pyproject.toml`.

## LTE

`cellscan/decoders/lte/plugin.py` uses the thin decoder path by default in
the single-frequency CLI. It searches with `tools/lte_cellsearch_file`,
through `cellscan/survey/lte_cellsearch.py`, and runs
`tools/lte_sib1_file` per MIB-confirmed candidate PCI. If every candidate
does not decode, it falls back to `srsue`. `--no-thin-decoder` selects
the srsue path directly. The srsue runner uses a generated configuration
and file RF input, captures logs/metrics and stops at its decode markers
or timeout. Binaries are built by the scripts above and the srsRAN build.

Channel search/MIB supplies PCI, PRB-derived bandwidth and diagnostics
such as ports, cyclic prefix and frequency offset. Accepted SIB1 supplies
PLMN, TAC and the 28-bit cell identity. EARFCN and band are resolved from
the capture centre using model tables, not the operator's band assertion.
Semantic and consistency checks can withhold contradictory/impossible
identity while retaining diagnostic evidence.

The srsue parser can fill `rsrp_dbm` and `snr_db` from its metrics CSV.
The thin report path leaves both null. `rsrq_db` is always null.
RSSI comes only from capture metadata when the required inputs exist and
is uncalibrated. `cell_id` can remain null even after a PLMN line if the
RRC debug identity dump is missing. MIB without SIB1 is partial; no
accepted cell produces an unverified report with null identity fields.
The cell-search helper alone cannot fill PLMN, TAC or cell ID.

The plugin declares a 10 s dwell. Its requested sample rates are:

| Requested bandwidth | Declared capture rate |
| --- | --- |
| 1.4 MHz | 1.92 MS/s |
| 3 MHz | 3.84 MS/s |
| 5 MHz | 7.68 MS/s |
| 10 MHz | 15.36 MS/s |
| 15 MHz | 30.72 MS/s |
| 20 MHz | 30.72 MS/s |

The 75-PRB decode rate is 23.04 MS/s. The LTE plugin can make a derived
resample for this case after discovering the actual PRB count. File input
must still match the plugin's declared capture rate at entry; that backend
does not automatically convert arbitrary recordings.

## GSM

`cellscan/decoders/gsm/plugin.py` runs gr-gsm's `grgsm_decode` through
`grgsm_runner.py` and parses CRC-accepted RR frames from its output.
It retains stdout/stderr and run counters as diagnostic artifacts.
The declared input rate is 1.92 MS/s and dwell is 10 s; gr-gsm performs
its own internal rate conversion.

SI3 fills PLMN, LAC and the cell ID string `<LAC>-<CI>` with `decoded`
confidence. Other accepted RR frames without SI3 produce `partial`;
no accepted RR frames produce `unverified`. Known GSM channel spacing is
reported as 200 kHz when frames are decoded; without them bandwidth is
null. ARFCN and a GSM band label are resolved from centre frequency.
The label goes in `extra.gsm_band`; numeric `band`, `pci`, `extra.bsic`,
RSRP, RSRQ and SNR remain null. RSSI is metadata-derived if available.
The current wrapper produces one report from a tuned GSM run.

## WCDMA / HSPA

`cellscan/decoders/wcdma/plugin.py` runs in-process, importing Stage A
analysis from `tools/wcdma_spike.py` and support from
`tools/wcdma_ssch_spike.py`. The chain estimates frequency offset and
slot timing, resolves S-SCH/frame timing and code groups, and confirms
primary scrambling codes through CPICH. Each detected code gets its own
report. Detection uses a fixed initial analysis window; identity extraction
uses the longer available capture.

The in-repo chain performs timing tracking, optional fine CFO estimation,
P-CCPCH despreading, BCH convolutional decoding/CRC checks, system-information
reassembly and SIB collection. `rrc_asn1.py` uses the separately installed pycrate RRC3G module
to decode WCDMA broadcast messages. This is separate from LTE/NR's
srsRAN ASN.1 implementation. `tools/wcdma_stage_e.py` is a diagnostic
driver for the timing-tracked identity path, not a subprocess the plugin
launches.

The declared input rate is 7.68 MS/s and dwell is 3 s. A detected cell
gets nominal 5 MHz bandwidth and its primary scrambling code in `pci`,
tagged by `extra.identifier_kind`. UARFCN and band are resolved from centre.
Decoded system information can fill PLMN, LAC and 28-bit cell identity;
`decoded` requires all three. Otherwise a detected code remains partial,
with any available identity fields preserved. No cell produces an
unverified report with null identity and bandwidth. RSRP, RSRQ and SNR
remain null; RSSI is available only from suitable capture metadata.

## NR

`cellscan/decoders/nr/plugin.py` searches SSB windows using srsRAN's
`ssb_file_test`, built at
`external/srsRAN_4G/build/lib/src/phy/sync/test/ssb_file_test`.
Search tries the configured SSB subcarrier spacing or 30 then 15 kHz,
and duplex hypotheses. Each distinct CRC-confirmed PCI gets a report.
MIB fields, window counts, payload and search diagnostics go in `extra`.
Conflicting static MIB fields across windows are recorded as disagreements.

`tools/nr_ssb_windows_file` optionally processes many windows in one native
process instead of invoking the stock test per window, with fallback to
the stock path. The optional reduced-first search uses native-window
evidence and retains full-search fallback. Survey enables native windows
by default; the bare plugin's defaults are separate from CLI defaults.

MIB-only decode is partial: it fills PCI and MIB diagnostics but leaves
PLMN, TAC and cell ID null. The declared MIB-only input rate is 15.36 MS/s.
NR-ARFCN is resolved from centre when possible. Numeric band, channel
bandwidth, RSRP, RSRQ and SNR remain null; RSSI is metadata-derived if
available. No accepted MIB yields an unverified placeholder.

The SIB1 path runs `tools/nr_sib1_file` once per confirmed PCI and sends
accepted transport-block payloads through `tools/nr_sib1_asn1`.
Only a CRC-passing PDSCH parsed as SIB1 with an MCC and accepted identity
can fill PLMN, TAC and the 36-bit cell ID and promote confidence to decoded.
Failure, unsupported configuration, absent SIB1 or disagreement leaves the
MIB report intact with SIB1 diagnostics and null unavailable identity.
The SIB1 path declares 30.72 MS/s; both NR paths declare a 5 s dwell.

`cellscan nr` enables SIB1 by default; `--no-sib1` selects MIB only.
Survey SIB1 is off by default and enabled with `--nr-sib1`.
NR SIB1 has only been decoded from synthetic signals and srsRAN's
reference vector. The fixtures under `tests/data/nr/` and their README
files record those tool-output paths; they do not establish live recall.
