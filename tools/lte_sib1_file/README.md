# tools/lte_sib1_file

File-based LTE **MIB + SIB1** decoder on srsRAN_4G's own libraries. It is glue
only: callback-mode `srsran_ue_sync` (PCI locked) ->
`srsran_ue_mib` -> `srsran_ue_dl` (configured from the decoded MIB) ->
`srsran_ue_dl_find_and_decode` (SI-RNTI, subframe 5 of even SFNs) ->
`asn1::rrc::bcch_dl_sch_msg_s::unpack`. It contains no turbo/convolutional
decoder and no ASN.1 unpacker, does not use `srsue`, and starts no threads.
The Python side (parser, runner, `CellReport` field mapping) is
`cellscan/decoders/lte/sib1_tool.py`. **It is wired into `LtePlugin` only behind
`LtePlugin(thin_decoder=True)`. The `LtePlugin` constructor default stays off
(a bare `LtePlugin()` is the srsue path), but `cellscan survey
--lte-thin-decoder`, `tools/survey_dispatch_capture.py --lte-thin-decoder` and
`cellscan lte --thin-decoder` select this path; `--no-lte-thin-decoder` /
`--no-thin-decoder` select srsue only.**

## Build

```bash
scripts/build_srsran.sh              # once: the static srsRAN libraries (not rebuilt here)
scripts/build_lte_sib1_file.sh       # -> build/lte_sib1_file/lte_sib1_file (git-ignored)
```

Needs `libfftw3f`, `libmbedcrypto`, `libsctp` (already srsRAN dependencies).
Compile flags and static-library link order follow srsRAN's own
`rrc_asn1_decoder` target. `-march=native` ties the binary to the CPU that
built it.

## Usage

```
lte_sib1_file --input FILE.cf32 --rate HZ --pci N --prb N
              [--frame-type fdd|tdd] [--cfo-hz F] [--max-frames N]
              [--harq-combine] [--min-sss-ratio R] [--verbose]
lte_sib1_file --warmup --prb N [--frame-type fdd|tdd]
```

* One invocation = one (file, PCI) hypothesis. Several cells on one carrier are
  several invocations, each reported separately (CLAUDE.md rule 11); there is no
  choice between PCIs anywhere. A repeated `--pci` is a usage error.
* `--rate` must equal the standard rate for `--prb`: 1.92 / 3.84 / 7.68 / 15.36 /
  23.04 / 30.72 MS/s for 6 / 15 / 25 / 50 / 75 / 100 PRB. A 15 MHz (75 PRB) cell
  therefore needs the 23.04 MS/s file the plugin's existing resample step makes;
  at 30.72 MS/s with `--prb 100` every MIB of a 75 PRB cell is rejected
  (reported, never repaired).
* `--frame-type` defaults to `fdd`. `--cfo-hz` seeds the CFO estimate (as
  srsue's `sync.cc` does for a hinted search). `--max-frames` stops after N
  aligned radio frames.
* `--harq-combine` (default off): srsRAN's own softbuffer keeps
  accumulating across the SIB1 transmissions of one 80 ms window (window index =
  the tool's SFN / 8) instead of being reset at every DCI hit
  (`ue_dl.c:1481`). It is reset at a window change, on a loss of sync and when
  the transport block size changes, and once a window has produced a CRC pass
  its remaining occasions are not PDSCH-decoded (srsue's `dl_harq.cc` treats a
  repeat of an acknowledged TB as a duplicate). Implementation: the same public
  library calls as `srsran_ue_dl_find_and_decode` (`ue_dl.c:1410-1516`), in the
  same order, so only the reset is conditional; no decoder code is added.
  Window length and RV order (SFN mod 8 = 0, 2, 4, 6 -> RV 0, 2, 3, 1) are the
  library's (`ue_dl.c:1476-1480`, `dl_harq.cc new_grant_dl`); the spec clauses
  (TS 36.331 section 5.2.1.2, TS 36.321 section 5.3.1) are `TODO(spec)`, not
  read in this repository.
* `--min-sss-ratio R` (default 0 = disabled): after `ue_sync` accepts a
  PSS lock, the tool reads the library's own SSS correlation ratio
  (`sfind.sss_corr`) and, if it is below `R`, returns `ue_sync` to its find
  state. Applies to every acquisition, including a re-lock after a loss of sync.
  `R` must be finite and non-negative.
* `--warmup` plans every FFT a decode of that N_RB needs, with no IQ, and exits
  (see FFTW below).
* Exit status: `0` whenever the file was processed to a stop, whatever the result
  (clean EOF, `max_frames`, a `sync_error`, ...); `2` usage error (a `bad_args`
  summary is still printed when the rate and PRB disagree); `3` I/O or library
  initialisation error (`io_error` / `init_failed` summary). A decode that finds
  nothing exits 0.

## Output (schema version 1)

One JSON object per line on stdout, in this order. A field the tool did not
decode is `null`, never a default (CLAUDE.md rule 8). Non-finite floats are
printed as `null`.

| event | when | fields |
|---|---|---|
| `start` | first line | `schema`, `tool`, `pci`, `prb`, `rate_hz`, `frame_type`, `cfo_hint_hz`, `max_frames`, `warmup`; with the option on only: `harq_combine` (true), `min_sss_ratio` |
| `mib` | each accepted MIB (first 32; count in summary) | `index` (CRC-pass number), `sfn`, `prb`, `ports`, `phich_length`, `phich_resources`, `cfo_hz`, `sample_offset`, `sf0_start_sample`, `snr_db`, `sfn_checked` |
| `mib_rejected` | each CRC pass the gate refused (first 32; count in summary) | the `mib` fields except `sfn_checked`, plus `violations` |
| `sib1_attempt` | each SIB1 occasion tried (first 16; count in summary) | `index`, `sfn`, `dci_found`, `rv`, `mcs`, `tbs`, `crc_ok` (null unless a DCI was found), `snr_db` |
| `sib1` | first sight of each **distinct** CRC-24-passing, unpacked SIB1 payload | `occasion_index`, `sfn`, `rv`, `plmns[]` (`mcc`, `mnc`, `mcc_present`, `reserved_for_operator`), `tac`, `cell_identity` (integer, 28 bit), `cell_barred`, `intra_freq_reselection`, `freq_band_indicator`, `tdd_cfg` (`sf_assignment`, `special_sf_patterns`, or null), `payload_hex` |
| `summary` | last line | `schema`, `pci`, `prb`, `rate_hz`, `frame_type`, `exit_reason`, counts (`subframes_read`, `aligned_subframes`, `sync_losses`, `mib_attempts`, `mib_crc_pass`, `mib_accepted`, `mib_rejected`, `mib_rejected_by_code{}`, `mib_sfn_agreements`, `mib_confirmed`, `sib1_attempts`, `dci_found`, `pdsch_crc_pass`, `sib1_unpacked`, `other_bcch`, `unpack_fail`), `mib` (first accepted MIB, or null), `sib1_payloads[]` (`payload_hex`, `count`, `first_sfn`), `*_suppressed` counts, `distinct_sib1_payloads`, `sib1_payloads_dropped`, `first_sf0_start_sample`, `elapsed_s`, `peak_rss_kb`; with the option on only: `sib1_windows_attempted`, `sib1_windows_crc_pass` (`--harq-combine`: 80 ms windows with at least one SIB1 attempt / at least one CRC pass), `sync_locks_rejected` (`--min-sss-ratio`) |

With both options off the schema version stays 1 and option-specific fields are absent.

`exit_reason` is one of `eof`, `max_frames`, `sync_error`, `mib_error`,
`ue_dl_init_failed` (processed), `bad_args`, `io_error`, `init_failed` (fatal,
summary then carries only `detail`), or `warmup`. The cap on event lines keeps a
10 s file's output to tens of kilobytes; every count in the summary is complete,
and `*_suppressed` says how many lines were dropped. Everything except
`elapsed_s` and `peak_rss_kb` is a pure function of the input bytes (given the
frozen FFTW wisdom).

### MIB gate (false CRC passes)

`srsran_pbch_decode` makes up to ~90 CRC-16 attempts per radio frame, so a
PCI hypothesis that is not on the carrier yields a legal-looking MIB roughly
can yield a legal-looking MIB. Each CRC
pass is therefore gated. A pass that fails is emitted as `mib_rejected` with
**every** violated code, never touches the SFN tracker, the `ue_dl`
configuration or the accepted counters, and never ends the run (the study's
first probe aborted a good run on one: `probe/superseded_v1/`):

| code | meaning |
|---|---|
| `dl_prb_not_mib_encodable` | dl-Bandwidth not in {6, 15, 25, 50, 75, 100} (srsRAN unpacks the two unencodable codepoints to 125/150) |
| `prb_ne_file_rate` | the MIB's PRB differs from `--prb` (the file's rate) |
| `n_ports_not_pbch_crc_mask` | antenna ports not in {1, 2, 4} |
| `config_inconsistent` | ports/PHICH/PRB differ from the first accepted MIB |
| `sfn_inconsistent` | the MIB's SFN differs from the SFN counted forward from an earlier accepted MIB (only checked while sync has not been lost) |

(`pci_out_of_range` is also checked by the Python wrapper; the tool takes its PCI from the
command line and refuses an out-of-range one as a usage error, so only the
Python side can raise it.) `mib_confirmed` is true when at least one later MIB
landed on exactly the SFN counted forward from an earlier one
(`mib_sfn_agreements > 0`). A single accepted MIB is **not**
confirmed; the Python mapping reports it `unverified` unless a SIB1 also passed
CRC-24.

**Known limitation, stated so it is not rediscovered.** The first MIB that
clears the per-pass checks becomes the reference for `config_inconsistent` and
`sfn_inconsistent`, and `ue_dl` is built from it (the library ignores a second
`set_cell` with the same PCI). If that first pass were itself a false one on a
carrier that does have the cell, later genuine MIBs would be rejected against
it, and the run would end `mib_confirmed: false` with a pile of rejections in
the output: a loud false negative, never a false positive. Not observed on any
of the 44 (file, PCI) pairs of the study; accepting it keeps the SIB1 occasion
count of a good run identical to the probe's.

## Quirks of the library this tool works around

1. `srsran_ue_dl_set_cell()` ignores a second call with the same PCI, so `ue_dl`
   is built once, after the first accepted MIB; later MIBs that disagree are
   rejected.
2. `pdsch_ue` never feeds the MIB's PHICH/ports to `ue_dl`; this tool does.
3. CRC-16 false passes are routine (gate above).
4. The file rate must equal `srsran_symbol_sz(prb) * 15 kHz` and
   `srsran_use_standard_symbol_size(true)` must be set before any init (our
   build has `USE_LTE_RATES=OFF`); 75 PRB needs 23.04 MS/s.
5. PCI-locked `ue_sync` decides subframe 0 versus 5 from an SSS correlation ratio
   that is not checked against N_ID^(1), and tracks on the PSS only (N_ID^(2)).
   Cells sharing N_ID^(2) on one carrier are not separated, and a weak cell can
   fail to lock at the wide rate. `--min-sss-ratio` lets callers reject
   acquisitions whose SSS correlation ratio is below a chosen threshold.
6. `ue_sync.frame_number` is not set from the MIB; the tool counts its own SFN
   (MIB SFN + `sfn_offset`, +1 at each subframe 0) and invalidates it on loss of
   sync.
7. Packaging: the C PHY headers need `extern "C"`; the `ASN1` srslog logger must
   be silenced (its backend is never started); the receive callback is also
   called with NULL buffers when `ue_sync` discards samples and must skip, not
   copy.
8. The library resets the softbuffer on every DCI hit, so by default there is no
   HARQ combining across the 4 repetitions and weak cells pass CRC-24 on only
   8-14% of occasions (three weak cells on three carriers). `--harq-combine`
   `--harq-combine` enables combining within the SIB1 transmission window.
9. TDD: the library blind-searches the PHICH `mi` before the first SIB1; after
   the first SIB1 the tool hands `tdd_cfg` to PHY as srsue's `rrc.cc` does.
10. Non-normal PHICH, 1-port cells, extended CP and MBSFN are not supported.
    The tool assumes normal CP.

## FFTW determinism

`lib/src/phy/dft/dft_fftw.c` always plans with `FFTW_MEASURE` (no switch), reads
`$HOME/.srsran_fftwisdom` from a constructor before `main`, and from a
destructor after `main` opens it `"w"` (truncating) and exports to it. FFTW_MEASURE
times candidate plans, so independently measuring processes can choose
different plans and differ in the last bits (observed with `srsue`). The tool
cannot be told to skip this, and `external/` is out of scope, so the **Python
runner** controls it from outside (`cellscan/decoders/lte/sib1_tool.py`):

* `ensure_frozen_wisdom()` runs `--warmup` once per N_RB (twice, to check the
  set is complete) in a private `HOME`, then freezes the wisdom under
  `$CELLSCAN_LTE_SIB1_STATE_DIR` (default `build/lte_sib1_file/state/`,
  git-ignored), keyed on a CPU fingerprint **and the FFTW library version** the
  binary loads (the `fftwf_version` string of the `libfftw3f` that `ldd` resolves,
  read with `ctypes`; falling back to that library's real path, size and mtime,
  then to the literal `"unknown"` with a logged warning). A different CPU or an
  upgraded libfftw3f re-warms; a `wisdom.frozen.json` without `fftw_version` is
  invalid. A library rebuilt in place under the same version string and path is
  not noticed -- delete the state directory then.
* Every decode runs with `HOME` = a fresh private directory holding a copy of the
  frozen wisdom, deleted afterwards. The frozen copy and the operator's real
  `~/.srsran_fftwisdom` are never written; concurrent decodes cannot race on the
  exit-time truncation.
* If a run's exit-time wisdom differs in **size** from the frozen file the run
  planned something not pre-measured; `Sib1ToolResult.wisdom_extended` says so.

Running the binary by hand without a private `HOME` uses and rewrites
`~/.srsran_fftwisdom` like every srsRAN tool does.

*Deterministic:* identical bytes + identical frozen wisdom + this binary + this
CPU give a byte-identical event stream except `elapsed_s` and `peak_rss_kb`.
*Not deterministic / not claimed:* a different CPU or libfftw3f may freeze
different plans. The build and wisdom location are implementation choices.

## Tests

`tests/test_lte_sib1_tool.py` and `tests/test_lte_sib1_tool_m21_3.py` exercise
the parser, domain validation, field mapping, and runner with a fake executable.
The checked-in JSONL fixtures are synthetic test fixtures, not recordings from
radio captures. An optional integration test needs a built binary and separate
IQ input and skips when either is absent.
