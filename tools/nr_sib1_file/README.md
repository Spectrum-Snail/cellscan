# tools/nr_sib1_file

File-based NR SSB/MIB lock, Type0-PDCCH blind search and SI-RNTI PDSCH decode
on srsRAN_4G's own PHY library. Its job ends at "CRC-passing DL-SCH transport
block bytes, as hex, and how they were found". PLMN, TAC and the 36-bit NCI
come from `tools/nr_sib1_asn1` (hex in, strict JSON out) and `cellscan/decoders/nr/sib1.py::parse_sib1_json`.

Build: `scripts/build_nr_sib1_file.sh` -> `build/nr_sib1_file/nr_sib1_file` (and the test-only generator
`build/nr_sib1_file/gen_nr_sib1_synth`). Nothing under `external/` is touched; srsRAN is linked, not rebuilt.

## What srsRAN does and what this file does

srsRAN (library calls, nothing re-implemented): `srsran_ssb_csi_search` / `srsran_ssb_search` /
`srsran_pbch_msg_nr_mib_unpack` (PCI, MIB, SSB index, half-frame bit, SFN, CFO); `srsran_coreset_zero` /
`srsran_coreset0_ssb_offset` (TS 38.213 Tables 13-1..13-3); `srsran_ue_dl_nr_find_dl_dci` (PDCCH DMRS estimate,
polar decode, CRC, SI-RNTI 0xFFFF, DCI 1_0); `srsran_ra_dl_dci_to_grant_nr`; `srsran_ue_dl_nr_decode_pdsch`
(DMRS, LDPC, CRC). No LDPC/polar decoder and no ASN.1 unpacker is in this tool.

This tool's own glue: the SSB-window loop, the placement of CORESET#0 in frequency, the frequency shift and CFO
correction of each slot, the slot timing derived from the SSB, and a per-symbol FFT (`demod_slot`). The FFT is
written here because srsRAN's `ue_dl_nr` front-end (`srsran_ofdm_rx_sf`) is a 15 kHz LTE-style subframe: long cyclic
prefix on symbols 0 and 7 of 14, phase compensation at `symbol_sz * 15 kHz`. It cannot demodulate a 30 kHz NR slot,
which has the long prefix on symbol 0 only (TS 38.211 clause 5.3.1). The layout is checked against srsRAN's own
`srsran_symbol_offset_s` at start-up and the demodulator reproduces srsRAN's reference vector at 15 kHz.

## CLI

```
nr_sib1_file -i file.cf32 -r srate_hz -f capture_centre_hz -F ssb_centre_hz [options]
  -s 15|30            SSB subcarrier spacing kHz (default 30)
  -p A|B|C            SS block pattern case (default C)
  -d tdd|fdd          duplex (default tdd)
  -I pci              only lock on an SSB with this PCI
  --pdcch-scs 15|30   PDCCH/common SCS override (default: the MIB's subCarrierSpacingCommon)
  --coreset0-nrb N --coreset0-nsymb N --coreset0-offset-rb N
                      explicit CORESET#0 row (all three or none); needed for {30,30} kHz, which srsRAN lacks
  --parity auto|0|1   15 kHz CRB / 30 kHz RB grid parity hypothesis (default auto)
  --max-frames N      radio frames swept (default 32); every slot of every frame is searched
  --max-windows N     SSB search windows (25 ms each) before giving up (default: whole file)
  --epre-thr-dbfs X   PDCCH DMRS EPRE threshold (default -80, srsRAN's)
  --slot-aligned      skip SSB search; file is slot-aligned and carrier-centred
      --carrier-prb N --pci N (--coreset0-idx N | explicit row) [--slot-index N] [--slots N] [--typea-pos 2|3]
  -v                  srsRAN verbosity
```

Exit status: 0 whenever the file was processed (whatever the result), 2 argument error, 3 I/O or initialisation error.

## Output (one JSON object per line, schema_version 1)

* `start` -- parameters, `file_samples`, `first_symbol_assumed: 0`, `mux_pattern_assumed: 1`.
* `mib` -- the locked SSB: `window`, `start_sample`, `t_offset`, `pci`, `ssb_idx`, `hrf`, `sfn`, `k_ssb`,
  `scs_common_khz`, `dmrs_typeA_pos`, `coreset0_idx`, `ss0_idx`, `cell_barred`, `intra_freq_reselection`, `spare`,
  `first_symbol_l`, `frame_start_sample`, `mib_windows_crc_ok`, `cfo_hz`, `snr_db`, `rsrp_db`.
* `coreset0` -- the geometry searched: `source` (`srsran_table` or `explicit`), `n_rb`, `n_symb`, `offset_rb`
  (Table 13-x), SCS pair, `parity`, `virtual_carrier_prb`, `symbol_size`, `coreset_offset_in_virtual_carrier_rb`,
  `virtual_carrier_centre_hz`, `coreset_lowest_rb_hz`, `k_ssb`, `first_symbol_assumed`.
* `dci` -- every DCI whose PDCCH CRC passed: `parity`, `slot` (in frame), `sfn`, `sii`, `mcs`, `rv`, `freq_alloc`,
  `time_alloc`, `tbs_bytes`, `outcome` (`pdsch_crc_ok`, `pdsch_crc_fail`, `pdsch_error`, `grant_invalid`,
  `pdsch_crc_ok_all_zero`), `pdsch_evm`, PDCCH aggregation level / CCE / DMRS correlation, `srsran_dci` (srsRAN's
  own text), `payload_hex` when the PDSCH CRC passed. At most 256 are printed; the counters are complete.
* `tb` -- every distinct CRC-passing transport block (a payload is never chosen): `index`, `tbs_bytes`,
  `occurrences`, `first_sfn`, `first_slot`, `sii` (0: SIB1, 1: other SI -- from the DCI, not verified),
  `parity`, `payload_hex`.
* `summary` (always last) -- `status` and counters: `slots_searched`, `dci_crc_pass_candidates`, `dci_found`,
  `grant_invalid`, `pdsch_crc_pass`, `pdsch_crc_fail`, `pdsch_decode_error`, `pdsch_crc_ok_all_zero`, `distinct_tbs`,
  `mib_windows_crc_ok`, `elapsed_s`, `detail`.

`status`: `decoded` (>= 1 PDSCH CRC pass), `dci_only` (DCI CRC passed, no PDSCH CRC pass), `mib_only` (MIB locked,
no DCI), `no_type0_pdcch` (k_SSB > 23), `no_mib`, `unsupported_coreset0_table`, `unsupported_sample_rate`,
`coreset_outside_capture`, `no_slots`. An argument error exits 2 without a summary.

## Method and limits

* Gate: no Type0-PDCCH CORESET exists in FR1 when k_SSB > 23 (TS 38.213 clause 13, `TODO(spec)`: not in the repository).
* Placement: lowest SSB subcarrier = `ssb_hz - 120*scs_ssb`; `crb0 = ssb_low - k_SSB*15 kHz`; the common RB
  overlapping the SSB's first RB is `floor((ssb_low - grid)/(12*scs_pdcch))`; the CORESET starts `offset_rb` RBs below
  it. srsRAN's pointA form is the same arithmetic. For a 30 kHz CORESET numerology the 30 kHz RB boundary is either
  `crb0` (parity 0) or 180 kHz above it (parity 1) depending on the parity of offsetToPointA, which is not in the MIB;
  both are tried (parity 1 only if parity 0 produced no DCI). `TODO(spec)`: TS 38.211 clauses 4.4.4.2 / 7.4.3.1.
* Timing: the SSB gives the PSS symbol start (`t_offset`); the frame start is that minus the symbol offset of the
  candidate's first symbol and 5 ms if the half-frame bit is set. All slots of `--max-frames` frames from the first
  frame boundary are swept; the PDCCH CRC, not Table 13-11, is the gate. The first sample of the file need not
  be slot-aligned. No sample-clock drift correction: a long file drifts (about 0.7 us over 5 s for 0.14 ppm).
* First symbol: srsRAN's PDCCH code starts a CORESET at symbol 0 of the slot (`pdcch_nr.c`, `dmrs_pdcch.c`). A Type0
  occurrence that starts at another symbol (some searchSpaceZero indices) is not searched. Multiplexing pattern 1 only
  (the only one with FR1 <= 30 kHz); srsRAN's PDSCH time-domain table is Default A. FR2 is not supported.
* Sample rates: `rate/scs_pdcch` must be one of 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096 (a multiple
  of 128 for the integer cyclic prefix) and the CORESET must fit in +/-48 % of the capture bandwidth; otherwise
  `unsupported_sample_rate` / `coreset_outside_capture`. No resampling is done: the virtual carrier is sized so that
  srsRAN's symbol size equals the file's.
* The cell in the capture is not tracked across slots beyond the one CFO value of the SSB lock.
* Synthetic validation (`gen_nr_sib1_synth`) only shows that srsRAN's encoder and
  decoder agree with each other and with this tool's placement, timing and demodulation glue; it does not
  demonstrate performance on over-the-air captures.

## Optional additions (schema_version stays 1)

Default behavior and output are unchanged except for the additional summary keys described below.

* `--corr-thr X` -- PDCCH DMRS normalised-correlation gate. srsRAN skips a candidate BEFORE polar decoding when
  `norm_corr < pdcch_dmrs_corr_thr` (`ue_dl_nr.c`, after skipping `norm_corr` not `isnormal` and `epre_dBfs < epre_thr`).
  Default is srsRAN's 0.5; because `isnormal(0)` is false, 0 also means the default. A negative value (use `-1`) disables the
  gate in practice (`norm_corr` is a power ratio >= 0; a candidate with `norm_corr` exactly 0 is still skipped as invalid).
  With the gate off every examined candidate is polar-decoded and the 24-bit CRC is the only gate, so chance passes become
  possible: expect about `pdcch_polar_decoded / 2^24` of them; judge a lone pass by `grant_invalid`, `pdsch_crc_*` and
  `pdcch_dmrs_norm_corr`.
* Summary keys (always present): `pdcch_candidates_examined`, `pdcch_skipped_invalid_measure`, `pdcch_skipped_epre`,
  `pdcch_skipped_corr`, `pdcch_polar_decoded`, `pdcch_crc_passed`, `pdcch_corr_thr_effective`, `pdcch_epre_thr_dbfs`, and
  `norm_corr_{max,p99,median}`, `epre_dbfs_{max,p99,median}` (all examined candidates, null if none). srsRAN keeps no counters;
  these classify `ue_dl.pdcch_info[]` (each examined candidate's `measure`) with srsRAN's own tests in its order.
* `--timing-track` (default off) -- sample-clock drift. Every 25 ms window of the whole file goes through
  `srsran_ssb_csi_search`; detections of the locked PCI give `d = t - t_lock`, reduced modulo the assumed 20 ms SSB period
  (`TODO(spec)`: periodicity not in the repository) to a residual; detections > 100 us from the median residual are dropped,
  the rest are fitted with a line (3-sigma clipping), and only its slope is used: frame k starts at
  `nominal + slope*(nominal - t_lock)`. Absolute frame/slot/SFN numbering stays anchored on the CRC-valid MIB window; the sweep
  already starts at the first frame boundary of the file (before the lock window) and covers frames before and after it.
  Adds an event `{"event":"timing_track","enabled","windows","detections","inliers","slope_ppm","residual_sigma_samples",
  "walk_samples_over_file"}`. Needs >= 10 inliers, otherwise `enabled:false` and nominal timing. CFO stays the single value of
  the lock.
* `--parity auto` now stops after the first hypothesis only if that hypothesis gave a CRC-passing PDSCH (before: any DCI CRC
  pass), so a chance DCI cannot suppress the second placement.
* `start` event: optional `mix_residual_hz`, present only when nonzero. `srsran_ssb_set_cfg` rejects an SSB that is not an exact
  multiple of the SSB SCS from the capture centre; the tool now mixes `exp(-j 2 pi r n / rate)` into every read, with
  `r = (ssb - centre) - round((ssb - centre)/scs)*scs`, and moves its internal capture centre by `r` (the same trick as
  `cellscan/decoders/nr/plugin.py _mixed_copy`). All absolute frequencies keep their meaning. Search mode only.
* Fix: the MIB's dmrs-TypeA-Position is now also set on the PDSCH DMRS configuration (`pdsch_cfg.dmrs.typeA_pos`);
  `srsran_ra_dl_dci_to_grant_nr` leaves it at pos2. Other MIB-derived configuration checked field by field: `dci_cfg`
  (coreset0_bw, initial/active BWP sizes), `coreset` (all fields set by `srsran_coreset_zero` / `fill_coreset0`),
  `search_space` (type, format 1_0, candidates), `hl.typeA_pos`, the DMRS `type/additional_pos/length/reference_point_k_rb/scrambling`
  (set by srsRAN's `ra_dl_dmrs`), MCS table (default 64QAM, as for SI-RNTI), `carrier` (pci, scs, nof_prb); `ss0_idx`,
  `cell_barred` and `intra_freq_reselection` are reported only.
* `TODO(spec)`: MIB `cellBarred` {barred, notBarred} and `intraFreqReselection` {allowed, notAllowed} are read as srsRAN reads them
  (raw bit 0 = barred / allowed); TS 38.331 clause text not in the repository. The tool reports them and does not act on them.
* Generator (`gen_nr_sib1_synth`): `--typea-pos 2|3`, `--clock-ppm X`, `--ctrl-gain-db X`.

## Additional options: occasion profile, forced-DCI soft combining, assumed MIB

All opt-in; defaults and default output unchanged.

* `--assume-mib pci=N,k_ssb=N,scs_common=15|30[,typea_pos=2|3]` with `--assume-lfirst L` (default 2): used only when no PBCH CRC
  lock exists (`--max-windows 0` forces this path). The PSS times of that PCI from `srsran_ssb_csi_search` over every 25 ms window give
  the timing model (same fit as `--timing-track`, which this implies); the SSB candidate is unknown, so the PSS is assumed to be
  symbol `L` of the half frame (Case C 30 kHz: 2, 8, 16, 22; only `L` modulo 14 and the slot it falls in matter). The frame
  phase is therefore known only up to a whole number of slots and up to the SFN parity; SFN numbering starts at 0 on the SSB frame. The
  `mib` event gains `"assumed":true,"assumed_l_first":L`; CFO is taken as 0. A wrong `L` (not slot-aligned with the truth) gives no
  PDCCH peak.
* `--occasion-profile` (status `profile`): no blind search. For every slot phase `p = (SFN mod 2)*slots_per_frame + slot` (40 phases at
  30 kHz) it accumulates, from srsRAN's own `srsran_dmrs_pdcch_get_measure`, the DMRS `norm_corr` of the AL8 candidate at CCE 0 and the
  AL4 candidates at CCE 0 and 4 (`L` is the log2 of the CCE count in srsRAN: AL8 is L=3), the AL8 EPRE, and the mean energy per RE in
  the CORESET symbols and in symbols 2..13 over the first 8 RBs, relative to the median over all slots. One `profile` event: 40
  `rows`, and `peaks` = the argmax phase per metric with `z_vs_other_phases = (peak - mean(others))/std(others)` over the other 39 phases.
  `--profile-dump P` adds `profile_occasions`: `[sfn, al8_corr, al4_cce0_corr, al4_cce4_corr]` for every occasion of phase P.
  A frame/slot grid with correct timing is needed (use `--timing-track`); correlation falls to the floor beyond about +/-100 samples of
  timing error at 30.72 MS/s (debug environment variable `NR_SIB1_DEBUG_SHIFT` adds a sample
  offset to every frame start and exists only for that sweep).
* `--force-dci f_alloc=N,t_alloc=N,vrb=N,mcs=N,rv=N,sii=N --force-phase P[,P...]`: no PDCCH search. At every occasion of the listed phases
  the grant is built with `srsran_ra_dl_dci_to_grant_nr` and decoded with `srsran_ue_dl_nr_decode_pdsch`, with the soft-buffer NOT
  reset between occasions. From the srsRAN source: `ldpc_rm.c bit_selection_rm_rx_c` adds each received LLR to the per-code-block buffer
  (saturating at +-63, int8) and `sch_nr.c` decodes from that buffer; `srsran_softbuffer_rx_reset` zeroes it. Nine independent
  soft-buffers run side by side, one per RV hypothesis: `h0_rv0`; `h1_cycle0231_align0..3` (RV 0,2,3,1 per occasion at each of 4
  alignments); `h2_cycle03_align0..1`; `h2_cycle02_align0..1`. At a CRC pass the first set is recorded and the buffer reset; the second,
  disjoint set (occasions after the first pass) must reproduce the same payload (`reproduced`). Events: `force_summary`
  (occasions, trials, `tb_crc_bits`, `expected_chance_passes_lower_bound` = trials / 2^CRC bits, per-hypothesis passes), `tb_combined`
  (hypothesis, phases, `occasions_combined`, `trials_to_first_pass`, first/last sfn, `payload_hex`, `reproduced`, second set fields).
  Statuses (only under these flags): `decoded_combined` (some hypothesis reproduced its payload), `combined_unconfirmed` (CRC passes,
  none reproduced), `combined_none`.
  * `--force-min-corr X`: combine only occasions whose AL8/CCE0 DMRS correlation is >= X (others are not counted as occasions).
  * `--force-no-combine`: reset before every occasion (single-shot control).
  * **The TB CRC is 16 bits when TBS <= 3824 bits** (24 bits above): a trial passes by chance with probability of the order of
    2^-16 per CRC check, and the LDPC decoder checks the CRC at every iteration, so the true chance rate is a multiple of
    `trials / 2^16`. A single CRC pass is therefore not a decode; only an identical payload reproduced from a disjoint set counts, and
    even that is not proof; synthetic controls should exercise this path.
  * The int8 saturating accumulation limits the benefit of combining many weak occasions: LLRs of a weak signal are large after
    quantisation relative to the +-63 cap, so combining behaves like a short moving average, not like an unbounded sum.
  * SIB1 content changes only at modification-period boundaries, so combining occasions over a 5 - 20 s file is legitimate in principle
    (`TODO(spec)`: TS 38.331 / TS 38.213 clause text not in the repository).
* `--search-rnti HEX --search-rnti-type si|p`: RNTI and type of the blind search (default FFFF / si; `FFFE` / `p` uses search space type 2).
  Only the DCI CRC outcome is meaningful for `p` (srsRAN has no P-RNTI time-domain row, so grants are `grant_invalid`).
* `TODO(spec)`: the monitoring-occasion arithmetic used in the report (TS 38.213 Table 13-11, index 4: O=5, M=1, first symbol 0;
  `n0 = (O*2^mu + floor(i*M)) mod N_slot`, `SFN mod 2 = floor((O*2^mu + floor(i*M))/N_slot) mod 2`) is recalled, not in the repository.
