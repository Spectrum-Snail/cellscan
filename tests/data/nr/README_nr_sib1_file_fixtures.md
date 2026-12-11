# `nr_sib1_file` fixtures (M14, docs/ARCHITECTURE.md D83)

Schema version 1 transcripts from synthetic signals, a synthetic timing fixture, and an upstream reference vector.

| Fixture | Source | Input | Status |
|---|---|---|---|
| `nr_sib1_file_refvector_decoded.jsonl` | `v1_refvector.jsonl` | srsRAN's own SI reference vector (PCI 500, slot-aligned mode) | decoded |
| `nr_sib1_file_synth_i11_decoded.jsonl` | `v2_i11.jsonl` | **SYNTHETIC** {30,30} index-11 signal from `gen_nr_sib1_synth` (PCI 257, k_SSB 6) | decoded, 2 TBs (sii 0 and 1) |
| `nr_sib1_file_synth_mib_only.jsonl` | `v3c_no_pdcch.jsonl` | SYNTHETIC, valid SSB, nothing in CORESET#0 | mib_only |
| `nr_sib1_file_synth_kssb31_no_type0_pdcch.jsonl` | `v3b_kssb31.jsonl` | SYNTHETIC, k_SSB 31 | no_type0_pdcch |
| `nr_sib1_file_synth_no_mib.jsonl` | `v3a_noise_only.jsonl` | SYNTHETIC noise only | no_mib |
| `nr_sib1_file_synth_unsupported_coreset0_table.jsonl` | `v2_i11_no_geometry.jsonl` | the i11 file searched without the explicit Table 13-4 row | unsupported_coreset0_table |
| `nr_sib1_file_MATLAB_oracle_30_30_decoded.jsonl` | `matlab_oracle/out_after_fix/M1a_k6.jsonl` | **MATLAB R2024a 5G Toolbox waveform** (`nrWaveformGenerator`; no srsRAN or project code; offline fixture generator only, not a dependency): {30,30} index 11, k_SSB 6, PCI 321 | decoded, 84-byte TB, 6 occurrences |
| `nr_sib1_file_mib_only_timing_track.jsonl` | a mib_only run with `--timing-track` | Hand-authored timing event and decoder diagnostics with invented values | mib_only (k_SSB 2, coreset0 0, barred) |
| `nr_sib1_file_DERIVED_truncated_no_summary.jsonl` | **DERIVED** by this project: `v2_i11.jsonl` with the final `summary` line removed | n/a | not tool output; a truncated stream the parser must refuse |

The synthetic fixtures show srsRAN's encoder agreeing with srsRAN's decoder plus the tool's own demodulator. They are
not measurements of any radio environment and must never be cited as one. No real NR SIB1 has been decoded.
