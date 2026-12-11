# tests/data/lte_cellsearch -- fixtures for tools/lte_cellsearch_file

All synthetic. The two IQ fixtures are not stored: `tests/test_lte_cellsearch.py` generates
them at test time, quantises each to int16 pairs (`[I, Q]` per row) at the scale recorded in
`fixtures.json`, and recovers cf32 with `(q[:, 0] + 1j * q[:, 1]) / scale`. Each is 230400
samples (0.12 s) at exactly 1.92 MS/s, carrier at DC.

| Fixture | How it is made | Expected |
|---|---|---|
| `synthetic_6prb` | generated at test time: srsRAN `pdsch_enodeb -p 6 -c 101 -n 40 -l 0.5 -o file` (6 PRB, cell id 101, 1.92 MS/s), first 230400 samples, cached per test session; skipped if the binary is not built (`scripts/build_srsran.sh`) | One confirmed MIB: PCI 101, 6 PRB, 1 port, PHICH normal/1 |
| `noise_terminated` | generated at test time: numpy `default_rng(20261102)` complex Gaussian noise; its sha256 of the saved .npy is checked against `fixtures.json` | No PSS peak, no output |
| `two_cells.helper_stdout.jsonl` | schema sample, three candidate lines for PCI 99, 100 and 101 (two with a confirmed 50 PRB MIB); parsing tests only, not the output of any file here | -- |
| `noise_terminated.helper_stdout.jsonl` | empty helper stdout, read by a parsing test | -- |

No sha256 is recorded for `synthetic_6prb`. Its output depends on the FFTW wisdom in effect
(`~/.srsran_fftwisdom`), which changes last-bit rounding, so the test checks behaviour (the cell
is found, the helper is deterministic on the same file) rather than bytes. Only a 6 PRB signal can
be synthesised this way (`pdsch_enodeb` writes 11.52 and 23.04 MS/s for 50 and 100 PRB);
confirmation of a 50 PRB MIB is not covered by a public fixture.
