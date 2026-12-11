# NR native search fixtures

Each line follows the JSON schema emitted by `nr_ssb_windows_file`.

- `nr_ssb_windows_file_synthetic_5windows.jsonl` was generated from a
  synthetic input. Four CRC-passing windows identify PCIs 201, 202, 201
  and 100. The fifth payload fails MIB unpacking.
- `nr_ssb_windows_file_crc_ko_3windows.jsonl` is a hand-authored fixture with
  three failed CRCs and invented measurement diagnostics.
