# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - unreleased

### Added
- First public release.
- SigMF recording input (`import-sigmf`, `--input`).
- Live USRP capture through UHD.
- GSM, WCDMA, and LTE decoding via gr-gsm and srsRAN_4G.
- NR MIB-level identification with an optional SIB1 path.
- Survey mode.
- Synthetic test fixtures.

### Known limitations
- NR SIB1 has not been decoded from a real cell.
- Survey recall varies between runs and is not a complete picture of the radio environment.
