# Decoder plugin contract

The definitions in `cellscan/decoders/base.py`,
`cellscan/model/cell_report.py` and `cellscan/model/survey_finding.py`
are the source of truth for these interfaces.
See [architecture](ARCHITECTURE.md) and [decoder behaviour](DECODERS.md).

## Required interface

```python
class DecoderPlugin(Protocol):
    technology: str

    def required_sample_rate(self, bandwidth_hz: float) -> float: ...
    def required_dwell_s(self, bandwidth_hz: float) -> float: ...
    def decode(self, capture: CaptureResult) -> list[CellReport]: ...
```

Register an instance with `cellscan.decoders.registry.register(plugin)`;
`get(technology)` retrieves it or raises `KeyError`. Registering the same
technology replaces the previous instance. The registry does not discover
third-party packages through entry points.

A plugin declares its required rate and dwell; callers ask the plugin rather
than maintaining a separate technology-to-rate or technology-to-dwell table.
The rate is in samples per second, bandwidth in Hz and dwell in seconds.
The CLI can accept an explicit duration override. Capture acceptance remains
the caller's responsibility; see [the capture gate](CAPTURE.md).

`decode` receives a `CaptureResult`, including paths to IQ and metadata,
applied rate, centre frequency, sample count and integrity flags. It returns
one report per detected cell per capture. Several cells sharing a carrier
must each become their own report: never select an argmax across cells.
An empty list is possible under the protocol. The current plugins also use
`unverified` placeholder reports for unsuccessful searches.

Unknown optional fields are `None` (JSON `null`), never guessed. Capture
assertions such as the requested band must not become decoded identity.
Technology-specific diagnostics belong in `extra`.

## CellReport

`CellReport` and its nested `Plmn` are frozen dataclasses. All fields below
are constructor arguments; there are no field defaults. `SCHEMA_VERSION`
is the string `"1.0"`. Changing the field set requires a schema-version
decision; adding technology-specific diagnostic keys uses `extra`.

| Field | Python type | Meaning |
| --- | --- | --- |
| `schema_version` | `str` | Record schema, currently `"1.0"` |
| `technology` | `str` | `"lte"`, `"gsm"`, `"wcdma"` or `"nr"` |
| `timestamp_utc` | `str` | ISO 8601 capture-start time from metadata |
| `centre_freq_hz` | `float` | Tuned centre frequency |
| `bandwidth_hz` | `float \| None` | Channel bandwidth, decoded where possible |
| `arfcn` | `int \| None` | EARFCN, GSM ARFCN, UARFCN or NR-ARFCN |
| `band` | `int \| None` | Operating band number when resolved |
| `cell_id` | `str \| None` | Technology-specific logical cell identity |
| `pci` | `int \| None` | Physical identity; WCDMA uses the primary scrambling code |
| `plmn` | `Plmn \| None` | MCC/MNC identity |
| `tac_lac` | `int \| None` | LTE/NR TAC or GSM/WCDMA LAC |
| `rssi_dbm` | `float \| None` | Capture-derived in-band power diagnostic |
| `rsrp_dbm` | `float \| None` | Decoder-provided RSRP when available |
| `rsrq_db` | `float \| None` | RSRQ; current plugins leave it null |
| `snr_db` | `float \| None` | Decoder-provided SNR when available |
| `decoder` | `str` | Decoder identifier/version string |
| `source` | `str` | Capture reference, normally `sigmf:<basename>` or `file:<basename>` |
| `confidence` | `str` | `"decoded"`, `"partial"` or `"unverified"` |
| `extra` | `dict[str, Any]` | Technology-specific fields and diagnostics |

`Plmn.mcc: str` holds three digits. `Plmn.mnc: str` holds two or three
digits; leading zeros are significant. `to_dict()` nests these as
`{"mcc": ..., "mnc": ...}` and preserves null PLMNs. `from_dict()` expects
the CellReport field set; it does not infer missing fields.

LTE and WCDMA use a 28-bit identity formatted as `0x` plus seven uppercase
hexadecimal digits. NR SIB1 uses `0x` plus nine uppercase hexadecimal digits
for the 36-bit identity. GSM uses decimal `"<LAC>-<CI>"`.
LTE PCI is 0–503; NR PCI is 0–1007; WCDMA's primary scrambling code is
0–511 and is identified by `extra.identifier_kind="primary_scrambling_code"`.
The dataclass itself does not range-check these values. GSM leaves `pci`
null and currently also leaves `extra.bsic` null.

The confidence vocabulary describes decoding progress:

- `decoded`: broadcast identity has been decoded through the technology's
  accepted CRC-checked path.
- `partial`: a cell is identified but full broadcast identity is unavailable,
  for example an NR MIB without SIB1 or a WCDMA scrambling code without all
  identity fields.
- `unverified`: the requested technology was assumed and the search produced
  no accepted cell decode.

These values are not probabilities or calibration claims. In particular,
WCDMA detection can produce a scrambling code before BCH identity decoding;
LTE's srsue path can return `decoded` with a null `cell_id` when the PLMN
line was parsed but the RRC identity dump was unavailable. Frequency-derived
channel numbers and capture diagnostics do not imply a decoded identity.
Power figures are uncalibrated; populated measurements carry
`extra.power_calibrated=false` in the current plugins.

## SurveyFinding

This separate frozen dataclass represents a survey candidate's outcome.
It does not extend CellReport's confidence vocabulary or schema.
`SURVEY_SCHEMA_VERSION` is `"1.0"`; the field is named
`survey_schema_version`, not `schema_version`.

| Field | Python type | Default / meaning |
| --- | --- | --- |
| `outcome` | `SurveyOutcome` | Required outcome enum |
| `timestamp_utc` | `str` | Required capture time, ISO 8601 |
| `centre_freq_hz` | `float` | Required raster-snapped candidate centre |
| `technology` | `str \| None` | `None`; classified technology if known |
| `tile_index` | `int \| None` | `None`; originating tile |
| `survey_schema_version` | `str` | `"1.0"` |
| `block_low_hz` | `float \| None` | `None`; occupied block lower edge |
| `block_high_hz` | `float \| None` | `None`; occupied block upper edge |
| `occupied_bandwidth_hz` | `float \| None` | `None`; measured occupied width |
| `peak_over_floor_db` | `float \| None` | `None`; peak relative to measured tile noise floor |
| `classifier_outcome` | `str \| None` | `None`; classifier verdict value |
| `surrogate_margin_db` | `float \| None` | `None`; winning classifier margin over its surrogate |
| `runner_up` | `str \| None` | `None`; competing classifier |
| `runner_up_margin_db` | `float \| None` | `None`; competing margin |
| `source` | `str \| None` | `None`; capture reference when available |
| `detail` | `dict[str, Any]` | New empty dict; diagnostics and provenance |

`SurveyOutcome` is a string enum with exactly five values:

- `decoded`, `partial`, `unverified`: reference an associated CellReport
  through the store's finding/observation relationships.
- `energy_no_match`: energy was detected but no technology matched; no
  decoder ran. `technology` must be null.
- `decode_failed`: a technology matched but decoding produced no CellReport;
  `technology` must be non-null. Dispatch also records acquisition/plugin
  failures with details.

The two technology constraints are checked in `__post_init__`.
`to_dict()` serialises `outcome` as its string value; `from_dict()` converts
it back to the enum. `finding_key` is a computed SHA-256 of the canonical
record content, not a dataclass field. The store scopes its import key to
the sweep and associated report. Row references are stored in SQLite,
not added as SurveyFinding fields.

## Optional classification hints

LTE and NR implement optional `hint_from_row(row)` and
`decode_with_hint(capture, hint)` methods. Callers check for these methods;
they are not required by `DecoderPlugin`. The first returns a small
technology-specific dictionary or `None`. The second may try a confirmed
classification hypothesis first, but must fall back to full search when
that attempt fails. A missing or unusable hint preserves normal decode
behaviour. A hint never replaces verification or changes the record schema.
