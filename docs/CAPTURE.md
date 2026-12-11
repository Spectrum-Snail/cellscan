# Capture and recording input

The capture API is `Capturer.capture(CaptureRequest) -> CaptureResult`.
See [architecture](ARCHITECTURE.md) for the registry and capability model,
and [the plugin contract](PLUGIN_CONTRACT.md) for decoder requirements.

## File backend

Prepare third-party SigMF with `cellscan import-sigmf`, then supply
`--input` to `lte`, `gsm`, `wcdma` or `nr`. The input can name either member
of a `.sigmf-meta` / `.sigmf-data` pair; both must exist.
`--input` selects `FileCapturer` directly and needs no radio backend setting.

The backend copies metadata to `<output-root>/file_input/` and symlinks the
data to the resolved source. It refuses existing staged paths and invalid
capture identifiers. Cleanup sees these staged paths, preserving the source.
Only `cf32_le` is decoded: one channel of interleaved little-endian float32
I/Q, eight bytes per complex sample.

The recording's applied rate and centre must match the request within 1 Hz.
File input never resamples to satisfy the plugin's declared input rate.
A recording shorter than the requested dwell produces a warning, rather
than being padded or rejected solely for length. File input has no survey
session implementation.

## Importing SigMF

```bash
cellscan import-sigmf recording.sigmf-meta \
  --assert-sample-rate 15.36e6 --output-dir imported
```

`--assert-sample-rate HZ` is an operator assertion, not a measurement.
Without it, import can succeed using `core:sample_rate`, but decoding rejects
the unverified rate. An assertion must agree with existing metadata; rate
and frequency disagreements greater than 1 Hz are refused.
Missing centre and capture time require `--assert-centre-freq HZ` and
`--assert-datetime ISO8601`. The importer never substitutes the current time
for a missing capture time. `--stem` sets the output name; the default is
`<source>.imported`. Existing output and source overwrites are refused.

The importer accepts single-channel `ci16_le` or `cf32_le`, one continuous
capture segment starting at sample zero, with no header/trailing bytes or
external `core:dataset`. It converts signed 16-bit I/Q to float32 using
32768 as full scale, or copies float32 samples. It does not resample.
It checks whole-sample file size, non-empty data and sample quality.
Non-finite samples and all-zero power fail quality. Integer input also fails
when more than 0.001 of complex samples have either component at absolute
value 32767 or above, or RMS is below -100 dBFS.
Float input has undefined full scale, so its
clipping and RMS-floor checks are not assessed; this is recorded in evidence.

Output metadata records `cellscan:import` (tool, import time, source name,
source datatype and source-data SHA-256) and `cellscan:assertions` (value,
flag, operator attribution and assertion time for supplied assertions).
Known source drop/instability values are preserved, including failures;
missing values remain null rather than becoming zero or stable.

CLI output reports get `extra.capture_provenance` with `backend`,
`source_name`, `rate_verified`, `rate_evidence`, `dropped_samples`,
`stream_stability` and `assertions`. Unknown counters are the string
`"unknown"` here. Recording report sources become `file:<basename>`.
The CLI warns that a cell not reported is no evidence of absence.

## UHD backend

```bash
pip install -e ".[uhd]"
export CELLSCAN_CAPTURE_BACKEND=uhd
export CELLSCAN_UHD_ARGS=''
```

The optional extra declares the Python UHD dependency. The UHD runtime,
device access and a working Python binding are also needed for live capture.
Set `CELLSCAN_UHD_ARGS` to the device argument string for your receiver;
an empty string uses UHD's default discovery. `CELLSCAN_UHD_ANTENNA` can
select the receive port; the backend default is `RX2`.

`UhdCapturer` launches `tools/uhd_capture.py`. Its hardware plan uses
12.5 MS/s for GSM/WCDMA and 25 MS/s otherwise, aligns the acquired count
to the rational conversion denominator and rounds dwell upwards as needed.
It gates the hardware capture before resampling, retains the hardware source,
then gates the derived capture and checks its delivered rate and centre.
`UhdSession` provides persistent acquisition for survey requests.

The capture tool reads back rate, tuning, gain and clock information;
records drops, stream errors and timing; and writes SigMF plus an atomic
result JSON. `uhd:` metadata carries device-specific readbacks such as gain,
RF/DSP tuning, LO lock and master-clock rate. These are acquisition
diagnostics, not broadcast identity.

## Metadata read by cellscan

`cellscan/capture/sigmf.py` reads the following fields. Required fields refer
to its prepared-capture reader; the importer accepts less complete source
metadata and writes the prepared shape.

| Section | Keys | Use |
| --- | --- | --- |
| `global` | `core:datatype` | Sample representation |
| `captures[0]` | `core:frequency`, `core:datetime` | Centre and capture timestamp |
| `global` | `ota:sample_count`, `ota:requested_sample_rate_hz`, `ota:actual_sample_rate_hz`, `ota:actual_rate_verified`, `ota:selected_decimation` | Required sample-count/rate result |
| `global` | `ota:receiver_mode` | Backend receiver-mode check |
| `annotations[0]` | `ota:quality_passed`, `ota:dropped_sample_count`, `ota:stream_unstable` | Required integrity fields; counters may explicitly be null for recordings |
| `global` | `ota:capture_backend` | Gate capability selection; absent means the `ota` backend, which is not included in this repository |
| `global` | `ota:actual_rate_evidence` | Provenance text |
| `global` | `ota:reference_level_readback_dbm`, `ota:reference_level_verified` | Optional reference-level diagnostics; legacy defaults are 0.0 and true |
| `annotations[0]` | `ota:rms_dbfs` | Optional in-band power diagnostic |
| `global` | `ota:requested_dwell_s`, `ota:capture_start_utc`, `ota:capture_completion_utc`, `ota:capture_elapsed_s`, `ota:requested_sample_count`, `ota:capture_timing_valid`, `ota:capture_timing_rejection_reason`, `ota:stream_operations` | Optional in the reader; live acceptance requires timing evidence |
| `global` | `cellscan:import`, `cellscan:assertions` | Recording provenance |
| `global` | `cellscan:iq_deleted` | Deliberate IQ deletion marker |
| `global` | `cellscan:resample_ratio` | Adjust expected derived sample count |

The importer additionally reads `core:sample_rate`, `core:version`,
`core:hw`, `core:num_channels`, `core:dataset`, `core:metadata_only`,
`core:trailing_bytes`, capture `core:sample_start` and `core:header_bytes`,
and source drop/stability annotations. Imported output also writes
`ota:clipping_ratio`, `ota:peak_dbfs` and `ota:quality_evidence` as quality
diagnostics; these are not substitutes for `ota:quality_passed`.

`read_rssi_dbm` adds annotation RMS to a reference-level readback only when
both exist. UHD deliberately omits that reference-level key, so this RSSI
is null for its captures. Such a sum is uncalibrated wherever available.

## Acceptance gate

The backend named in `ota:capture_backend` must be available. The applied
rate must be verified and quality must pass. Known dropped samples must be
zero and known stream instability must be false. Unknown drop/stability
values pass only for recording capabilities and remain marked unknown.
The required receiver mode, if configured by the backend, must match.

Live captures additionally require dwell/start/completion/elapsed/count and
timing-valid metadata. Elapsed time must be at least 75% of the requested
dwell, dwell must be positive and elapsed time non-negative; a false timing
flag rejects the capture. The SigMF reader independently checks IQ byte
size and requested versus returned counts, accounting for a recorded
resampling ratio. Missing/truncated IQ is an integrity failure.
Rejected captures are reported with reasons and never decoded.
`decode_rejection_reason` exposes a narrower integrity-only check for
consumers that do not own receiver-mode/timing validation.

## Standalone capture and resampling tools

The capture tool's help lists these options:

```text
--args ARGS --centre-freq CENTRE_FREQ --rate RATE --gain GAIN
--duration DURATION --antenna ANTENNA --output-stem OUTPUT_STEM
--result-json RESULT_JSON --technology TECHNOLOGY --dwell-s DWELL_S
--session --result-fd RESULT_FD
```

Example using a legal hardware rate; substitute your recording parameters:

```bash
python tools/uhd_capture.py --args "$CELLSCAN_UHD_ARGS" \
  --centre-freq 900e6 --rate 12.5e6 --gain 20 --duration 10 \
  --antenna RX2 --output-stem capture --result-json capture.result.json \
  --technology gsm --dwell-s 10
```

The result is at the hardware rate. Decoder input requirements still apply.
The resampling tool's actual CLI is:

```text
resample_capture.py [-h] (--target-rate TARGET_RATE | --up UP)
                    [--down DOWN] [-o OUTPUT] meta
```

```bash
python tools/resample_capture.py capture.sigmf-meta --target-rate 23.04e6
python tools/resample_capture.py capture.sigmf-meta --up 3 --down 4
```

Those are alternative invocations; choose a ratio suitable for the source.
`-o` / `--output` sets the output metadata path. The tool writes a derived
SigMF pair and resampling provenance. Resampling cannot establish that the
original rate assertion was true. The UHD backend calls the tool's
`resample_recording` API, which preserves verification status and refuses
existing output. This acquisition conversion is separate from file input's
requirement to arrive at the declared decoder rate.
