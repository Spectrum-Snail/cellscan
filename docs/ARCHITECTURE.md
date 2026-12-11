# Architecture

cellscan connects capture, decoder plugins and persistent reporting.
The CLI is in `cellscan/cli.py`; supporting executable drivers live under
`tools/`. See [the plugin contract](PLUGIN_CONTRACT.md),
[capture](CAPTURE.md) and [decoders](DECODERS.md).

## Capture boundary

`cellscan/capture/base.py` defines `Capturer.capture(request) -> CaptureResult`.
`CaptureRequest` carries the requested centre, bandwidth, rate, dwell, gain,
band, antenna, environment, session/location/capture identifiers, output root
and technology. `CaptureResult` describes the delivered files and applied
parameters, integrity flags, sample count and optional acquisition timing.

`cellscan/capture/registry.py` lazily constructs one-shot capturers and
context-managed sessions. It registers `uhd` and `file`, and an `ota`
backend only when its implementation is installed (it is not included in
this repository). Explicit selection uses `CELLSCAN_CAPTURE_BACKEND`.
Without a configured backend, live capture fails with a selection error.
`--input` explicitly selects `file` regardless of that environment setting.
The file backend has no persistent session and cannot run a survey.

`DeviceCapabilities` in `cellscan/capture/capabilities.py` is immutable
backend data: tuning limits, legal rates, survey rate/gain ladders, useful
bandwidth fraction, default gains, clock-spur information, required receiver
mode and whether the source is a recording. Additional fields describe
survey passband, gain reuse, radio CPU reservations and capture process
names. Consumers request capabilities from the registry; cellular raster
and bandwidth constants live separately under `cellscan/model/`.

The UHD implementation drives `tools/uhd_capture.py`, captures at a legal
hardware rate and rationally resamples to the requested decoder rate when
necessary. `UhdSession` keeps a capture process/device session open across
requests. The file implementation stages metadata and a symlink to source
IQ, then verifies the existing recording without acquisition.

## Metadata and acceptance

`cellscan/capture/sigmf.py` reads SigMF metadata independently of acceptance
policy. It detects missing data, size/count mismatches and malformed
metadata. `capture/gate.py` then resolves rules from the backend named in
the capture, rather than the process's current configuration.
Rate verification, quality, drops and stream stability are checked before
decode. Live acquisition also requires valid timing and receiver mode.
Recordings may have unknown drop/stability counters, explicitly preserved
as unknown; they still require an asserted rate and passing quality.

`CaptureRejected` carries the parsed result and a reason. CLI handlers log
that reason and return without decoding. `CaptureError` represents hard
failures such as execution errors or missing usable output.
Retention operates on captured/staged paths; the source recording used by
the file backend is protected by staging.

## Decoder boundary

`DecoderPlugin` declares technology, required sample rate, required dwell
and `decode(CaptureResult) -> list[CellReport]`. The decoder registry holds
instances by technology. Single-frequency CLI commands and survey dispatch
ask plugins for their requirements. Optional LTE/NR classification hints
can change search order, with fallback when the hinted search fails.

LTE and NR helpers link srsRAN_4G libraries; GSM runs `grgsm_decode`.
WCDMA uses an in-process detection and BCH/system-information chain, with
`pycrate` for its precompiled RRC3G definitions. The Python orchestrator does not
implement LTE/NR turbo or LDPC decoding or their ASN.1 codecs.
Each detected cell gets its own record, including cells on a shared carrier.

## Survey stages

`cellscan survey` calls the stage tools' `main()` functions with constructed
arguments. It is a live-receiver workflow; stored intermediate products
support offline classification and resume, not a file-input survey mode.

| Stage | Implementation | Behaviour and products |
| --- | --- | --- |
| 0: sweep | `tools/survey_sweep.py`, `survey/band_plan.py`, `survey/psd.py` | Plan backend-limited tiles, capture each dwell, back off gain for clipping, retain Welch PSD `.npz` files and a summary; delete tile IQ after PSD processing |
| A: occupancy | `tools/survey_occupancy.py mask`, `survey/noise_floor.py`, `survey/occupancy.py` | Estimate percentile or OS-CFAR noise floor, threshold a mean/max PSD trace, mask artefacts and dilate occupied blocks; write masks and `blocks.jsonl` |
| B: hypotheses | `survey/hypotheses.py`, `survey/targeted.py` | Stitch occupied blocks, intersect technology band/raster rules, generate candidate hypotheses and plan affordable targeted captures |
| C: capture/classify | `tools/survey_classify_capture.py`, `tools/survey_classify.py`, `survey/classify.py` | Capture blocks, channelise and test distinct technology/centre pairs, apply confirmation paths, write a capture manifest and `scores.jsonl` |
| E: dispatch | `tools/survey_dispatch_capture.py`, `survey/dispatch.py` | Convert unmatched/ambiguous candidates to findings; ask registered plugins for targeted decode requirements, acquire/decode and import results |

Stage B is shared arithmetic used by the capture/classify tools, not a
separate CLI subprocess. Classification combines GSM FCCH, LTE search/MIB,
WCDMA synchronisation/scrambling-code and NR SSB/MIB evidence with surrogate
comparisons and confirmation. Classifier outcomes include `classified`,
`unclassified` and `ambiguous`; these are distinct from report confidence.

Stage E can reuse retained classification IQ for LTE; targeted acquisition
and decoding are otherwise dispatched through capture sessions and plugins.
Unclassified or ambiguous candidates do not trigger a decoder.
Every returned CellReport follows the ordinary store import path; dispatch
preserves multiple reports instead of reducing a carrier to one winner.
Empty decoder output and acquisition failures retain diagnostic findings.

Classification can overlap targeted capture and, once Stage C releases the
receiver, Stage E. A per-block feed publishes classified rows in order.
Worker counts, CPU placement, thermal/power preflight and disk checks are
managed by CLI options and modules under `cellscan/survey/`.
Run records, stage-status files, capture-manifest completion information,
dispatch checkpoints and coverage-loss records preserve progress/failures.
`--resume` requires an explicit output directory and checks reusable stage
state; Stage E retains its row/cluster checkpoint mechanism.

## Store, sinks and report

`cellscan/sinks/jsonl.py` appends one JSON object per report.
`cellscan/sinks/sqlite.py` appends reports to `cell_reports`, flattening PLMN
to `plmn_mcc`/`plmn_mnc` and encoding `extra` as JSON text.

`cellscan/store.py` additionally maintains `cells`, `observations`, `sweeps`
and `survey_findings`. It resolves cells first by technology/PLMN/cell ID,
then by technology/centre/PCI. A weak identity can be promoted when a strong
identity arrives. Frequency alone is never a cell key; reports with neither
identity nor PCI remain observations without an invented cell. Content
hashes make observation and finding imports idempotent.

`cellscan import` reads CellReport JSONL into this store. `cellscan report`
uses `cellscan/report.py` to render a text report of stored cells and
undecoded survey findings, with optional operator-label data and coverage
information from a survey PSD summary. `--sweep-id` restricts the undecoded
finding sections. `--output` writes the report to a file; otherwise it goes
to standard output. Schema details are in [PLUGIN_CONTRACT.md](PLUGIN_CONTRACT.md).
