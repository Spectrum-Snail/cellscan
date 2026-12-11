#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Targeted re-capture and decode, dispatched through the registry.

Requires the OTA backend's receiver for every `classified` candidate; `unclassified` and
`ambiguous` ones need no hardware at all.

Reads Stage C's `scores.jsonl` (`tools/survey_classify.py`) and Stage A's
`blocks.jsonl` (`tools/survey_occupancy.py mask`), and for every candidate
centre:

* `unclassified` / `ambiguous` -> an `energy_no_match` `SurveyFinding`, no
  capture taken. Timestamp and provenance come from the classification
  capture's own metadata, read from `--session-dir`'s manifest.
* `classified` -> `cellscan.survey.dispatch.plan_recapture()` asks the
  technology's *registered* plugin what it needs (docs/ARCHITECTURE.md D24);
  this file never names a technology to decide a rate or a dwell. A fresh
  capture is then tuned exactly to the **candidate** centre -- not the
  block's broad classification tune -- at that rate and dwell, and the
  plugin's own `decode()` runs. Zero `CellReport`s -> `decode_failed`,
  carrying the classifier's surrogate margin. One or more -> one
  `SurveyFinding` per `CellReport` (no argmax), through the same
  `cellscan.store.import_report()` path a single-frequency CLI run uses.
  A technology with no registered plugin (confirmed true for NR,
  docs/PLUGIN_CONTRACT.md §6) also becomes `decode_failed`, with the reason
  recorded in `detail` rather than silently skipped.

No DSP changes here: this drives the registry and the store, nothing else.

Usage:
    python tools/survey_dispatch_capture.py \\
        --scores survey_out/SESSION/scores.jsonl \\
        --masks-dir survey_out/MASKS \\
        --session-dir survey_out/SESSION \\
        --sweep-id SWEEP --sqlite-output cellscan_output.sqlite3
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import multiprocessing
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest, Capturer
from cellscan.capture.registry import ota_default_binary_path as default_binary_path
from cellscan.capture.registry import available_backends, device_capabilities, open_session
from cellscan.capture.retention import delete_all_iq
from cellscan.capture.sigmf import read_capture_datetime_utc
from cellscan.survey import cpu_policy, disk_floor
from cellscan.cli import _DEFAULT_GAIN_DB, _DEFAULT_GSM_GAIN_DB
from cellscan.decoders.gsm import register_plugin as register_gsm_plugin
from cellscan.decoders.lte import plugin as lte_plugin
from cellscan.decoders.lte import register_plugin as register_lte_plugin
from cellscan.decoders.nr import register_plugin as register_nr_plugin
from cellscan.decoders.registry import get as get_plugin
from cellscan.decoders.wcdma import register_plugin as register_wcdma_plugin
from cellscan.model.gsm_constants import CHANNEL_SPACING_HZ as GSM_CHANNEL_SPACING_HZ
from cellscan.model.lte_constants import LTE_PRB_TO_BANDWIDTH_HZ, bandwidth_for_prb
from cellscan.model.cell_report import CellReport
from cellscan.model.survey_finding import Sweep, SurveyFinding, SurveyOutcome
from cellscan.store import (
    Location,
    finish_sweep,
    import_finding,
    import_findings_batch,
    open_store,
    start_sweep,
)
from cellscan.survey.dispatch import (
    NoDecoderRegistered,
    neighbour_skipped_finding,
    bandwidth_for_candidate,
    decode_failed_finding,
    energy_no_match_finding,
    findings_for_reports,
    plan_recapture,
)
from cellscan.survey.hypotheses import blocks_from_jsonl, hypotheses_for_blocks, stitch_blocks
from cellscan.survey.targeted import passband_hz, productive_blocks
from cellscan.survey.lte_localize import (
    MEMBER_TIMEOUT_S,
    ConfirmedLteCarrier,
    LocalizationResult,
    confirmed_span_covering,
    localize_candidate,
)
from tools.lte_candidate_pipeline import CLUSTER_GAP_HZ

logger = logging.getLogger("cellscan.survey.dispatch_capture")

# Same per-technology gain defaults `cellscan.cli`'s single-frequency
# subcommands use, imported rather than restated, so a targeted re-capture
# and `cellscan <tech> --centre-freq <candidate>` are as directly comparable
# as ROADMAP.md M15 Stage E task 6 asks for. Not a rate or a dwell -- the
# plugin declares those (docs/ARCHITECTURE.md D24) -- gain was never part of
# that gap and stays a driver-level choice, same as it always has been.
_GAIN_DB_BY_TECHNOLOGY = {"gsm": _DEFAULT_GSM_GAIN_DB}
_DEFAULT_TECHNOLOGY_GAIN_DB = _DEFAULT_GAIN_DB

LABEL = "ambiguous"
BAND = "unknown"
ANTENNA = "unknown"
ENVIRONMENT = "indoor"


class TechnologySessionPool:
    """At most one `PersistentOtaCapturer` open at a time, reused across
    consecutive rows of the same technology and swapped out (closed, then a
    fresh one opened) the moment the requested technology changes.

    **Found 2026-09-10, hardware-reproduced twice**: the OTA backend's receiver is a
    single-owner USB device enforced by process lifetime (CLAUDE.md §4,
    "There is no live mode"). An earlier version of this class kept one
    `PersistentOtaCapturer` per technology alive *simultaneously* -- opened
    lazily, never closed until the whole dispatch run ended -- on the theory
    that `--stdin-session`'s technology-per-process constraint
    (docs/CAPTURE_INTERFACE.md §14) makes one session per technology the
    natural unit. That is true for a *single* technology; it silently broke
    the single-owner invariant the moment a run touched a second one, which
    a real multi-technology survey always does. Reproduced directly against
    real hardware with two concurrently-open `--stdin-session` processes:
    the session opened first captures normally throughout: the session
    opened second while the first is still streaming gets `main/reflevel`
    write failures and its `captureBurst()` calls time out completely empty
    after `kBurstWaitTimeout` (30 s), surfacing as the OTA capture tool's
    `"receiver returned an incorrect sample count"` -- exactly the error a
    live `cellscan survey` hit for every WCDMA candidate in
    one live sweep (three technologies dispatched, WCDMA's session
    opened after another technology's was already streaming). No changes to
    the OTA capture tool source were needed or made -- it behaved correctly
    (a device already streaming to one process cannot also stream to a
    second); the bug was this class assuming concurrent sessions were safe.

    A session switch costs a full close+reopen (the same cost single-shot
    mode always paid per capture), so `main()` groups rows by technology
    before dispatch to minimize how often that happens -- this class stays
    correct regardless of row order, that grouping is purely a speed
    optimization on top of it.

    A session's base `--sample-rate`/`--bandwidth`/`--gain`/`--duration` are
    seeded from whichever request happens to open it; they only matter for
    passing the subprocess's own startup argument validation, since every
    `capture()` call sends its request's own values explicitly regardless
    (docs/CAPTURE_INTERFACE.md §12/§14's per-line fallback is never actually
    relied on here).
    """

    def __init__(self, *, binary_path: Path | None, session_id: str, output_root: Path,
                 stage_c_captures: list[dict[str, Any]] | None = None) -> None:
        self._binary_path = binary_path
        self._session_id = session_id
        self._output_root = output_root
        self._session: Capturer | None = None
        self._session_technology: str | None = None
        self.stage_c_captures = stage_c_captures or []

    def capture(self, request: CaptureRequest):
        if self._session is None or self._session_technology != request.technology:
            self._close_current()
            session = open_session(
                binary_path=self._binary_path,
                technology=request.technology,
                session_id=self._session_id,
                location_id=request.location_id,
                band=request.band,
                antenna=request.antenna,
                environment=request.environment,
                output_root=self._output_root,
                sample_rate_hz=request.sample_rate_hz,
                bandwidth_hz=request.bandwidth_hz,
                gain_db=request.gain_db,
                duration_s=request.duration_s,
            )
            session.__enter__()  # opens the subprocess; matching close() below
            self._session = session
            self._session_technology = request.technology
            logger.info("opened persistent session for technology=%s", request.technology)
        return self._session.capture(request)

    def _close_current(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
            self._session_technology = None

    def close_all(self) -> None:
        """Closes the open session, if any. Always safe to call, including
        after an exception mid-dispatch -- a crashed run must never leave an
        SDR session open and locked. Named `close_all` (not `close`) to keep
        `main()`'s call site unchanged; only ever at most one session is
        open now, never several to unwind."""
        self._close_current()


# ---------------------------------------------------------------------------
# M17 task 4: decode workers
# ---------------------------------------------------------------------------
#
# Stage E used to run `plugin.decode()` inline, on the same thread that owns
# the radio session, so the OTA backend's receiver sat idle for the whole of every decode. The
# measured cost of that is not small: a WCDMA row took ~100 s end to end for a
# 3 s dwell (docs/SURVEY.md, finding timestamps 15:16:38 -> 15:18:30 ->
# 15:20:09), and profiling put essentially all of it in the decoder
# (docs/WCDMA_DECODER.md §13.4), not in the capture.
#
# Decode is moved to a `ProcessPoolExecutor`. It has to be processes rather
# than threads: the decoders are NumPy-heavy pure Python and the GIL would
# serialize them again, which is the whole thing being fixed.
#
# **The device is still single-owner.** CLAUDE.md §4 is about the radio, and
# nothing here touches it -- a decode worker only ever reads a `.sigmf-data`
# file that a completed capture already wrote. `TechnologySessionPool` still
# holds at most one session (D36) and still lives entirely on the parent
# process's capture thread.
#
# **The queue is bounded.** Unbounded submission would let the capture thread
# run the whole sweep ahead of the decoders while every one of their captures
# stayed on disk waiting to be deleted -- gigabytes of retained IQ and a
# disk-full failure mid-sweep (CLAUDE.md §4 already warns the operator to
# check free space). `submit()` blocks once `max_pending` decodes are in
# flight, which throttles the radio to the decoders' throughput rather than
# to disk.
_DEFAULT_DECODE_WORKERS = 2

# Two in flight per worker: enough that a worker never idles waiting for the
# next capture, few enough that retained IQ stays bounded at
# `max_pending x capture size`.
_PENDING_PER_WORKER = 2


def _decode_worker_init(
    lte_options: dict[str, Any] | None = None, nr_options: dict[str, Any] | None = None,
) -> None:
    """Runs once per decode worker process, before any decode.

    Registers the plugins (the registry is per-process) and caps the common
    BLAS/OpenMP thread pools at one, for the same reason
    `tools/survey_classify.py::_worker_init` does: the worker process *is*
    the unit of parallelism, so a nested thread pool per worker oversubscribes
    the machine and makes everything slower.

    `lte_options` is `ProcessPoolExecutor`'s `initargs` (via `DecodePool`,
    below) -- the only way a worker started under "spawn" (a clean
    re-import, no inherited state) receives the LTE srsue-retry policy the
    operator asked for on the command line.
    """
    for var in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, "1")
    # docs/ARCHITECTURE.md D59: decode workers (and their srsue /
    # grgsm_decode / ssb_file_test children, which inherit the mask) run on
    # the P-cores. Honours CELLSCAN_CPU_POLICY.
    cpu_policy.apply_worker_policy(cpu_policy.ROLE_DECODE)
    # `nr_options` (M29, D73) is non-empty unless `--no-nr-native-windows` was
    # given (on by default since 2026-10-04); off gives the previous call.
    if nr_options:
        _register_all(lte_options, nr_options)
    else:
        _register_all(lte_options)


def _decode_in_worker(
    technology: str, capture, keep_iq: bool,
    hint: dict[str, Any] | None = None, use_hints: bool = False,
) -> dict[str, Any]:
    """Decode one completed capture, then delete its IQ. Runs in a worker.

    **Deletion happens after the decode, never before** -- it is in a
    `finally` so a decoder that raises still does not leak the IQ, exactly
    the ordering the inline path had. `keep_iq` is honoured here and nowhere
    else on this path, so there is no second place that could delete early.

    An exception is returned rather than raised across the process boundary,
    because a decoder traceback does not pickle usefully; the parent re-raises
    a `DecodeWorkerError` carrying the text so the caller sees the same
    failure it always did.

    **Hint extension** (survey speed plan phase 3, docs/PLUGIN_CONTRACT.md
    §6). `use_hints` reflects `--decode-hints`/`--no-decode-hints` -- on by
    default (operator decision 2026-09-26), and when off this calls
    `plugin.decode(capture)` exactly as it always has, `hint` unread. Only
    when `use_hints` is true and the plugin
    declares an optional `decode_with_hint` (`hasattr`, never a technology
    name check -- CLAUDE.md §2) is `plugin.decode_with_hint(capture, hint)`
    called instead; `hint` may still be `None` there (no usable hint for
    this row), which every `decode_with_hint` implementation must treat
    exactly like `decode()`.
    """
    started = time.monotonic()
    try:
        plugin = get_plugin(technology)
        decode_with_hint = getattr(plugin, "decode_with_hint", None)
        try:
            if use_hints and decode_with_hint is not None:
                reports = decode_with_hint(capture, hint)
            else:
                reports = plugin.decode(capture)
        finally:
            _delete(capture.meta_path, keep_iq)
    except Exception as exc:  # noqa: BLE001 -- re-raised in the parent
        return {
            "reports": None,
            "decode_s": round(time.monotonic() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "reports": reports,
        "decode_s": round(time.monotonic() - started, 3),
        "error": None,
    }


class DecodeWorkerError(RuntimeError):
    """A decode raised inside a worker process."""


@dataclass(eq=False)
class DeferredDispatch:
    """One dispatched item whose capture is done and whose decode is not.

    `finalize` is the tail of whichever `dispatch_*` function produced it --
    a plain closure held in the parent, never pickled -- so the finding-
    building logic stays in one place per dispatch path and is identical
    whether the decode ran inline or in a worker.
    """

    future: concurrent.futures.Future | None
    finalize: Callable[[list | None, dict[str, Any]], tuple[list, list]]
    checkpoint_key: str | None = None
    source: str | None = None
    detail: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)

    def resolve(self) -> tuple[list, list]:
        """Block for the decode, then build this item's `(pairs, warnings)`."""
        reports: list | None = None
        timing = dict(self.timing)
        if self.future is not None:
            outcome = self.future.result()
            if outcome["error"]:
                raise DecodeWorkerError(outcome["error"])
            reports = outcome["reports"]
            timing["decode_s"] = outcome["decode_s"]
        return self.finalize(reports, timing)


class DecodePool:
    """A bounded pool of decode worker processes.

    `max_workers=0` means "decode inline", which is what every existing
    caller and every unit test gets by default: the pool then runs the decode
    on the calling thread and hands back an already-resolved item, so the
    behaviour is bit-for-bit the old one.
    """

    def __init__(
        self, max_workers: int = 0, *, lte_options: dict[str, Any] | None = None,
        nr_options: dict[str, Any] | None = None,
    ) -> None:
        self.max_workers = cpu_policy.clamp_workers(
            cpu_policy.ROLE_DECODE, int(max_workers),
        ) if int(max_workers) > 0 else 0
        self.max_pending = max(1, self.max_workers * _PENDING_PER_WORKER)
        self._executor: concurrent.futures.ProcessPoolExecutor | None = None
        if self.max_workers > 0:
            # **"spawn", not the Linux default "fork".** A forked worker
            # inherits every open file descriptor, and this parent owns the
            # OTA receiver through a `PersistentOtaCapturer` subprocess -- a
            # duplicated handle to a single-owner USB device (CLAUDE.md §4)
            # that outlives the parent's own close is exactly the class of
            # bug D36 was: a second holder of a device that can only have
            # one. Workers are lazily started, so the first fork would land
            # mid-session, not before it. "spawn" starts each worker from a
            # clean interpreter with no inherited descriptors; the cost is a
            # one-off re-import per worker and it buys certainty here.
            self._executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.max_workers,
                initializer=_decode_worker_init,
                initargs=(lte_options, nr_options) if nr_options else (lte_options,),
                mp_context=multiprocessing.get_context("spawn"),
            )
        self._pending: list[DeferredDispatch] = []

    @property
    def enabled(self) -> bool:
        return self._executor is not None

    def submit_decode(
        self, technology: str, capture, keep_iq: bool,
        hint: dict[str, Any] | None = None, use_hints: bool = False,
    ):
        """Hand one capture to a worker. Returns a Future, or None if inline."""
        if self._executor is None:
            return None
        return self._executor.submit(
            _decode_in_worker, technology, capture, keep_iq, hint, use_hints
        )

    def decode_inline(
        self, technology: str, capture, keep_iq: bool,
        hint: dict[str, Any] | None = None, use_hints: bool = False,
    ) -> dict[str, Any]:
        """The old path, kept for `max_workers=0` and for the unit tests."""
        return _decode_in_worker(technology, capture, keep_iq, hint, use_hints)

    def track(self, item: DeferredDispatch) -> list[DeferredDispatch]:
        """Register a deferred item; return any that are ready to be recorded.

        Blocks only when the queue is full, and then only until **one** decode
        finishes -- the radio moves on as soon as there is room, not when the
        backlog is empty.
        """
        self._pending.append(item)
        ready = self._take_done()
        while len(self._pending) >= self.max_pending:
            concurrent.futures.wait(
                [p.future for p in self._pending if p.future is not None],
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            ready.extend(self._take_done())
        return ready

    def _take_done(self) -> list[DeferredDispatch]:
        """Completed items, in completion order; the rest stay pending."""
        # Identity, not equality: `DeferredDispatch` is `eq=False` precisely
        # so two items that happen to carry the same fields (two inline items,
        # say, both with `future=None`) can never be mistaken for each other
        # and drop the wrong one from the queue.
        done = [p for p in self._pending if p.future is None or p.future.done()]
        if done:
            done_ids = {id(p) for p in done}
            self._pending = [p for p in self._pending if id(p) not in done_ids]
        return done

    def drain(self) -> list[DeferredDispatch]:
        """Every remaining item, in completion order."""
        out: list[DeferredDispatch] = []
        while self._pending:
            waitable = [p.future for p in self._pending if p.future is not None]
            if waitable:
                concurrent.futures.wait(
                    waitable, return_when=concurrent.futures.FIRST_COMPLETED,
                )
            took = self._take_done()
            if not took:  # nothing waitable and nothing done: inline leftovers
                took, self._pending = self._pending, []
            out.extend(took)
        return out

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


def _register_all(
    lte_options: dict[str, Any] | None = None, nr_options: dict[str, Any] | None = None,
) -> None:
    """Registers every plugin (per-process; the registry is per-process).

    `lte_options` threads the LTE srsue-retry policy and the M21.2
    `thin_decoder` switch (survey speed plan
    phase 3, 2026-09-26; srsue retry default off, thin decoder default on since 2026-10-02 -- see `--lte-srsue-retry` etc.
    below) through to `LtePlugin.__init__` without this dispatcher ever
    branching on a technology name to build it: it is a generic mapping of
    constructor kwargs for the one plugin that currently defines any, kept
    picklable (plain bool/float) so it survives `ProcessPoolExecutor`'s
    "spawn" re-import into each worker.
    """
    register_lte_plugin(**(lte_options or {}))
    register_gsm_plugin()
    register_wcdma_plugin()
    # `nr_options` is `NrPlugin.__init__` kwargs (M29, D73: `native_windows`).
    # Empty/None calls `register_nr_plugin()` with no arguments, as before.
    register_nr_plugin(**(nr_options or {}))


def _load_stage_c_manifest(session_dir: Path) -> dict[str, Any]:
    """Stage C's own manifest: `captures` (one row per block, with `index`,
    `tune_hz`, `sample_rate_hz`, `meta_path`) and `dwell_s`.

    Read once and passed around rather than re-read per helper -- M18's
    offline localization (`cellscan.survey.lte_localize.localize_candidate`)
    needs the same `captures` list `_load_manifest_timestamps` already
    parsed piecemeal.
    """
    return json.loads((session_dir / "manifest.json").read_text())


def _timestamps_from_captures(captures: list[dict[str, Any]]) -> dict[int, str]:
    """capture_index -> the classification capture's own `core:datetime`,
    for findings that need a timestamp but trigger no new capture."""
    out: dict[int, str] = {}
    for capture in captures:
        if capture.get("meta_path"):
            out[capture["index"]] = read_capture_datetime_utc(Path(capture["meta_path"]))
    return out


def _findings_for_skipped_blocks(
    skipped_blocks: list[dict[str, Any]],
    *,
    swept_started_utc: str,
) -> list[tuple]:
    """Stage C's `build_plan` could not fit these blocks under any ladder
    rate (`TargetedPlanError`), so no capture, classifier, or timestamp of
    their own ever existed for them. Recorded here as `energy_no_match`
    (rule 8: fail loudly, never silently) rather than left absent from the
    report -- Stage B still measured real energy there, just not energy this
    plan's DC-guard/ladder combination could capture.
    """
    pairs: list[tuple] = []
    for block in skipped_blocks:
        centre_hz = (block["block_low_hz"] + block["block_high_hz"]) / 2.0
        finding = energy_no_match_finding(
            timestamp_utc=swept_started_utc,
            centre_hz=centre_hz,
            classifier_outcome="block_too_wide_for_capture",
            block_low_hz=block["block_low_hz"],
            block_high_hz=block["block_high_hz"],
            detail={"plan_error": block["error"]},
        )
        pairs.append((finding, None))
    return pairs


def _productive_blocks(masks_dir: Path):
    """`(SurveyBlock, hypotheses)` pairs, index-aligned with the `block`-kind
    captures `tools/survey_classify_capture.py::build_plan` produced -- the
    same indexing `tools/survey_classify.py` already relies on."""
    items = blocks_from_jsonl(masks_dir / "blocks.jsonl")
    blocks = stitch_blocks(items)
    per_block = hypotheses_for_blocks(blocks)
    return productive_blocks(blocks, per_block)


def _capture_tool_timing(capture: Any) -> dict[str, float]:
    """The OTA capture tool's own requested-vs-observed timing, read back from the
    capture's SigMF metadata (`cellscan.capture.base.CaptureResult`,
    `docs/CAPTURE_INTERFACE.md` §17: `ota:requested_dwell_s`,
    `ota:capture_elapsed_s`). Measurement-only, additive keys for the
    `dispatch_timings.json` row -- never invented (CLAUDE.md rule 2) and
    never used to gate a decision: only present when the OTA capture tool itself
    recorded them, absent (not zero) for older offline metadata that
    predates this instrumentation.
    """
    timing: dict[str, float] = {}
    if capture.requested_dwell_s is not None:
        timing["ota_requested_dwell_s"] = capture.requested_dwell_s
    if capture.capture_elapsed_s is not None:
        # Preserve the historical report key whenever the private backend exists.
        backend = "ota" if "ota" in available_backends() else capture.capture_backend
        caps = device_capabilities(backend)
        timing[caps.capture_elapsed_timing_key] = capture.capture_elapsed_s
    return timing


def _stage_c_gain(captures: list[dict[str, Any]], centre_hz: float,
                  capture_index: int) -> float | None:
    """Prefer the candidate's block, otherwise the lowest covering gain."""
    covering = [c for c in captures
                if abs(centre_hz - c["tune_hz"]) <= c["passband_hz"] / 2]
    indexed = [c for c in covering if c.get("index") == capture_index]
    gains = [c.get("gain_db") for c in (indexed or covering)]
    if not gains or any(gain is None for gain in gains):
        return None
    return min(gains)


def _record_gain_source(meta_path: Path, gain_source: str) -> None:
    """Keep provenance beside the capture's gain fields in SigMF global."""
    metadata = json.loads(meta_path.read_text())
    metadata["global"]["gain_source"] = gain_source
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")


def _capture_and_decode(
    *,
    technology: str,
    centre_hz: float,
    bandwidth_hz: float,
    capture_index: int,
    capturer: TechnologySessionPool,
    output_root: Path,
    session_id: str,
    keep_iq: bool,
    decode_pool: "DecodePool | None" = None,
    hint: dict[str, Any] | None = None,
    use_hints: bool = False,
) -> tuple[
    list | None, str | None, dict | None, list[str], dict[str, float],
    "concurrent.futures.Future | None",
]:
    """One targeted capture + decode attempt, at a caller-chosen bandwidth:
    `(reports, source, detail, warnings, timing, decode_future)`.

    With a `decode_pool` that has workers, the decode is submitted rather than
    run (M17 task 4): `reports` comes back None and `decode_future` carries
    the pending work, and the caller must resolve it through a
    `DeferredDispatch` before it can build a finding. Without one, `reports`
    is the decoded list and `decode_future` is None -- the pre-M17 behaviour,
    unchanged, which is what every unit test exercises.

    Never raises for an expected failure: a missing plugin, a rejected
    capture, or a capture-tool error all come back as an empty `reports`
    list with `detail` explaining why and `warnings` carrying the message
    (CLAUDE.md rule 8). `reports` empty is the only thing a caller needs to
    check to know the attempt did not produce a cell; `source` is set
    whenever a capture was actually taken, even a rejected one, so a
    `decode_failed` finding can still be traced to the bytes that produced
    it.

    `timing` (step 4) is the wall clock this one attempt actually spent in
    each phase -- `capture_s` once a capture was attempted (successful,
    rejected, or errored) and additionally `decode_s` once the plugin's own
    `decode()` ran. Empty when nothing was attempted at all (no registered
    plugin), never fabricated for a phase that did not run. When a capture
    was attempted, `timing` also carries `ota_requested_dwell_s` and the
    backend's capture-elapsed timing key when the OTA capture tool's own
    SigMF metadata recorded them (`_capture_tool_timing`,
    `docs/CAPTURE_INTERFACE.md` §17). The caller-side `capture_s` includes
    cellscan's own dispatch overhead; the recorded acquisition time is the
    tool's own measurement. Their difference approximates cellscan-side
    overhead, while acquisition time minus `ota_requested_dwell_s`
    approximates the tool's own overhead. These fields are absent, not zero,
    on older offline metadata that predates this instrumentation.
    """
    try:
        plan = plan_recapture(technology, bandwidth_hz)
    except NoDecoderRegistered as exc:
        logger.warning("no decoder registered for %s at %.3f MHz: %s",
                        technology, centre_hz / 1e6, exc)
        return [], None, {"dispatch_error": str(exc)}, [str(exc)], {}, None

    gain_db = _GAIN_DB_BY_TECHNOLOGY.get(technology, _DEFAULT_TECHNOLOGY_GAIN_DB)
    caps = device_capabilities()
    if caps.survey_stage_e_gain_from_stage_c:
        stage_c_gain = _stage_c_gain(
            getattr(capturer, "stage_c_captures", []), centre_hz, capture_index,
        )
        gain_source = "table" if stage_c_gain is None else "stage_c"
        if stage_c_gain is not None:
            gain_db = stage_c_gain
        logger.info("%s %.3f MHz: gain %.1f dB from %s",
                    technology, centre_hz / 1e6, gain_db, gain_source)
    capture_id = f"{session_id}_disp_{capture_index:03d}_{int(centre_hz)}"
    # The plugin chose the rate; --bandwidth can never exceed what that rate
    # passes (the OTA capture tool's validateConfig ceiling, `passband_hz`), or
    # The OTA capture tool exits 2 and takes the whole persistent session with it --
    # one live sweep: NrPlugin's fixed 15.36 MS/s against a
    # 24 MHz block-width fallback. The plugin and the finding still see the
    # hypothesised `bandwidth_hz`; only the capture's own filter is capped.
    capture_bandwidth_hz = min(bandwidth_hz, passband_hz(plan.sample_rate_hz))
    if caps.survey_hardware_passband_hz is not None:
        capture_bandwidth_hz = min(capture_bandwidth_hz, caps.survey_hardware_passband_hz)
    if capture_bandwidth_hz < bandwidth_hz:
        logger.info(
            "%s %.3f MHz: capture bandwidth capped %.3f -> %.3f MHz, the "
            "usable passband of the plugin's %.2f MS/s",
            technology, centre_hz / 1e6, bandwidth_hz / 1e6,
            capture_bandwidth_hz / 1e6, plan.sample_rate_hz / 1e6,
        )
    request = CaptureRequest(
        centre_freq_hz=centre_hz,
        bandwidth_hz=capture_bandwidth_hz,
        sample_rate_hz=plan.sample_rate_hz,
        duration_s=plan.dwell_s,
        gain_db=gain_db,
        band=BAND,
        antenna=ANTENNA,
        environment=ENVIRONMENT,
        session_id=session_id,
        location_id="survey",
        capture_id=capture_id,
        output_root=output_root,
        technology=technology,
    )
    # M30 (D75): stop the whole survey before a capture the filesystem cannot
    # hold. `DiskFloorError` is deliberately not caught below.
    disk_floor.check_before_capture(
        output_root, plan.sample_rate_hz, plan.dwell_s,
        what=f"Stage E capture {capture_id}",
        technology=request.technology,
    )
    capture_started = time.monotonic()
    try:
        capture = capturer.capture(request)
    except CaptureRejected as exc:
        capture_s = round(time.monotonic() - capture_started, 3)
        logger.warning("capture rejected for %s at %.3f MHz: %s (%.1fs)",
                        technology, centre_hz / 1e6, exc, capture_s)
        if caps.survey_stage_e_gain_from_stage_c:
            _record_gain_source(exc.result.meta_path, gain_source)
        _delete(exc.result.meta_path, keep_iq)
        return (
            [], f"sigmf:{exc.result.data_path.stem}",
            {"capture_rejected": str(exc)}, [str(exc)],
            {"capture_s": capture_s, **_capture_tool_timing(exc.result)}, None,
        )
    except CaptureError as exc:
        capture_s = round(time.monotonic() - capture_started, 3)
        logger.error("capture failed for %s at %.3f MHz: %s (%.1fs)",
                      technology, centre_hz / 1e6, exc, capture_s)
        return [], None, {"capture_error": str(exc)}, [str(exc)], {"capture_s": capture_s}, None
    capture_s = round(time.monotonic() - capture_started, 3)
    if caps.survey_stage_e_gain_from_stage_c:
        _record_gain_source(capture.meta_path, gain_source)
    ota_timing = _capture_tool_timing(capture)

    source = f"sigmf:{capture.data_path.stem}"

    # M17 task 4. With a pool the decode is handed to a worker process and
    # this returns immediately, so the radio session moves straight on to the
    # next capture; `reports` is None and the caller gets a Future to attach
    # to its `DeferredDispatch`. Without one (the default, and every unit
    # test) the decode runs right here exactly as it always did.
    if decode_pool is not None and decode_pool.enabled:
        future = decode_pool.submit_decode(technology, capture, keep_iq, hint, use_hints)
        logger.info(
            "%s %.3f MHz: capture %.1fs, decode queued",
            technology, centre_hz / 1e6, capture_s,
        )
        return None, source, None, [], {"capture_s": capture_s, **ota_timing}, future

    outcome = _decode_in_worker(technology, capture, keep_iq, hint, use_hints)
    if outcome["error"]:
        raise DecodeWorkerError(outcome["error"])
    decode_s = outcome["decode_s"]
    logger.info(
        "%s %.3f MHz: capture %.1fs, decode %.1fs",
        technology, centre_hz / 1e6, capture_s, decode_s,
    )
    return (
        outcome["reports"], source, None, [],
        {"capture_s": capture_s, "decode_s": decode_s, **ota_timing}, None,
    )


def _hint_for_row(technology: str, row: dict[str, Any], use_hints: bool) -> dict[str, Any] | None:
    """Stage C row -> a decode hint, or `None` -- survey speed plan phase 3.

    `use_hints` reflects `--decode-hints`/`--no-decode-hints` (on by
    default, operator decision 2026-09-26): `False` never even looks at the
    plugin, so a dispatch run with hints off cannot be affected by this
    function at all. When `True`, the extraction itself
    lives on the plugin (`hint_from_row`, an optional classmethod/staticmethod
    -- docs/PLUGIN_CONTRACT.md §6), never here: this file drives the
    registry and never branches on a technology name to decide what a hint
    looks like (CLAUDE.md §2). A plugin with no `hint_from_row` (WCDMA, GSM)
    or a row it has nothing usable for both come back `None`, which is
    exactly what `decode_with_hint(capture, None)` already treats as
    "run the unhinted flow".
    """
    if not use_hints:
        return None
    try:
        plugin = get_plugin(technology)
    except KeyError:
        return None
    hint_from_row = getattr(plugin, "hint_from_row", None)
    if hint_from_row is None:
        return None
    return hint_from_row(row)


def _first_extra_value(reports: list | None, key: str) -> Any:
    """The value of `extra[key]` on the first report in `reports` that carries
    it (not-`None`), else `None`. A decoder that returns several reports for
    one capture (the LTE thin decoder, M21.2) may put a per-run summary on
    only one of them, and not necessarily the first; for a one-report list
    this is exactly `reports[0].extra.get(key)`.
    """
    for report in reports or []:
        value = (report.extra or {}).get(key)
        if value is not None:
            return value
    return None


def _decode_path_detail(reports: list | None) -> dict[str, Any] | None:
    """`SurveyFinding.detail["decode_path"]` -- a compact summary of the
    decoder's own `extra["decode_path"]`, or `None` when no report carries
    one (so a decoder that never sets it leaves no trace in its findings).
    Read generically via `.get`; nothing here knows which decoder set it.
    """
    info = _first_extra_value(reports, "decode_path")
    if not isinstance(info, dict):
        return None
    fallback = info.get("fallback")
    trigger = fallback.get("trigger") if isinstance(fallback, dict) else None
    cells = (info.get("candidate_search") or {}).get("cells") or []
    return {
        "path": info.get("path"),
        "fallback_trigger": list(trigger) if isinstance(trigger, (list, tuple)) else trigger,
        "candidate_pcis": [c.get("pci") for c in cells if isinstance(c, dict)],
    }


def _decode_hint_detail(
    use_hints: bool, hint: dict[str, Any] | None, reports: list | None,
) -> dict[str, Any] | None:
    """`SurveyFinding.detail["decode_hint"]` -- a dispatch-level summary of
    what the hint extension did for this item, or `None` when hints are off
    entirely (so a run with `--decode-hints` never set leaves no trace of
    this feature in its findings). `used`/`path` are read back from the
    decoding plugin's own `extra["decode_hint"]` when a report is in hand
    (`_decode_in_worker` only ever calls `decode_with_hint` when `use_hints`
    is true, so that key is present on every report whenever this is);
    `decode_failed` (no reports -- capture/registry failure, or a plugin
    with no `decode_with_hint` at all) has no such report to read, so only
    what dispatch itself knows (whether a hint was offered) is recorded.
    """
    if not use_hints:
        return None
    detail: dict[str, Any] = {"offered": hint is not None}
    info = _first_extra_value(reports, "decode_hint")
    if info is not None:
        detail["used"] = info.get("used")
        detail["path"] = info.get("path")
    else:
        detail["used"] = False
        detail["path"] = None
    return detail


def _srsue_retry_detail(reports: list | None) -> dict[str, Any] | None:
    """`SurveyFinding.detail["srsue_retry"]` -- a dispatch-level summary of
    the LTE srsue clean-retry-after-timeout extension (survey speed plan
    phase 3, 2026-09-26), next to `decode_hint` above and following the
    same "only when enabled" rule: `None` unless the decoding plugin's own
    `extra["srsue_retry"]["enabled"]` is true, so a run with
    `--lte-srsue-retry` off leaves no trace of this feature in its
    findings. Read from the report rather than from a `use_hints`-style
    argument here, because -- unlike `--decode-hints` -- this is an
    LTE-only policy with no dispatcher-level flag to thread through every
    call site; `extra["srsue_retry"]` is present on every LTE `CellReport`
    regardless (`LtePlugin._apply_srsue_retry`'s own docstring), `enabled`
    tells this function whether the operator actually turned it on. A
    non-LTE report, or a `decode_failed` outcome with no report to read,
    both come back `None`.
    """
    if not reports:
        return None
    info = _first_extra_value(reports, "srsue_retry")
    if not info or not info.get("enabled"):
        return None
    return {
        "attempted": info.get("attempted"),
        "trigger": info.get("trigger"),
        "retry": info.get("retry"),
    }


def _attempt_decode(
    row: dict[str, Any],
    *,
    productive,
    capturer: TechnologySessionPool,
    output_root: Path,
    session_id: str,
    keep_iq: bool,
    decode_pool: "DecodePool | None" = None,
    use_hints: bool = False,
) -> tuple[
    list | None, str | None, dict | None, list[str], dict[str, float],
    "concurrent.futures.Future | None",
]:
    """One classified candidate row -> one real targeted capture + decode
    attempt, at Stage B's own guessed bandwidth for that (technology, centre)
    pair. Used by every non-LTE technology's dispatch, and by LTE rows Stage
    C's cell search did not localize (`dispatch_lte_cluster`) -- LTE rows it
    did localize (`dispatch_lte_localized_group`) and M18's two-phase path
    both call `_capture_and_decode` directly with the MIB-derived bandwidth
    instead, never this Stage-B-guessing wrapper.
    """
    technology = row["technology"]
    centre_hz = row["centre_hz"]
    capture_index = row["capture_index"]
    hyps = productive[capture_index][1] if capture_index < len(productive) else []
    bandwidth_hz = bandwidth_for_candidate(hyps, technology, centre_hz)
    if bandwidth_hz is None:
        bandwidth_hz = row["block_high_hz"] - row["block_low_hz"]

    hint = _hint_for_row(technology, row, use_hints)
    return _capture_and_decode(
        technology=technology, centre_hz=centre_hz, bandwidth_hz=bandwidth_hz,
        capture_index=capture_index, capturer=capturer, output_root=output_root,
        session_id=session_id, keep_iq=keep_iq, decode_pool=decode_pool,
        hint=hint, use_hints=use_hints,
    )


def dispatch_row(
    row: dict[str, Any],
    *,
    productive,
    timestamps: dict[int, str],
    capturer: TechnologySessionPool,
    output_root: Path,
    session_id: str,
    keep_iq: bool,
    decode_pool: "DecodePool | None" = None,
    use_hints: bool = False,
) -> tuple[list, list] | tuple["DeferredDispatch", list]:
    """One scores.jsonl row -> `[(finding, report_or_None), ...]` plus any
    warnings. Never raises for an expected outcome; hardware/registry
    failures are turned into `decode_failed` findings with the reason in
    `detail`, per task 3's "a decode failure is never recorded as an absence
    of signal."
    """
    centre_hz = row["centre_hz"]
    capture_index = row["capture_index"]
    tile_index = None  # scores.jsonl is per-capture, not per-tile; Stage 0's
    # tile index is not preserved past Stage A's stitching and is not needed
    # to identify a finding (the sweep + centre + technology already do).
    timestamp_utc = timestamps.get(capture_index) or datetime.now(UTC).isoformat()

    if row["outcome"] != "classified":
        finding = energy_no_match_finding(
            timestamp_utc=timestamp_utc,
            centre_hz=centre_hz,
            classifier_outcome=row["outcome"],
            tile_index=tile_index,
            block_low_hz=row.get("block_low_hz"),
            block_high_hz=row.get("block_high_hz"),
            peak_over_floor_db=_peak_over_floor_db(productive, capture_index),
            source=row.get("capture_id"),
        )
        return [(finding, None)], []

    technology = row["technology"]
    hint = _hint_for_row(technology, row, use_hints)
    reports, source, detail, row_warnings, timing, future = _attempt_decode(
        row, productive=productive, capturer=capturer, output_root=output_root,
        session_id=session_id, keep_iq=keep_iq, decode_pool=decode_pool,
        use_hints=use_hints,
    )

    # M17 task 4: the tail is a closure so the finding-building logic is
    # identical whether the decode ran inline (reports already in hand) or in
    # a worker (resolved later by DeferredDispatch.resolve). Nothing in here
    # changed when the pool was introduced.
    def _finalize(reports, timing) -> tuple[list, list]:
        decode_hint_detail = _decode_hint_detail(use_hints, hint, reports)
        srsue_retry_detail = _srsue_retry_detail(reports)
        decode_path_detail = _decode_path_detail(reports)
        if reports:
            extra_detail = {
                **({"timing": timing} if timing else {}),
                **({"decode_hint": decode_hint_detail} if decode_hint_detail else {}),
                **({"srsue_retry": srsue_retry_detail} if srsue_retry_detail else {}),
                **({"decode_path": decode_path_detail} if decode_path_detail else {}),
            }
            pairs = findings_for_reports(
                reports, tile_index=tile_index, surrogate_margin_db=row.get("margin_db"),
                runner_up=row.get("runner_up"), runner_up_margin_db=row.get("runner_up_margin_db"),
                detail=extra_detail or None,
            )
            return [(f, r) for f, r in pairs], []

        finding = decode_failed_finding(
            timestamp_utc=timestamp_utc, centre_hz=centre_hz, technology=technology,
            surrogate_margin_db=row.get("margin_db"), runner_up=row.get("runner_up"),
            runner_up_margin_db=row.get("runner_up_margin_db"),
            block_low_hz=row.get("block_low_hz"), block_high_hz=row.get("block_high_hz"),
            source=source, detail={
                **(detail or {}), **({"timing": timing} if timing else {}),
                **({"decode_hint": decode_hint_detail} if decode_hint_detail else {}),
                **({"srsue_retry": srsue_retry_detail} if srsue_retry_detail else {}),
            },
        )
        return [(finding, None)], row_warnings

    if future is not None:
        return DeferredDispatch(
            future=future, finalize=_finalize, source=source, detail=detail,
            warnings=list(row_warnings), timing=dict(timing),
        ), []
    return _finalize(reports, timing)


def _cluster_lte_rows(rows: list[dict], gap_hz: float = CLUSTER_GAP_HZ) -> list[list[dict]]:
    """Group classified LTE candidate rows whose centres are within `gap_hz`
    of their neighbour -- the same adjacent-EARFCN grouping
    `tools.lte_candidate_pipeline.cluster_candidates` uses, and the same
    calibrated `gap_hz` (docs/SURVEY.md §9V.9: every real cluster measured
    across three live sessions is a contiguous run of 100-400 kHz raster
    steps, and the nearest two distinct clusters are 22 MHz apart, so
    500 kHz merges nothing that should stay separate).

    Reimplemented over full row dicts rather than reusing
    `cluster_candidates` itself: that function returns an abstracted cluster
    summary keyed by centre frequency alone, which loses each member's own
    `capture_index` and block bounds -- exactly what Stage E needs to
    actually dispatch a real capture for that member -- and would silently
    collapse two rows that happen to share a centre_hz from different
    captures (`tools.lte_candidate_pipeline.py`'s own `_member_margins` does
    this via a `{centre_hz: ...}` dict, which is safe for its offline,
    single-evidence-file use but not here).
    """
    ordered = sorted(rows, key=lambda r: r["centre_hz"])
    groups: list[list[dict]] = []
    for row in ordered:
        if groups and (row["centre_hz"] - groups[-1][-1]["centre_hz"]) <= gap_hz:
            groups[-1].append(row)
        else:
            groups.append([row])
    return groups


# ---------------------------------------------------------------------------
# GSM neighbour dedup
# ---------------------------------------------------------------------------
#
# Optional deduplication for classified GSM neighbours. Adjacent-channel
# energy can trigger detections around a carrier, but nearby channels may also
# contain distinct cells. The conservative rule is:
#
#   * group classified GSM rows into runs of adjacent ARFCNs (neighbours
#     within one `CHANNEL_SPACING_HZ` step of each other);
#   * dispatch a run's members in **descending surrogate margin**, so the
#     strongest evidence in the run is always tested first and never skipped;
#   * once a member comes back with `confidence == "decoded"` -- a full
#     MCC/MNC/LAC/CI identity, not a `partial` or an `unverified` -- skip its
#     immediate +/-200 kHz neighbours **only if their own margin is lower**.
#
# A neighbour whose margin is *higher* than the decoded one's is still
# dispatched: a stronger candidate has its own claim to a capture.
# `partial`/`unverified` members skip nothing at all,
# because a decoder that recovered no identity is no evidence that its
# neighbour is the same carrier's skirt.
#
# **Off by default** (`--gsm-neighbour-dedup`). This can reduce redundant
# captures, but may omit a distinct adjacent-channel cell with lower margin.
# The caller decides whether that trade-off suits the current survey.
#
# Nothing is dropped silently: a skipped centre still gets its own
# `SurveyFinding` (`dispatch.neighbour_skipped_finding`, a `decode_failed`
# carrying `detail["skipped"]` naming the deciding neighbour, its margin and
# its decoded identity), so the report shows the same number of rows it
# always did and a skipped centre can be re-run independently.


def _gsm_neighbour_runs(
    rows: list[dict[str, Any]], spacing_hz: float = GSM_CHANNEL_SPACING_HZ
) -> list[list[dict[str, Any]]]:
    """Group classified GSM rows into runs of adjacent ARFCNs.

    Two rows are in the same run when their centres are within one channel
    step of each other; a run of one is a candidate with no neighbour at all
    and is dispatched exactly as it always was. Rows come back sorted by
    centre within each run -- `_dispatch_gsm_run` does its own ordering by
    margin, so this stays a pure geometric grouping.

    A half-step of tolerance is allowed on the comparison so that a centre
    carried through Stage B/C as a float never misses its neighbour by a
    rounding error; the nearest non-adjacent GSM centre is a full step
    further away, so nothing that should stay separate can merge.
    """
    ordered = sorted(rows, key=lambda r: r["centre_hz"])
    runs: list[list[dict[str, Any]]] = []
    for row in ordered:
        if runs and (row["centre_hz"] - runs[-1][-1]["centre_hz"]) <= spacing_hz * 1.5:
            runs[-1].append(row)
        else:
            runs.append([row])
    return runs


def _is_adjacent(a_hz: float, b_hz: float, spacing_hz: float = GSM_CHANNEL_SPACING_HZ) -> bool:
    """Immediate raster neighbours: exactly one channel step apart, within
    the same half-step tolerance `_gsm_neighbour_runs` groups with. A row is
    never its own neighbour."""
    gap = abs(a_hz - b_hz)
    return 0.0 < gap <= spacing_hz * 1.5


def _margin_of(row: dict[str, Any]) -> float:
    """A row's surrogate margin, or -inf when the classifier recorded none --
    so a row with no margin sorts last and can never suppress a neighbour."""
    value = row.get("margin_db")
    return float(value) if value is not None else float("-inf")


def _decoded_identity(pairs: list[tuple]) -> str | None:
    """The `cell_id` of the first fully decoded report in a dispatch result,
    or None if nothing in it reached `decoded`. Read off the findings rather
    than the reports so the same check works for every dispatch path."""
    for finding, report in pairs:
        if report is not None and report.confidence == "decoded":
            return report.cell_id
    return None


def gsm_run_order(run: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A run's members in dispatch order: descending surrogate margin, ties
    broken by ascending centre so the order is deterministic across runs and
    reproducible on a resume."""
    return sorted(run, key=lambda r: (-_margin_of(r), r["centre_hz"]))


def gsm_skip_decision(
    row: dict[str, Any],
    decided: list[dict[str, Any]],
    spacing_hz: float = GSM_CHANNEL_SPACING_HZ,
) -> dict[str, Any] | None:
    """The already-decoded neighbour that makes `row` not worth capturing,
    or None if `row` should be dispatched.

    `decided` holds one entry per run member that has already come back with
    `confidence == "decoded"`: `{"centre_hz", "margin_db", "cell_id"}`. A row
    is skipped only when such an entry is an immediate +/-200 kHz neighbour
    **and** carries a strictly higher margin than the row's own. Strictly:
    an exact tie is dispatched, because a tie is not evidence that one of
    the two is the other's skirt.

    Members that reached `partial` or `unverified` never appear in `decided`
    and so never suppress anything -- a decoder that recovered no identity
    has not established that there is one carrier here rather than two.
    """
    best: dict[str, Any] | None = None
    for entry in decided:
        if not _is_adjacent(row["centre_hz"], entry["centre_hz"], spacing_hz):
            continue
        if entry["margin_db"] is None or entry["margin_db"] <= _margin_of(row):
            continue
        if best is None or entry["margin_db"] > best["margin_db"]:
            best = entry
    return best


def _suppression_message(s: dict[str, Any]) -> str:
    return (
        f"{s['centre_hz'] / 1e6:.3f} MHz suppressed: inside confirmed LTE "
        f"carrier at {s['confirmed_centre_hz'] / 1e6:.3f} MHz "
        f"({s['confirmed_bandwidth_hz'] / 1e6:.1f} MHz, span "
        f"{s['confirmed_span_low_hz'] / 1e6:.3f}-{s['confirmed_span_high_hz'] / 1e6:.3f} MHz)"
    )


def _localization_from_cellsearch(row: dict[str, Any]) -> LocalizationResult | None:
    """A row Stage C's cell search already localized (docs/LTE_CELLSEARCH.md,
    D38), expressed as a `LocalizationResult` -- or `None` if it was not.

    Such a row carries `detail` with a confirmed MIB's `pci` and `n_rb` at
    this exact raster point: a detection, an identity and a localisation at
    once, obtained during Stage C and needing no further offline srsue run.
    Only returns non-`None` when both are unambiguous: `row_detail()` leaves
    `pci` `None` when several cells decoded at one centre and `n_rb` `None`
    when they disagree, and such a row (or a pre-D38 row with no
    `detail["gate"]` at all) is not "localized" by this function's own
    definition -- `main()` routes it to `dispatch_lte_cluster`'s offline
    `localize_candidate()` path instead (`_split_localized_lte_rows`).
    """
    detail = row.get("detail") or {}
    pci, n_rb = detail.get("pci"), detail.get("n_rb")
    if detail.get("gate") != "pbch_crc" or pci is None or n_rb is None:
        return None
    return LocalizationResult(
        centre_hz=row["centre_hz"], outcome="cell_found", capture_id=row.get("capture_id"),
        pci=int(pci), n_prb=int(n_rb), detector_margin_db=row.get("margin_db"),
        pci_mod_3=int(pci) % 3,
    )


# M25: why a Stage C row that carries several CRC-confirmed cells was NOT
# routed to the localized (thin decoder) path. Recorded in the row's own
# `detail[HANDOFF_FALLBACK_KEY]`, never guessed past (CLAUDE.md rule 8) and
# never resolved by dropping a cell (rule 11).
HANDOFF_FALLBACK_KEY = "lte_handoff_fallback"
FALLBACK_N_RB_INVALID = "n_rb_invalid"            # a cell's n_rb missing / not a standard LTE bandwidth
FALLBACK_N_RB_DISAGREEMENT = "n_rb_disagreement"  # valid but different n_rb across cells
FALLBACK_CELL_PCI_MISSING = "cell_pci_missing"    # a confirmed cell without a PCI


def _row_cells(row: dict[str, Any]) -> list[dict[str, Any]]:
    detail = row.get("detail") or {}
    return [c for c in (detail.get("cells") or []) if isinstance(c, dict)]


def _row_pcis(row: dict[str, Any]) -> list[int]:
    """Every confirmed PCI on a localized row, sorted: the scalar `pci` for a
    single-cell row (exactly as before M25), else each confirmed cell's."""
    detail = row.get("detail") or {}
    if detail.get("pci") is not None:
        return [int(detail["pci"])]
    return sorted(int(c["pci"]) for c in _row_cells(row))


def _row_n_rb(row: dict[str, Any]) -> int:
    """The row's (single) N_RB: scalar `n_rb` -- set by `row_detail()` exactly
    when every decoded cell agrees on it."""
    return int(row["detail"]["n_rb"])


def _multicell_route(row: dict[str, Any]) -> tuple[bool, str | None, list[Any] | None]:
    """`(localized, reason, n_rb_values)` for a gated row with no scalar PCI.

    M25: several confirmed cells go to the localized path only when every cell
    has a PCI and all share one valid standard N_RB. The thin tool needs the
    file's rate to equal the cell's own standard rate (`tools/lte_sib1_file`,
    `sib1_tool.py`, `plugin._thin_run_candidate`), so a capture covering a
    wider cell cannot be decoded for a narrower one without a resampler that
    does not exist; disagreeing N_RB therefore takes the legacy path whole.
    """
    cells = _row_cells(row)
    if len(cells) < 2:
        return False, None, None
    if any(c.get("pci") is None for c in cells):
        return False, FALLBACK_CELL_PCI_MISSING, None
    n_rbs = [c.get("n_rb") for c in cells]
    if any(n is None or n not in LTE_PRB_TO_BANDWIDTH_HZ for n in n_rbs):
        return False, FALLBACK_N_RB_INVALID, n_rbs
    if len(set(n_rbs)) > 1:
        return False, FALLBACK_N_RB_DISAGREEMENT, n_rbs
    if (row.get("detail") or {}).get("n_rb") != n_rbs[0]:
        return False, FALLBACK_N_RB_DISAGREEMENT, n_rbs
    return True, None, n_rbs


def _handoff_fallback_detail(members: list[dict[str, Any]]) -> dict[str, Any]:
    """`{HANDOFF_FALLBACK_KEY: [...]}` for the legacy-path members that carry a
    recorded M25 fallback reason, else `{}` (a finding's detail then has no new
    key at all)."""
    entries = [
        {"centre_hz": m["centre_hz"], **m["detail"][HANDOFF_FALLBACK_KEY]}
        for m in members
        if (m.get("detail") or {}).get(HANDOFF_FALLBACK_KEY)
    ]
    return {HANDOFF_FALLBACK_KEY: entries} if entries else {}


def _split_localized_lte_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Classified LTE rows -> `(localized, needs_offline_localization)`.

    docs/LTE_CELLSEARCH.md, D38: Stage C's cell search classifies LTE on a
    confirmed MIB, so a `classified` row ordinarily already carries an exact
    centre, PCI and N_RB (`_localization_from_cellsearch` returns non-`None`)
    -- there is nothing left for an offline srsue search to add, and
    `dispatch_lte_localized_group` dispatches it directly.

    **M25:** a gated row with *several* confirmed cells (scalar `pci` is
    `None`) is also localized, carrying its whole cells array, when every cell
    has a PCI and all share one valid N_RB (`_multicell_route`). Otherwise it
    takes the legacy path and the reason is written to
    `row["detail"][HANDOFF_FALLBACK_KEY]` (this function annotates the row's
    own detail dict; nothing else is changed). A row without D38's gate marker
    at all (pre-D38 `scores.jsonl`, technology-agnostic fixtures) still needs
    `dispatch_lte_cluster`'s offline preflight, exactly as before.
    """
    localized, needs_offline = [], []
    for row in rows:
        if _localization_from_cellsearch(row) is not None:
            localized.append(row)
            continue
        detail = row.get("detail") or {}
        if detail.get("gate") == "pbch_crc" and detail.get("pci") is None:
            ok, reason, n_rbs = _multicell_route(row)
            if ok:
                localized.append(row)
                continue
            if reason is not None:
                detail[HANDOFF_FALLBACK_KEY] = {
                    "reason": reason, "n_rb_values": n_rbs,
                    "pcis": [c.get("pci") for c in _row_cells(row)],
                }
                logger.warning(
                    "lte %.3f MHz: %d confirmed cells not localized (%s) -- legacy path",
                    row["centre_hz"] / 1e6, len(_row_cells(row)), reason,
                )
        needs_offline.append(row)
    return localized, needs_offline


def _localized_row_span(row: dict[str, Any]) -> tuple[float, float]:
    """`(low_hz, high_hz)` for a localized row's MIB-derived channel, centred
    on its own exact centre. Raises `ValueError` (via `bandwidth_for_prb`) for
    an unrecognised N_RB -- the caller decides what that means; this function
    only computes the span for a recognised one."""
    bandwidth_hz = bandwidth_for_prb(_row_n_rb(row))
    centre_hz = row["centre_hz"]
    return centre_hz - bandwidth_hz / 2.0, centre_hz + bandwidth_hz / 2.0


def _group_localized_lte_rows(rows: list[dict]) -> list[list[dict]]:
    """Duplicate guard, not ragged-EARFCN clustering: two localized rows
    reporting the **same PCI** whose MIB-derived spans **overlap** are one
    physical carrier, confirmed more than once.

    Every row entering this function already carries an exact, confirmed
    centre (D38) -- unlike the pre-D38 gate, Stage C's cell search does not
    fire across a raster's worth of neighbouring EARFCN points for one real
    carrier, so the ragged-EARFCN grouping `_cluster_lte_rows` does is not
    needed here. What can still happen (docs/LTE_CELLSEARCH.md §6 finding 6,
    "covering captures") is the *same* physical carrier being independently
    confirmed at slightly different raster points because more than one
    retained Stage C capture covers it -- this is the guard against
    dispatching a real hardware capture for both.

    A row whose N_RB is not one of the six standard bandwidths is never
    merged with another (its own span cannot be computed) -- it is left as
    its own singleton group, and `dispatch_lte_localized_group` reports the
    `unrecognised_prb_count` finding for it exactly as it always has.
    """
    ordered = sorted(rows, key=lambda r: r["centre_hz"])
    groups: list[list[dict]] = []
    group_spans: list[tuple[float, float] | None] = []
    for row in ordered:
        try:
            low, high = _localized_row_span(row)
        except ValueError:
            groups.append([row])
            group_spans.append(None)
            continue
        pci = _row_pcis(row)  # M25: the whole confirmed-PCI set is the key
        placed = False
        for group, span in zip(groups, group_spans):
            if span is None or _row_pcis(group[0]) != pci:
                continue
            glow, ghigh = span
            if low < ghigh and glow < high:  # overlap
                group.append(row)
                placed = True
                break
        if not placed:
            groups.append([row])
            group_spans.append((low, high))
    return groups


# D74 (operator decision 4, 2026-10-04): a Stage-C-confirmed cell keeps its own
# finding. Keys under `CellReport.extra` and `SurveyFinding.detail` -- diagnostic
# keys under the existing mechanisms, not a schema change
# (docs/PLUGIN_CONTRACT.md §2 rule 9).
CONFIRMATION_KEY = "confirmation"
CONFIRMATION_STAGE_C_PBCH_CRC = "stage_c_pbch_crc"
IDENTITY_STATUS_KEY = "identity_status"
IDENTITY_STATUS_UNVERIFIED = "unverified"
STAGE_C_DECODER_LABEL = "stage_c:lte_cellsearch_file"


def _stage_c_confirmed_cells(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Every cell Stage C CRC-confirmed on `row` (gate `pbch_crc`, a PCI, a
    confirmed MIB), as plain dicts. A row without D38's gate marker confirmed
    nothing (pre-D38 PSS-margin rows) and yields `[]`. A single-cell row that
    carries only the scalar `pci`/`n_rb` fields (no `cells` array) is read from
    those."""
    detail = row.get("detail") or {}
    if detail.get("gate") != "pbch_crc":
        return []
    cells = [
        dict(c) for c in _row_cells(row)
        if c.get("pci") is not None and c.get("mib_found") is not False
    ]
    if not cells and detail.get("pci") is not None:
        cells = [{
            "pci": detail["pci"], "n_rb": detail.get("n_rb"), "cfo_hz": detail.get("cfo_hz"),
            "peak": detail.get("peak"), "psr": detail.get("psr"),
        }]
    return cells


def _stage_e_reason_for_pci(pci: int, reports: list) -> dict[str, Any]:
    """Why Stage E gave `pci` no `CellReport`: the decoder's own per-candidate
    record and fallback outcome when the reports carry a `decode_path`
    (read generically through `.get`, like `_decode_path_detail`), else only
    the fact that no emitted report names it. Never a guess (rule 8)."""
    reported = sorted({r.pci for r in reports if r.pci is not None})
    reason: dict[str, Any] = {
        "reason": "no_cell_report_for_pci", "reported_pcis": reported,
        "reported_confidences": sorted({r.confidence for r in reports}),
    }
    info = _first_extra_value(reports, "decode_path")
    if not isinstance(info, dict):
        return reason
    reason["decode_path"] = info.get("path")
    record = next(
        (c for c in (info.get("candidates") or [])
         if isinstance(c, dict) and c.get("pci") == pci),
        None,
    )
    if record is not None:
        reason["thin_tool"] = {
            k: record.get(k)
            for k in ("confidence", "error", "timed_out", "elapsed_s", "sources",
                      "cellsearch_detections")
            if k in record
        }
    else:
        reason["thin_tool"] = None  # the decoder never named this PCI as a candidate
    fallback = info.get("fallback")
    reason["srsue_fallback_ran"] = isinstance(fallback, dict)
    if isinstance(fallback, dict):
        reason["srsue_fallback"] = {
            "trigger": fallback.get("trigger"),
            "elapsed_s": fallback.get("elapsed_s"),
            "error": fallback.get("error"),
            "pci_in_unverified": pci in (fallback.get("pcis_unverified") or []),
        }
    return reason


def stage_c_confirmed_unrecovered_pairs(
    row: dict[str, Any], reports: list, *, timestamp_utc: str | None,
) -> list[tuple[SurveyFinding, CellReport]]:
    """D74: one `(finding, report)` pair for every PCI Stage C CRC-confirmed on
    the dispatched `row` that Stage E produced NO `CellReport` for, while Stage
    E did produce at least one report for the row.

    The representation needs no contract change: `confidence: "partial"` and
    the `partial` outcome, which `docs/PLUGIN_CONTRACT.md` §2 rule 2 defines as
    "some fields passed a CRC (e.g. PCI from sync, but SIB1 failed)". Only `pci`
    (and `bandwidth_hz` from Stage C's `n_rb`) are set; `plmn`, `cell_id` and
    `tac_lac` stay null. `extra`/`detail` carry `confirmation:
    "stage_c_pbch_crc"` and `identity_status: "unverified"` plus Stage C's own
    evidence and Stage E's reason, so the row cannot be mistaken for a decoded
    or Stage-E-MIB-only cell. A PCI that only Stage E's own `--all-pcis` search
    found is never in `row`'s confirmed cells and gets nothing here. With no
    reports at all the caller's `decode_failed` finding stands (it already names
    the row's PCIs) and this returns `[]`.
    """
    if not reports:
        return []
    reported = {r.pci for r in reports if r.pci is not None}
    ts = timestamp_utc or reports[0].timestamp_utc
    capture_id = row.get("capture_id")
    pairs: list[tuple[SurveyFinding, CellReport]] = []
    for cell in sorted(_stage_c_confirmed_cells(row), key=lambda c: int(c["pci"])):
        pci = int(cell["pci"])
        if pci in reported:
            continue
        n_rb = cell.get("n_rb")
        bandwidth_hz = LTE_PRB_TO_BANDWIDTH_HZ.get(n_rb) if n_rb is not None else None
        stage_c = {
            k: cell.get(k)
            for k in ("n_id_2", "n_rb", "crc_passes", "psr", "peak", "cfo_hz", "frame_type",
                      "cp", "nof_ports", "phich", "sfn", "mib_found")
            if k in cell
        }
        stage_c.update({"gate": "pbch_crc", "capture_id": capture_id})
        stage_e = _stage_e_reason_for_pci(pci, reports)
        basis = {
            CONFIRMATION_KEY: CONFIRMATION_STAGE_C_PBCH_CRC,
            IDENTITY_STATUS_KEY: IDENTITY_STATUS_UNVERIFIED,
            "stage_c": stage_c, "stage_e": stage_e,
        }
        source = f"sigmf:{capture_id}" if capture_id else reports[0].source
        report = CellReport(
            schema_version=reports[0].schema_version, technology="lte", timestamp_utc=ts,
            centre_freq_hz=row["centre_hz"], bandwidth_hz=bandwidth_hz, arfcn=None, band=None,
            cell_id=None, pci=pci, plmn=None, tac_lac=None, rssi_dbm=None, rsrp_dbm=None,
            rsrq_db=None, snr_db=None, decoder=STAGE_C_DECODER_LABEL, source=source,
            confidence="partial", extra=basis,
        )
        finding = SurveyFinding(
            outcome=SurveyOutcome.PARTIAL, timestamp_utc=ts, centre_freq_hz=row["centre_hz"],
            technology="lte", classifier_outcome="classified",
            surrogate_margin_db=row.get("margin_db"), runner_up=row.get("runner_up"),
            runner_up_margin_db=row.get("runner_up_margin_db"),
            block_low_hz=row.get("block_low_hz"), block_high_hz=row.get("block_high_hz"),
            source=source, detail={**basis, "pci": pci, "n_rb": n_rb},
        )
        logger.info(
            "lte %.3f MHz PCI %d: Stage C PBCH-CRC-confirmed, Stage E recovered no "
            "identity -> own partial finding (identity unverified)",
            row["centre_hz"] / 1e6, pci,
        )
        pairs.append((finding, report))
    return pairs


def _lte_cross_check_warnings(
    centre_hz: float, expected_pci: int | None, expected_n_prb: int | None, reports: list,
    expected_pcis: Sequence[int] | None = None,
) -> list[str]:
    """Step 4 task 2: Phase 2's real, full-dwell srsue decode against what
    localized this carrier (Stage C's own confirmed MIB, or Phase 1's offline
    srsue preflight for a row that needed it). A disagreement is recorded as
    a warning and carried into the finding's `detail` -- never reconciled
    silently (CLAUDE.md rule 8): the two measurements stay independently
    visible rather than one overwriting the other.

    With exactly one report the comparison is per-report, as always. With
    several reports (several cells on one carrier, rule 11 -- the LTE thin
    decoder) an additional decoded PCI is expected, not a disagreement: a
    PCI warning is raised only when none of the classified PCIs
    (`expected_pci`, plus `expected_pcis` when the Stage C row carries
    several cells) appears among the decoded PCIs. The PRB comparison stays
    per-report.
    """
    warnings: list[str] = []
    if len(reports) > 1:
        classified = sorted(
            {p for p in (expected_pci, *(expected_pcis or ())) if p is not None}
        )
        decoded = {r.pci for r in reports if r.pci is not None}
        if classified and decoded and not decoded.intersection(classified):
            decoders = ", ".join(sorted({str(r.decoder) for r in reports}))
            classified_text = (
                str(classified[0]) if len(classified) == 1 else "any of " + str(classified)
            )
            warnings.append(
                f"lte {centre_hz / 1e6:.3f} MHz: decoded PCIs {sorted(decoded)} "
                f"({decoders}) do not include the classified PCI {classified_text} "
                "-- recorded, not reconciled"
            )
    if len(reports) == 1 and expected_pci is None and expected_pcis:
        # M25: a single decoded cell against several confirmed ones.
        only = reports[0]
        if only.pci is not None and only.pci not in set(expected_pcis):
            warnings.append(
                f"lte {centre_hz / 1e6:.3f} MHz: decoded PCI {only.pci} is not among the "
                f"classified PCIs {sorted(set(expected_pcis))} -- recorded, not reconciled"
            )
    for report in reports:
        if (
            len(reports) == 1
            and report.pci is not None and expected_pci is not None and report.pci != expected_pci
            and report.pci not in set(expected_pcis or ())  # M25: any confirmed cell is fine
        ):
            warnings.append(
                f"lte {centre_hz / 1e6:.3f} MHz: srsue Found Cell PCI {report.pci} "
                f"disagrees with the classified PCI {expected_pci} -- recorded, not reconciled"
            )
        report_prb = (report.extra or {}).get("dl_prb")
        if report_prb is not None and expected_n_prb is not None and report_prb != expected_n_prb:
            warnings.append(
                f"lte {centre_hz / 1e6:.3f} MHz: srsue PRB {report_prb} disagrees with "
                f"the classified N_RB {expected_n_prb} -- recorded, not reconciled"
            )
    return warnings


def dispatch_lte_localized_group(
    members: list[dict],
    *,
    timestamps: dict[int, str],
    capturer: TechnologySessionPool,
    output_root: Path,
    session_id: str,
    keep_iq: bool,
    confirmed_carriers: list[ConfirmedLteCarrier],
    decode_pool: "DecodePool | None" = None,
    use_hints: bool = False,
) -> tuple[list, list[str]] | tuple["DeferredDispatch", list[str]]:
    """One duplicate-guarded group of Stage C cell-search-classified LTE rows
    (`_group_localized_lte_rows`, docs/LTE_CELLSEARCH.md D38) -> at most one
    real targeted capture + decode.

    Every member already carries an exact centre, a confirmed PCI and N_RB
    from Stage C's own raster cell search -- a detection, an identity and a
    localisation all at once (docs/LTE_CELLSEARCH.md §1). **No offline srsue
    localization runs here at all**: the offline preflight
    `dispatch_lte_cluster` pays (`localize_candidate` against retained Stage C
    IQ) existed only because the pre-D38 PSS-margin classifier could not
    localise a carrier's true centre from a ragged run of adjacent-EARFCN
    fires; D38's classifier already did that localisation during Stage C, so
    there is nothing left for Stage E to spend an offline `srsue` search on.

    **Winner selection** is the highest-margin member of the group (ties
    broken by centre, via the stable sort in `_group_localized_lte_rows`) --
    every other member is a duplicate confirmation of the same physical
    carrier and is recorded, never separately dispatched or separately
    findinged (`duplicate_centres` in the winning finding's `detail`).

    **Confirmed-carrier suppression** is unchanged from `dispatch_lte_cluster`
    (D37): a member whose centre falls strictly inside an already-confirmed
    carrier's span (this run, from either dispatch path) is never attempted,
    logged and recorded rather than silently dropped.

    **Cross-check** (step 4 task 2): once Phase 2's real capture decodes,
    srsue's own Found Cell PCI/PRB are compared against Stage C's classified
    PCI/N_RB and any disagreement is recorded as a warning in the finding's
    detail, never reconciled (`_lte_cross_check_warnings`).
    """
    ordered = sorted(members, key=lambda r: -(r.get("margin_db") or float("-inf")))
    warnings: list[str] = []
    suppressed: list[dict[str, Any]] = []
    to_try: list[dict[str, Any]] = []
    for row in ordered:
        covering = confirmed_span_covering(confirmed_carriers, row["centre_hz"])
        if covering is None:
            to_try.append(row)
            continue
        entry = {
            "centre_hz": row["centre_hz"],
            "confirmed_centre_hz": covering.centre_hz,
            "confirmed_bandwidth_hz": covering.bandwidth_hz,
            "confirmed_pci": covering.pci,
            "confirmed_span_low_hz": covering.low_hz,
            "confirmed_span_high_hz": covering.high_hz,
        }
        suppressed.append(entry)
        logger.info("lte %s", _suppression_message(entry))

    if not to_try:
        # Every member of this group duplicates an already-confirmed
        # carrier. Recorded via logging/warnings (CLAUDE.md rule 8), not a
        # finding: nothing was attempted, and a decode_failed/energy finding
        # would misrepresent a non-attempt as a decode outcome.
        for entry in suppressed:
            warnings.append(_suppression_message(entry))
        return [], warnings

    winner, *duplicates = to_try
    detail = winner["detail"]
    pcis = _row_pcis(winner)  # M25: every confirmed PCI on the row (rule 11)
    pci = pcis[0] if len(pcis) == 1 else None
    pci_text = str(pcis[0]) if len(pcis) == 1 else "/".join(str(p) for p in pcis)
    n_rb = _row_n_rb(winner)
    pci_detail = (
        {"localized_pci": pci} if pci is not None
        else {"localized_pci": None, "localized_pcis": pcis}
    )

    duplicate_entries = [
        {"centre_hz": d["centre_hz"], "capture_index": d.get("capture_index"),
         "margin_db": d.get("margin_db")}
        for d in duplicates
    ]
    if duplicate_entries:
        msg = (
            f"lte {winner['centre_hz'] / 1e6:.3f} MHz PCI {pci_text}: "
            f"{len(duplicate_entries)} duplicate raster centre(s) skipped "
            "(same PCI, overlapping MIB-derived span): " +
            ", ".join(f"{d['centre_hz'] / 1e6:.3f} MHz" for d in duplicate_entries)
        )
        logger.info(msg)
        warnings.append(msg)

    try:
        bandwidth_hz = bandwidth_for_prb(n_rb)
    except ValueError as exc:
        logger.warning("lte %.3f MHz: %s", winner["centre_hz"] / 1e6, exc)
        warnings.append(str(exc))
        timestamp_utc = timestamps.get(winner["capture_index"]) or datetime.now(UTC).isoformat()
        finding = decode_failed_finding(
            timestamp_utc=timestamp_utc, centre_hz=winner["centre_hz"], technology="lte",
            surrogate_margin_db=winner.get("margin_db"), runner_up=winner.get("runner_up"),
            runner_up_margin_db=winner.get("runner_up_margin_db"),
            block_low_hz=winner.get("block_low_hz"), block_high_hz=winner.get("block_high_hz"),
            detail={
                "reason": "unrecognised_prb_count", "n_prb": n_rb,
                "localized_centre_hz": winner["centre_hz"], "pci": pci, "pcis": pcis,
                "duplicate_centres": duplicate_entries, "suppressed_centres": suppressed,
            },
        )
        return [(finding, None)], warnings

    # This row's own confirmed MIB is what confirms the carrier -- recorded
    # before Phase 2 runs, so a later group/cluster in the same dispatch can
    # be suppressed against it even if Phase 2's own capture ends up
    # unverified/partial (matching dispatch_lte_cluster's D37 semantics).
    for confirmed_pci in pcis:
        confirmed_carriers.append(ConfirmedLteCarrier(
            centre_hz=winner["centre_hz"], bandwidth_hz=bandwidth_hz, pci=confirmed_pci,
        ))

    hint = _hint_for_row("lte", winner, use_hints)
    reports, source, capture_detail, capture_warnings, timing, future = _capture_and_decode(
        technology="lte", centre_hz=winner["centre_hz"], bandwidth_hz=bandwidth_hz,
        capture_index=winner["capture_index"], capturer=capturer, output_root=output_root,
        session_id=session_id, keep_iq=keep_iq, decode_pool=decode_pool,
        hint=hint, use_hints=use_hints,
    )
    warnings.extend(capture_warnings)
    _warnings_so_far = list(warnings)

    # M17 task 4: identical tail, whether the decode ran inline or in a
    # worker. `warnings` is rebuilt from the snapshot taken above rather than
    # appended to the enclosing list, so resolving a deferred item twice
    # could not double-count a cross-check warning.
    def _finalize(reports, timing) -> tuple[list, list]:
        warnings = list(_warnings_so_far)
        decode_hint_detail = _decode_hint_detail(use_hints, hint, reports)
        srsue_retry_detail = _srsue_retry_detail(reports)
        decode_path_detail = _decode_path_detail(reports)
        if reports:
            cross_check = _lte_cross_check_warnings(
                winner["centre_hz"], pci, n_rb, reports,
                expected_pcis=pcis,
            )
            warnings.extend(cross_check)
            pairs = findings_for_reports(
                reports, tile_index=None, surrogate_margin_db=winner.get("margin_db"),
                runner_up=winner.get("runner_up"),
                runner_up_margin_db=winner.get("runner_up_margin_db"),
                detail={
                    **pci_detail, "n_rb": n_rb,
                    **({"duplicate_centres": duplicate_entries} if duplicate_entries else {}),
                    **({"suppressed_centres": suppressed} if suppressed else {}),
                    **({"timing": timing} if timing else {}),
                    **({"cross_check_warnings": cross_check} if cross_check else {}),
                    **({"decode_hint": decode_hint_detail} if decode_hint_detail else {}),
                    **({"srsue_retry": srsue_retry_detail} if srsue_retry_detail else {}),
                    **({"decode_path": decode_path_detail} if decode_path_detail else {}),
                },
            )
            pairs = list(pairs) + stage_c_confirmed_unrecovered_pairs(
                winner, reports, timestamp_utc=timestamps.get(winner["capture_index"]),
            )
            return [(f, r) for f, r in pairs], warnings

        # Phase 2's capture/decode step itself failed -- Stage C's MIB still
        # stands as confirmed (recorded above); this finding is about Phase 2's
        # own failure.
        timestamp_utc = (
            timestamps.get(winner["capture_index"]) or datetime.now(UTC).isoformat()
        )
        finding = decode_failed_finding(
            timestamp_utc=timestamp_utc, centre_hz=winner["centre_hz"], technology="lte",
            surrogate_margin_db=winner.get("margin_db"), runner_up=winner.get("runner_up"),
            runner_up_margin_db=winner.get("runner_up_margin_db"),
            block_low_hz=winner.get("block_low_hz"), block_high_hz=winner.get("block_high_hz"),
            source=source,
            detail={
                **(capture_detail or {}),
                **pci_detail, "n_rb": n_rb,
                "duplicate_centres": duplicate_entries, "suppressed_centres": suppressed,
                **({"timing": timing} if timing else {}),
                **({"decode_hint": decode_hint_detail} if decode_hint_detail else {}),
                **({"srsue_retry": srsue_retry_detail} if srsue_retry_detail else {}),
            },
        )
        return [(finding, None)], warnings

    if future is not None:
        return DeferredDispatch(
            future=future, finalize=_finalize, source=source, detail=capture_detail,
            warnings=list(warnings), timing=dict(timing),
        ), []
    return _finalize(reports, timing)


def dispatch_lte_cluster(
    members: list[dict],
    *,
    stage_c_captures: list[dict],
    dwell_s: float,
    timestamps: dict[int, str],
    capturer: TechnologySessionPool,
    output_root: Path,
    session_id: str,
    keep_iq: bool,
    confirmed_carriers: list[ConfirmedLteCarrier],
    decode_pool: "DecodePool | None" = None,
    use_hints: bool = False,
) -> tuple[list, list[str]] | tuple["DeferredDispatch", list[str]]:
    """One cluster of ragged-EARFCN LTE fires -> at most one real targeted
    capture + decode, not one per member (M18, two-phase dispatch).

    **Step 4 (docs/LTE_CELLSEARCH.md, D38) narrows this function's scope.**
    Since Stage C classifies LTE on a confirmed MIB (an exact centre, PCI and
    N_RB, obtained during classification itself), a `classified` row
    ordinarily needs none of this: `main()` routes it to
    `dispatch_lte_localized_group` instead, which takes one real capture
    directly at the row's own centre, no offline localization at all. This
    function now runs only for the rows that D38 does not resolve --
    `_split_localized_lte_rows`'s `needs_offline_localization`: several cells
    decoded at one centre (`pci` ambiguous by `row_detail()`'s own rule) or a
    pre-D38 `scores.jsonl`/technology-agnostic test fixture with no
    `detail["gate"]` at all. For those rows, the reasoning below (which
    predates D38) still holds.

    docs/SURVEY.md §9V.1/§9V.9-10: the 2.00 dB LTE gate does not localise --
    a real carrier fires across several adjacent EARFCN raster points
    (measured: 229 raw fires -> 34 clusters over three live sessions). The
    original clustered dispatch tried one real *hardware* recapture per
    member and stopped as soon as any member's plugin call returned a
    non-empty `reports` list -- which is wrong, because `LtePlugin.decode()`
    always returns exactly one `CellReport` (`confidence="unverified"` when
    no cell was found, never `[]`), so it stopped at the very first member
    regardless of whether that member held a real cell.

    **Phase 1 -- offline localization + MIB preflight.** Every member is
    tried margin-descending against the *retained Stage C IQ* already on
    disk (`cellscan.survey.lte_localize.localize_candidate`): a bounded,
    MIB-only `srsue` search with a 15 s timeout, no hardware capture. A
    member succeeds only on an actually parsed MIB -- `"cell_found"`, never
    the mere existence of a report. If nothing produces a MIB, **zero**
    hardware captures are taken for the whole cluster and exactly one
    `decode_failed` finding is emitted, attributed to the best-margin
    attempted member, listing every attempted centre and its outcome.

    **Phase 2 -- one real targeted capture, at the MIB-derived bandwidth.**
    The winning member's MIB carries the true PRB count, inverted to a
    channel bandwidth via `cellscan.model.lte_constants.bandwidth_for_prb` --
    never Stage B's occupied-block guess. One 20 s capture is taken at the
    localized centre and that bandwidth, and the full `LtePlugin.decode()`
    runs to obtain PLMN/cell identity/TAC. Whatever confidence that capture
    reaches (including `"partial"` or `"unverified"`) is reported honestly;
    Phase 1's MIB is what confirms the carrier for suppression purposes,
    independent of Phase 2's own outcome.

    **Confirmed-carrier suppression.** A member whose centre falls strictly
    inside an already-confirmed carrier's span (this run) is never attempted
    at all -- logged and recorded in `warnings`, per CLAUDE.md rule 8, but
    without a duplicate finding or a duplicate hardware capture. This is an
    explicit, operator-authorized deviation from the safer "annotate, never
    skip" design `docs/ROADMAP.md` M19 lays out for the same question: M19
    is unauthorized and gated behind its own live-sweep measurement, and
    this session was told directly to implement the skip now rather than
    wait for that gate.
    """
    ordered = sorted(members, key=lambda r: -(r.get("margin_db") or float("-inf")))
    warnings: list[str] = []
    suppressed: list[dict[str, Any]] = []
    to_try: list[dict[str, Any]] = []
    for row in ordered:
        covering = confirmed_span_covering(confirmed_carriers, row["centre_hz"])
        if covering is None:
            to_try.append(row)
            continue
        entry = {
            "centre_hz": row["centre_hz"],
            "confirmed_centre_hz": covering.centre_hz,
            "confirmed_bandwidth_hz": covering.bandwidth_hz,
            "confirmed_pci": covering.pci,
            "confirmed_span_low_hz": covering.low_hz,
            "confirmed_span_high_hz": covering.high_hz,
        }
        suppressed.append(entry)
        logger.info("lte %s", _suppression_message(entry))

    if not to_try:
        # Every member of this cluster duplicates an already-confirmed
        # carrier. Recorded via logging/warnings (CLAUDE.md rule 8), not a
        # finding: nothing was attempted, and a decode_failed/energy finding
        # would misrepresent a non-attempt as a decode outcome.
        for entry in suppressed:
            warnings.append(_suppression_message(entry))
        return [], warnings

    attempts: list[dict[str, Any]] = []
    winner_row: dict[str, Any] | None = None
    winner_result = None
    for row in to_try:
        result = localize_candidate(
            row["centre_hz"], stage_c_captures, dwell_s, timeout_s=MEMBER_TIMEOUT_S,
        )
        attempts.append({"centre_hz": row["centre_hz"], "outcome": result.outcome})
        for missing in result.missing_iq_files:
            msg = f"retained IQ missing for {row['centre_hz'] / 1e6:.3f} MHz: {missing}"
            logger.warning(msg)
            warnings.append(msg)
        if result.outcome != "cell_found":
            continue
        if result.n_id_2_agrees is False:
            msg = (
                f"{row['centre_hz'] / 1e6:.3f} MHz: PCI {result.pci} mod 3 "
                f"({result.pci_mod_3}) disagrees with the detector's resolved "
                f"N_ID^(2) ({result.resolved_n_id_2}) -- recorded, not rejected"
            )
            logger.warning(msg)
            warnings.append(msg)
        winner_row, winner_result = row, result
        break

    if winner_row is None or winner_result is None:
        logger.info(
            "lte cluster [%d members, %.3f-%.3f MHz]: no MIB after %d/%d "
            "offline attempt(s), zero hardware captures",
            len(members), min(m["centre_hz"] for m in members) / 1e6,
            max(m["centre_hz"] for m in members) / 1e6, len(attempts), len(to_try),
        )
        best = to_try[0]
        timestamp_utc = timestamps.get(best["capture_index"]) or datetime.now(UTC).isoformat()
        finding = decode_failed_finding(
            timestamp_utc=timestamp_utc, centre_hz=best["centre_hz"], technology="lte",
            surrogate_margin_db=best.get("margin_db"), runner_up=best.get("runner_up"),
            runner_up_margin_db=best.get("runner_up_margin_db"),
            block_low_hz=best.get("block_low_hz"), block_high_hz=best.get("block_high_hz"),
            detail={
                "cluster_n_members": len(members),
                "cluster_span_low_hz": min(m["centre_hz"] for m in members),
                "cluster_span_high_hz": max(m["centre_hz"] for m in members),
                "attempted_centres": attempts,
                "suppressed_centres": suppressed,
                **_handoff_fallback_detail(members),
            },
        )
        return [(finding, None)], warnings

    logger.info(
        "lte cluster [%d members, %.3f-%.3f MHz]: MIB found at %.3f MHz "
        "(%d PRB) after %d/%d offline attempt(s)",
        len(members), min(m["centre_hz"] for m in members) / 1e6,
        max(m["centre_hz"] for m in members) / 1e6, winner_row["centre_hz"] / 1e6,
        winner_result.n_prb, len(attempts), len(to_try),
    )

    try:
        bandwidth_hz = bandwidth_for_prb(winner_result.n_prb)
    except ValueError as exc:
        logger.warning("lte %.3f MHz: %s", winner_row["centre_hz"] / 1e6, exc)
        warnings.append(str(exc))
        timestamp_utc = timestamps.get(winner_row["capture_index"]) or datetime.now(UTC).isoformat()
        finding = decode_failed_finding(
            timestamp_utc=timestamp_utc, centre_hz=winner_row["centre_hz"], technology="lte",
            surrogate_margin_db=winner_row.get("margin_db"), runner_up=winner_row.get("runner_up"),
            runner_up_margin_db=winner_row.get("runner_up_margin_db"),
            block_low_hz=winner_row.get("block_low_hz"), block_high_hz=winner_row.get("block_high_hz"),
            detail={
                "reason": "unrecognised_prb_count", "n_prb": winner_result.n_prb,
                "localized_centre_hz": winner_row["centre_hz"], "pci": winner_result.pci,
                "attempted_centres": attempts, "suppressed_centres": suppressed,
            },
        )
        return [(finding, None)], warnings

    # Phase 1's MIB is what confirms this carrier -- recorded before Phase 2
    # runs, so a later cluster in the same dispatch can be suppressed
    # against it even if Phase 2's own capture ends up unverified/partial.
    confirmed_carriers.append(ConfirmedLteCarrier(
        centre_hz=winner_row["centre_hz"], bandwidth_hz=bandwidth_hz, pci=winner_result.pci,
    ))

    hint = _hint_for_row("lte", winner_row, use_hints)
    reports, source, detail, phase2_warnings, timing, future = _capture_and_decode(
        technology="lte", centre_hz=winner_row["centre_hz"], bandwidth_hz=bandwidth_hz,
        capture_index=winner_row["capture_index"], capturer=capturer, output_root=output_root,
        session_id=session_id, keep_iq=keep_iq, decode_pool=decode_pool,
        hint=hint, use_hints=use_hints,
    )
    warnings.extend(phase2_warnings)
    _warnings_so_far = list(warnings)

    # M17 task 4: identical tail, inline decode or worker decode.
    def _finalize(reports, timing) -> tuple[list, list]:
        warnings = list(_warnings_so_far)
        decode_hint_detail = _decode_hint_detail(use_hints, hint, reports)
        srsue_retry_detail = _srsue_retry_detail(reports)
        decode_path_detail = _decode_path_detail(reports)
        if reports:
            cross_check = _lte_cross_check_warnings(
                winner_row["centre_hz"], winner_result.pci, winner_result.n_prb, reports,
                expected_pcis=[
                    c["pci"] for c in _row_cells(winner_row) if c.get("pci") is not None
                ] or None,
            )
            warnings.extend(cross_check)
            pairs = findings_for_reports(
                reports, tile_index=None, surrogate_margin_db=winner_row.get("margin_db"),
                runner_up=winner_row.get("runner_up"),
                runner_up_margin_db=winner_row.get("runner_up_margin_db"),
                detail={
                    **({"timing": timing} if timing else {}),
                    **({"cross_check_warnings": cross_check} if cross_check else {}),
                    **({"decode_hint": decode_hint_detail} if decode_hint_detail else {}),
                    **({"srsue_retry": srsue_retry_detail} if srsue_retry_detail else {}),
                    **({"decode_path": decode_path_detail} if decode_path_detail else {}),
                    **_handoff_fallback_detail(members),
                },
            )
            pairs = list(pairs) + stage_c_confirmed_unrecovered_pairs(
                winner_row, reports, timestamp_utc=timestamps.get(winner_row["capture_index"]),
            )
            return [(f, r) for f, r in pairs], warnings

        # Phase 2's capture/decode step itself failed (rejected capture,
        # capture-tool error, or no registered plugin) -- Phase 1's MIB still
        # stands as confirmed (recorded above); this finding is about Phase 2's
        # own failure, carrying Phase 1's localization for the record.
        timestamp_utc = (
            timestamps.get(winner_row["capture_index"]) or datetime.now(UTC).isoformat()
        )
        finding = decode_failed_finding(
            timestamp_utc=timestamp_utc, centre_hz=winner_row["centre_hz"], technology="lte",
            surrogate_margin_db=winner_row.get("margin_db"),
            runner_up=winner_row.get("runner_up"),
            runner_up_margin_db=winner_row.get("runner_up_margin_db"),
            block_low_hz=winner_row.get("block_low_hz"),
            block_high_hz=winner_row.get("block_high_hz"),
            source=source,
            detail={
                **(detail or {}),
                "localized_pci": winner_result.pci, "n_prb": winner_result.n_prb,
                "attempted_centres": attempts, "suppressed_centres": suppressed,
                **({"timing": timing} if timing else {}),
                **({"decode_hint": decode_hint_detail} if decode_hint_detail else {}),
                **({"srsue_retry": srsue_retry_detail} if srsue_retry_detail else {}),
            },
        )
        return [(finding, None)], warnings

    if future is not None:
        return DeferredDispatch(
            future=future, finalize=_finalize, source=source, detail=detail,
            warnings=list(warnings), timing=dict(timing),
        ), []
    return _finalize(reports, timing)


def _warn_cross_batch_adjacency(
    batch: list[dict[str, Any]],
    previous_centres: list[tuple[float, str]],
    warnings: list[str],
    gap_hz: float = CLUSTER_GAP_HZ,
) -> None:
    """Check the assumption `_plan_batch` relies on, rather than trusting it.

    Grouping happens inside a batch, so a cluster or run that *should* have
    spanned two batches would be silently split into two smaller ones. Stage
    A's blocks are separated by unoccupied spectrum wider than either
    grouping gap, so this should never happen -- but "should never" is not a
    measurement. Any classified row within `gap_hz` of a classified row from
    an earlier batch, in the same technology, is recorded as a warning so it
    reaches the operator instead of being assumed away (CLAUDE.md rule 8).

    A warning here is not an error and changes no dispatch decision: both
    rows are still dispatched, just as members of two groups rather than
    one. It means the per-block batching met a case its rationale did not
    predict, and that the block geometry deserves a look.
    """
    for row in batch:
        if row.get("outcome") != "classified":
            continue
        technology = row.get("technology") or ""
        for centre_hz, previous_technology in previous_centres:
            if previous_technology != technology:
                continue
            if abs(row["centre_hz"] - centre_hz) <= gap_hz:
                message = (
                    f"{row['centre_hz'] / 1e6:.3f} MHz ({technology}) is within "
                    f"{gap_hz / 1e3:.0f} kHz of {centre_hz / 1e6:.3f} MHz "
                    "dispatched in an earlier batch -- a group that spans two "
                    "Stage C blocks; both were dispatched, as two groups"
                )
                logger.warning("%s", message)
                warnings.append(message)
                break


def _other_row_key(row: dict[str, Any]) -> str:
    """Checkpoint key for an `other_rows` entry: `(technology, round(centre_hz))`,
    not list index -- a re-invocation whose `scores.jsonl` reorders or drops
    unrelated rows must still recognise the same candidate as already done.
    """
    return f"{row.get('technology')}|{round(row['centre_hz'])}"


def _cluster_key(cluster: list[dict[str, Any]]) -> str:
    """Checkpoint key for an `lte_clusters` entry: the cluster's member centre
    set (rounded, sorted), not list index -- stable across a re-invocation
    even if clustering re-groups rows differently due to an unrelated change,
    as long as the same members are present.
    """
    centres = sorted(round(r["centre_hz"]) for r in cluster)
    return "lte:" + ",".join(str(c) for c in centres)


def _localized_group_key(group: list[dict[str, Any]]) -> str:
    """Checkpoint key for a `dispatch_lte_localized_group` entry -- same
    member-centre-set shape as `_cluster_key`, distinctly prefixed so a
    localized group and a legacy (offline-localized) cluster can never
    collide on the same checkpoint key even if they happened to share a
    member-centre set.
    """
    centres = sorted(round(r["centre_hz"]) for r in group)
    return "lte_localized:" + ",".join(str(c) for c in centres)


def is_infrastructure_capture_failure(pairs: list) -> bool:
    """Whether a dispatched item's recorded findings include a capture that
    failed for an infrastructure reason (M30, D75), so `--resume` must try the
    item again.

    The three cases are told apart by the exception `_capture_and_decode`
    caught, which is recorded in the finding's `detail`:

      * `capture_error`    -- `CaptureError`: the OTA capture tool error exit or
        error response (a write failure, for one), a dead or desynchronised
        session, a timeout, missing or truncated output (`MalformedSigMFError`
        / `InterruptedCaptureError`, re-raised as `CaptureError`). Not done.
      * `capture_rejected` -- `CaptureRejected`: the capture was written and
        the CLAUDE.md rule 3 quality checks refused it. Surfaced and recorded,
        never silently retried: done, as before M30.
      * neither            -- the capture succeeded and the decode produced no
        cell, or the item decoded: done, as before M30.
    """
    for finding, _report in pairs:
        if finding.outcome.value == "decode_failed" and (finding.detail or {}).get("capture_error"):
            return True
    return False


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"done": []}
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning("dispatch checkpoint %s is corrupt; treating as empty", path)
        return {"done": []}
    if "done" not in payload:
        return {"done": []}
    return payload


def _write_checkpoint(path: Path, done: set[str]) -> None:
    """Atomic (temp-file + os.replace), same pattern as Stage C's own
    `_write_manifest` -- a reader must never observe a torn checkpoint."""
    payload = {"done": sorted(done)}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def _summarize_row_timings(row_timings: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Step 4 task 4 (deduplicated by capture job, M26): `row_timings` (one
    entry per *finding*, each carrying its capture job's timing) ->
    per-technology `{count, capture_s_total, decode_s_total, mean_s,
    finding_rows, raw_capture_s_total, raw_decode_s_total}`, for the
    stage-status detail and the end-of-run log line. Pure arithmetic over
    already-measured wall-clock figures -- no RF/DSP meaning attached, same
    boundary `cellscan/survey/stage_status.py` documents for itself.

    Several cells decoded from one capture (WCDMA, NR, multi-cell LTE) each
    become their own finding (CLAUDE.md rule 11) and each carries the same
    job's capture/decode wall time. Summing findings therefore counted one
    job's time once per cell. The unit here is the capture job, keyed by
    `(technology, capture_job_id)`; a row with no `capture_job_id` (a capture
    that failed before it had a source) is its own job, never merged. The
    job's time is taken once, from its first row. `finding_rows` and the
    `raw_*` totals keep the old per-finding sums, named for what they are, so
    the two views can be compared. These are job wall durations, not CPU time.
    """
    by_tech: dict[str, dict[str, float]] = {}
    seen_jobs: set[tuple[str, str]] = set()
    for row in row_timings:
        tech = row.get("technology") or "unknown"
        bucket = by_tech.setdefault(
            tech,
            {"count": 0, "capture_s_total": 0.0, "decode_s_total": 0.0,
             "finding_rows": 0, "raw_capture_s_total": 0.0, "raw_decode_s_total": 0.0},
        )
        bucket["finding_rows"] += 1
        bucket["raw_capture_s_total"] += row.get("capture_s") or 0.0
        bucket["raw_decode_s_total"] += row.get("decode_s") or 0.0
        job_id = row.get("capture_job_id")
        if job_id is not None:
            if (tech, job_id) in seen_jobs:
                continue
            seen_jobs.add((tech, job_id))
        bucket["count"] += 1
        bucket["capture_s_total"] += row.get("capture_s") or 0.0
        bucket["decode_s_total"] += row.get("decode_s") or 0.0
    for bucket in by_tech.values():
        total_s = bucket["capture_s_total"] + bucket["decode_s_total"]
        bucket["mean_s"] = round(total_s / bucket["count"], 3) if bucket["count"] else 0.0
        for key in ("capture_s_total", "decode_s_total", "raw_capture_s_total", "raw_decode_s_total"):
            bucket[key] = round(bucket[key], 3)
    return by_tech


def _peak_over_floor_db(productive, capture_index: int) -> float | None:
    if capture_index >= len(productive):
        return None
    block, _ = productive[capture_index]
    return block.peak_over_floor_db


def _delete(meta_path: Path, keep: bool) -> None:
    if keep:
        return
    related = sorted(meta_path.parent.glob(f"{meta_path.stem}*.sigmf-meta"))
    delete_all_iq(related)


def main(
    argv: list[str] | None = None,
    *,
    row_batches: "Iterable[list[dict[str, Any]]] | None" = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True,
                        help="the Stage C classification session, for capture timestamps")
    parser.add_argument("--output-root", type=Path, default=Path("ota_dataset"))
    parser.add_argument("--sweep-id", required=True)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--sqlite-output", type=Path, default=Path("cellscan_output.sqlite3"))
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--only", type=float, nargs="*", default=None,
                        help="dispatch only these candidate centres (Hz)")
    parser.add_argument("--keep-iq", action="store_true")
    parser.add_argument(
        "--gsm-neighbour-dedup", action="store_true",
        help=("optionally skip a lower-margin GSM neighbour after a full decode; "
              "may omit a distinct adjacent-channel cell, so off by default"),
    )
    parser.add_argument(
        "--decode-workers", type=int, default=_DEFAULT_DECODE_WORKERS,
        help=(
            "decode worker processes (M17 task 4). Decodes run off the capture "
            "thread so the radio session moves straight on to the next capture; "
            "at most 2x this many decodes are ever in flight, which bounds how "
            "much retained IQ is waiting to be deleted. 0 decodes inline, the "
            "pre-M17 behaviour."
        ),
    )
    parser.add_argument(
        "--decode-hints",
        dest="decode_hints", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "survey speed plan phase 3, docs/PLUGIN_CONTRACT.md §6. Let a "
            "decode reuse Stage C's own classification evidence as a hint "
            "(LTE's confirmed n_rb=75, NR's confirmed scs_khz/duplex) to "
            "skip straight to the pass that evidence predicts will decode, "
            "with a mandatory fall-back to today's full search whenever the "
            "hinted attempt does not itself produce a decodable result. "
            "**On by default** (operator decision 2026-09-26); "
            "`--no-decode-hints` is the kill switch. A plugin with no hint "
            "support (WCDMA, GSM) is unaffected either way; with hints off, "
            "every plugin's plain decode() runs exactly as it always has."
        ),
    )
    parser.add_argument(
        "--lte-srsue-retry", action="store_true",
        help=(
            "survey speed plan phase 3, 2026-09-26. LTE only: when an "
            "srsue pass's own stop reason is a timeout (not EOF, not a "
            "clean stop-marker finish -- cellscan/decoders/lte/"
            "srsue_runner.py's STOP_REASON_*), run exactly one clean retry "
            "(a fresh srsue process, identical input) at "
            "--lte-srsue-retry-timeout-s before giving up. Evidence: srsue "
            "sporadically stalls under CPU/disk-I/O perturbation until the "
            "120s timeout, then decodes the same file in ~1.5s on a fresh "
            "run (docs/SURVEY_SPEED_PHASE3_20260926.md). Retrying a pass "
            "that timed out with no `Found Cell:` line at all is a "
            "separate switch, --lte-srsue-retry-on-no-cell (off by "
            "default even with this on). **Off by default.**"
        ),
    )
    parser.add_argument(
        "--lte-srsue-retry-timeout-s", type=float, default=lte_plugin.DEFAULT_RETRY_TIMEOUT_S,
        help=(
            "timeout for the one clean srsue retry, when --lte-srsue-retry "
            "is on. Default 60.0s -- set from the Phase 3 retry-timeout "
            "experiment's measured results, docs/SURVEY_SPEED_PHASE3_20260926.md, "
            "docs/ARCHITECTURE.md D57."
        ),
    )
    parser.add_argument(
        "--lte-srsue-retry-on-no-cell", action="store_true",
        help=(
            "with --lte-srsue-retry on, also retry a pass that timed out "
            "with no `Found Cell:` line at all (e.g. 2560 MHz, always "
            "unverified after 120s) -- a separately switchable sub-option "
            "because whether that case is worth retrying is still an open "
            "experiment. **Off by default even when --lte-srsue-retry is "
            "on.**"
        ),
    )
    parser.add_argument(
        "--lte-thin-decoder",
        dest="lte_thin_decoder", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "M21.2, docs/ARCHITECTURE.md D61. LTE only: decode with "
            "tools/lte_sib1_file (one run per MIB-confirmed candidate PCI) "
            "first, falling back to the srsue path unless every candidate "
            "decoded. The same setting configures the parent process's "
            "registered LTE plugin (which extracts the decode hint) and "
            "every decode worker's. **On by default** "
            "since 2026-10-02 (operator decision); `--no-lte-thin-decoder` is the "
            "kill switch (the srsue-only path)."
        ),
    )
    parser.add_argument(
        "--nr-reduced-search", dest="nr_reduced_search",
        action=argparse.BooleanOptionalAction, default=False,
        help=(
            "M32, docs/ARCHITECTURE.md D77 (EXPERIMENTAL, **default OFF**). NR only: the "
            "registered NrPlugin skips configuration-identical duplex hypotheses "
            "(R1a/R1b) and runs each hypothesis's first 4 windows before continuing "
            "only on CSI-search evidence. Needs --nr-native-windows; when the evidence "
            "cannot be read the hypothesis gets the full search, recorded. NR is never "
            "disabled."
        ),
    )
    parser.add_argument(
        "--nr-sib1", dest="nr_sib1",
        action=argparse.BooleanOptionalAction, default=False,
        help=(
            "M14, docs/ARCHITECTURE.md D83 (**default OFF**). NR only: the registered NrPlugin "
            "declares 30.72 MS/s and, for each CRC-valid MIB with a Type0-PDCCH CORESET "
            "(k_SSB <= 23), runs tools/nr_sib1_file to fill plmn, tac_lac and cell_id from a "
            "CRC-passing SIB1. Validated on synthetic signals and srsRAN's reference vector only. "
            "--no-nr-sib1 is the default."
        ),
    )
    parser.add_argument(
        "--nr-native-windows", dest="nr_native_windows",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "M29, docs/ARCHITECTURE.md D73. NR only: the registered NrPlugin runs "
            "each hypothesis's windows in one tools/nr_ssb_windows_file process "
            "instead of one ssb_file_test process per window, with a recorded "
            "per-hypothesis fallback to the stock path. **On by default** "
            "since 2026-10-04 (operator decision); `--no-nr-native-windows` is the "
            "kill switch (the stock ssb_file_test path)."
        ),
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="dispatch checkpoint path (row/cluster-level resume); "
        "default: <scores parent>/dispatch_checkpoint.json",
    )
    parser.add_argument("--location-lat", type=float, default=None)
    parser.add_argument("--location-lon", type=float, default=None)
    parser.add_argument("--location-label", default=None)
    parser.add_argument("--location-source", choices=["manual", "gps", "estimated"], default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Survey speed plan phase 3, 2026-09-26: a generic "plugin options"
    # mapping keyed by technology's own constructor kwargs -- built once
    # here from the CLI flags, threaded to both the parent-process
    # registration below and every decode worker's own (`DecodePool`'s
    # `initargs`), never inspected or branched on by technology name
    # anywhere else in this file.
    lte_options: dict[str, Any] = {
        "srsue_retry": args.lte_srsue_retry,
        "retry_timeout_s": args.lte_srsue_retry_timeout_s,
        "retry_on_no_cell": args.lte_srsue_retry_on_no_cell,
        # M21.2: the parent's registered instance is the one `_hint_for_row`
        # calls `hint_from_row` on, so it must be configured exactly like the
        # workers' instances that decode (same dict, both registrations).
        "thin_decoder": args.lte_thin_decoder,
    }
    nr_options: dict[str, Any] = (
        {"native_windows": True} if args.nr_native_windows else {}
    )
    if args.nr_reduced_search:
        nr_options["reduced_search"] = True        # M32, D77 (experimental, default off)
    if args.nr_sib1:
        nr_options["sib1"] = True                  # M14, D83 (default off)
    if nr_options:
        _register_all(lte_options, nr_options)
    else:
        _register_all(lte_options)
    session_id = args.session_id or args.sweep_id

    def _filter_only(batch: list[dict]) -> list[dict]:
        if args.only is None:
            return batch
        wanted = {round(f) for f in args.only}
        return [r for r in batch if round(r["centre_hz"]) in wanted]

    # Pipelining (step 3). `row_batches` is the sequence of row groups this
    # run dispatches, in order. The default -- and every existing caller,
    # every unit test, and any hand invocation from the command line -- is a
    # **single** batch holding the whole of `scores.jsonl`, which is bit for
    # bit the behaviour this tool always had. `cellscan.cli::_run_survey`
    # instead passes a generator that yields one batch per Stage C block as
    # that block finishes classifying, so the radio starts working through
    # the first blocks' candidates while the last blocks are still being
    # classified on the CPU.
    #
    # **Why this cannot start any earlier than it does.** Stage C-capture
    # holds the OTA backend's receiver through its own `PersistentOtaCapturer` for the whole of
    # that stage, and the ECO is a single-owner device enforced by process
    # lifetime (CLAUDE.md §4, and D36's hardware-reproduced failure when two
    # sessions were open at once). So Stage E's first capture can only
    # follow Stage C-capture's last one, never overlap it. What overlaps is
    # Stage C-*classify*, which is pure CPU and owns no radio -- and that is
    # the expensive half (~16 min against Stage C-capture's ~20 s), so
    # almost all of the available overlap is still won.
    if row_batches is None:
        all_rows = [json.loads(line) for line in args.scores.open() if line.strip()]
        row_batches = [all_rows]

    # Classified LTE rows split three ways (step 4, docs/LTE_CELLSEARCH.md
    # D38): rows Stage C's cell search already localized (exact centre,
    # confirmed PCI/N_RB) are duplicate-guard-grouped and dispatched directly
    # (dispatch_lte_localized_group, no offline srsue at all); rows it did
    # not (ambiguous multi-cell, or a pre-D38 scores.jsonl) fall back to the
    # ragged-EARFCN clustering + offline-localization path this project has
    # used since M18 (dispatch_lte_cluster). Everything else (other
    # technologies, and LTE rows that did not classify) is unaffected and
    # keeps the original per-row path (dispatch_row).
    def _is_lte_classified(r: dict) -> bool:
        return r.get("outcome") == "classified" and r.get("technology") == "lte"

    def _is_gsm_classified(r: dict) -> bool:
        return r.get("outcome") == "classified" and r.get("technology") == "gsm"

    def _plan_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
        """One batch of scores rows -> the grouped work Stage E will dispatch
        for it. Pure: no capture, no store write, no checkpoint.

        Grouping is *within* a batch. With the default single batch that is
        the whole sweep, exactly as before. With `cellscan.cli`'s per-block
        batches it is one Stage C block, which is the right unit: an LTE
        cluster (500 kHz gap) and a GSM run (200 kHz steps) are both runs of
        adjacent raster points inside one contiguous occupied region, and a
        Stage A block *is* that region -- two different blocks are separated
        by spectrum with no energy in it, which is wider than either gap. A
        group that would have spanned two blocks is therefore not something
        this splitting can create; `_warn_cross_batch_adjacency` checks that
        claim against the real data at run time rather than assuming it.
        """
        lte_classified = [r for r in batch if _is_lte_classified(r)]
        # Classified GSM rows leave the plain per-row path and are dispatched
        # as adjacent-ARFCN runs instead, so a decoded carrier can suppress
        # the redundant capture of its own skirt one channel over (GSM
        # neighbour dedup, above). Every other row -- GSM rows that did not
        # classify, and every other technology -- is untouched.
        gsm_classified = (
            [r for r in batch if _is_gsm_classified(r)]
            if args.gsm_neighbour_dedup else []
        )
        other = [
            r for r in batch
            if not _is_lte_classified(r)
            and not (args.gsm_neighbour_dedup and _is_gsm_classified(r))
        ]
        # Grouped by technology (stable, so same-technology rows keep their
        # relative order) purely to minimize how often TechnologySessionPool
        # has to close one session and open the next -- a session switch
        # costs a full subprocess relaunch, same as single-shot mode always
        # paid per capture. Not required for correctness: the pool enforces
        # at most one open session regardless of row order.
        other.sort(key=lambda r: r.get("technology") or "")
        localized_lte_rows, legacy_lte_rows = _split_localized_lte_rows(lte_classified)
        return {
            "other_rows": other,
            "gsm_runs": _gsm_neighbour_runs(gsm_classified),
            "localized_lte_groups": _group_localized_lte_rows(localized_lte_rows),
            "lte_clusters": _cluster_lte_rows(legacy_lte_rows),
            "n_gsm": len(gsm_classified),
            "n_localized_lte": len(localized_lte_rows),
            "n_legacy_lte": len(legacy_lte_rows),
        }

    productive = _productive_blocks(args.masks_dir)
    stage_c_manifest = _load_stage_c_manifest(args.session_dir)
    if (device_capabilities().survey_stage_e_gain_from_stage_c
            and stage_c_manifest.get("completion_status") != "completed"):
        logger.error("Stage C capture manifest is incomplete; cannot select Stage E gains")
        return 2
    stage_c_captures = stage_c_manifest["captures"]
    stage_c_dwell_s = stage_c_manifest.get("dwell_s", 0.25)
    timestamps = _timestamps_from_captures(stage_c_captures)
    # M18: carriers Stage E has confirmed via a parsed MIB this run, shared
    # across every localized-group and legacy-cluster dispatch below so a
    # later one can be suppressed against an earlier one's confirmed span --
    # localized groups are dispatched first (below) precisely so their
    # exact, D38-confirmed spans are already in this list by the time any
    # legacy cluster is checked against it.
    confirmed_lte_carriers: list[ConfirmedLteCarrier] = []

    conn = open_store(args.sqlite_output)
    location = Location(
        lat=args.location_lat, lon=args.location_lon,
        label=args.location_label, source=args.location_source,
    )
    tile_plan_summary = json.loads((args.masks_dir / "summary.json").read_text())
    sweep = Sweep(
        sweep_id=args.sweep_id,
        started_utc=datetime.now(UTC).isoformat(),
        lat=args.location_lat, lon=args.location_lon,
        location_label=args.location_label, location_source=args.location_source,
        tile_plan=[{"psd_dir": tile_plan_summary.get("psd_dir")}],
        notes=f"Stage E dispatch over {args.scores}",
    )
    start_sweep(conn, sweep)

    capturer = TechnologySessionPool(
        binary_path=args.binary or default_binary_path(),
        session_id=session_id,
        output_root=args.output_root.resolve(),
        **({"stage_c_captures": stage_c_captures}
           if device_capabilities().survey_stage_e_gain_from_stage_c else {}),
    )
    started = time.monotonic()
    counts: dict[str, int] = {}
    warnings: list[str] = []
    skipped_checkpointed = 0

    checkpoint_path = args.checkpoint or (args.scores.parent / "dispatch_checkpoint.json")
    checkpoint = _load_checkpoint(checkpoint_path)
    done_keys: set[str] = set(checkpoint["done"])
    if done_keys:
        logger.info("dispatch checkpoint %s: %d item(s) already completed",
                    checkpoint_path, len(done_keys))

    # Step 4 task 4: every real capture/decode attempt's wall-clock split
    # (`_capture_and_decode`'s own `timing`), recorded via whatever finding
    # it produced -- `_record` pulls it back out of `finding.detail["timing"]`
    # rather than plumbing a second return value through every dispatch_*
    # function, since a finding already carries it for exactly this purpose.
    row_timings: list[dict[str, Any]] = []

    # M26: three counting units, kept apart. A *row* is one scores.jsonl
    # candidate (technology, centre); a *carrier* is a distinct centre among
    # the rows that were actually captured and decoded; a *cell* is a finding
    # that carries a CellReport. One row can yield several cells (WCDMA/NR/LTE
    # sectors), so findings may outnumber rows. `finding_row_keys` tracks the
    # distinct rows that produced at least one finding.
    finding_row_keys: set[tuple[str | None, float]] = set()
    failed_row_keys: set[tuple[str | None, float]] = set()
    neighbour_row_keys: set[tuple[str | None, float]] = set()
    dispatched_carriers: set[float] = set()
    unit_tally = {"findings": 0, "cells": 0}

    def _row_key(finding) -> tuple[str | None, float]:
        return (finding.technology, round(float(finding.centre_freq_hz), 3))

    def _tally(finding, report) -> None:
        unit_tally["findings"] += 1
        if report is not None:
            unit_tally["cells"] += 1
        key = _row_key(finding)
        finding_row_keys.add(key)
        if finding.outcome.value == "decode_failed":
            failed_row_keys.add(key)
        if finding.outcome.value != "energy_no_match":
            dispatched_carriers.add(key[1])

    def _record(pairs) -> None:
        # Keyed off the finding's own fields rather than the triggering
        # row/cluster: identical for the single-row path (finding.centre_freq_hz
        # and finding.technology are always the dispatched row's own), and the
        # only sensible choice for a cluster, which has no single row to key on.
        for finding, report in pairs:
            result = import_finding(conn, args.sweep_id, finding, report, location)
            _tally(finding, report)
            counts[finding.outcome.value] = counts.get(finding.outcome.value, 0) + 1
            timing = finding.detail.get("timing") if finding.detail else None
            if timing:
                row_timings.append({
                    "centre_hz": finding.centre_freq_hz, "technology": finding.technology,
                    "outcome": finding.outcome.value,
                    # M26: the capture job this timing belongs to (the finding's
                    # `source`, `sigmf:<capture stem>`), so a summary can count a
                    # multi-cell capture's wall time once.
                    "capture_job_id": finding.source, **timing,
                })
            logger.info(
                "%.3f MHz %s -> %s%s",
                finding.centre_freq_hz / 1e6, finding.technology or "-",
                finding.outcome.value,
                f" cell_ref={result.cell_row_id}" if result.cell_row_id else "",
            )

    # Non-dispatched (energy_no_match) rows never touch hardware and never
    # need a per-item checkpoint of their own -- they are pure bookkeeping,
    # batched under a handful of transactions via import_findings_batch()
    # instead of dispatch's usual one-commit-per-finding path. Classified
    # rows (real hardware captures/decodes) keep the immediate per-row
    # commit (_record) the operator relies on for real-time logging, and are
    # the only rows checkpointed at the row/cluster boundary -- checkpointing
    # a not-yet-attempted energy_no_match row would gain nothing since it was
    # never expensive or hardware-triggered to begin with.
    bookkeeping_pairs: list[tuple] = []
    skipped_blocks = stage_c_manifest.get("skipped_blocks") or []
    if skipped_blocks:
        logger.warning("%d block(s) Stage C could not capture at all -> energy_no_match",
                       len(skipped_blocks))
        bookkeeping_pairs.extend(
            _findings_for_skipped_blocks(skipped_blocks, swept_started_utc=sweep.started_utc)
        )

    # M17 task 4. The radio thread below never decodes: every classified
    # item's decode is submitted to `decode_pool` and its finding is built
    # and imported when that decode finishes, in **completion order**, by
    # `_settle()`. `import_finding` is the same idempotent call it always
    # was, so ordering changes which row lands first and nothing else.
    #
    # The checkpoint moves with the finding, not with the capture: a key is
    # only marked done once its finding is in the store, so a dispatch killed
    # with decodes in flight re-runs exactly those items on `--resume` rather
    # than losing them.
    decode_pool = DecodePool(
        max_workers=args.decode_workers, lte_options=lte_options,
        **({"nr_options": nr_options} if nr_options else {}),
    )
    if decode_pool.enabled:
        logger.info(
            "decode workers: %d (max %d decodes in flight)",
            decode_pool.max_workers, decode_pool.max_pending,
        )

    def _checkpoint_unless_infra_failure(key: str, pairs) -> None:
        """Mark `key` done, except when its capture failed for an
        infrastructure reason: then `--resume` must attempt it again (M30)."""
        if is_infrastructure_capture_failure(pairs):
            logger.warning(
                "dispatch checkpoint: %s NOT marked done -- its capture failed "
                "(infrastructure); --resume will retry it", key,
            )
            return
        done_keys.add(key)
        _write_checkpoint(checkpoint_path, done_keys)

    def _settle(items: list[DeferredDispatch]) -> None:
        for item in items:
            pairs, item_warnings = item.resolve()
            warnings.extend(item_warnings)
            _record(pairs)
            if item.checkpoint_key is not None:
                _checkpoint_unless_infra_failure(item.checkpoint_key, pairs)

    def _handle(result, key: str | None) -> None:
        """One dispatch_* return value -> recorded now, or queued for later."""
        pairs, item_warnings = result
        if isinstance(pairs, DeferredDispatch):
            pairs.checkpoint_key = key
            warnings.extend(item_warnings)
            _settle(decode_pool.track(pairs))
            return
        warnings.extend(item_warnings)
        _record(pairs)
        if key is not None:
            _checkpoint_unless_infra_failure(key, pairs)

    n_rows_seen = 0
    batch_index = 0

    def _dispatch_batch(plan: dict[str, Any]) -> None:
        """Dispatch one planned batch. Every store write, checkpoint write
        and hardware capture in Stage E happens inside here, so the batching
        above changes *when* work is done and never *what* is done."""
        nonlocal skipped_checkpointed
        other_rows = plan["other_rows"]
        gsm_runs = plan["gsm_runs"]
        localized_lte_groups = plan["localized_lte_groups"]
        lte_clusters = plan["lte_clusters"]

        for row in other_rows:
            if row["outcome"] != "classified":
                pairs, row_warnings = dispatch_row(
                    row, productive=productive, timestamps=timestamps, capturer=capturer,
                    output_root=args.output_root.resolve(), session_id=session_id,
                    keep_iq=args.keep_iq, use_hints=args.decode_hints,
                )
                warnings.extend(row_warnings)
                bookkeeping_pairs.extend(pairs)
                continue

            key = _other_row_key(row)
            if key in done_keys:
                skipped_checkpointed += 1
                continue
            _handle(dispatch_row(
                row, productive=productive, timestamps=timestamps, capturer=capturer,
                output_root=args.output_root.resolve(), session_id=session_id,
                keep_iq=args.keep_iq, decode_pool=decode_pool, use_hints=args.decode_hints,
            ), key)

        # GSM neighbour dedup. A run's members are dispatched strongest
        # first; a member that decodes a full identity then suppresses its
        # immediate, weaker neighbours. That decision needs the decode
        # *result*, so a member with an undecided neighbour still in the run
        # is decoded inline (`decode_pool=None`, the pre-M17 path) rather
        # than deferred -- a GSM decode is well under a second against a
        # capture of several, and the capture it can save is the whole
        # dwell. A run's last member, and any run of one, still defer
        # normally and keep the radio moving.
        for run in gsm_runs:
            decided: list[dict[str, Any]] = []
            pending_members = list(gsm_run_order(run))
            while pending_members:
                row = pending_members.pop(0)
                key = _other_row_key(row)
                if key in done_keys:
                    skipped_checkpointed += 1
                    continue

                blocker = gsm_skip_decision(row, decided)
                if blocker is not None:
                    finding = neighbour_skipped_finding(
                        timestamp_utc=(
                            timestamps.get(row["capture_index"])
                            or datetime.now(UTC).isoformat()
                        ),
                        centre_hz=row["centre_hz"],
                        technology=row["technology"],
                        surrogate_margin_db=row.get("margin_db"),
                        decided_by_centre_hz=blocker["centre_hz"],
                        decided_by_margin_db=blocker["margin_db"],
                        decided_by_cell_id=blocker["cell_id"],
                        spacing_hz=GSM_CHANNEL_SPACING_HZ,
                        runner_up=row.get("runner_up"),
                        runner_up_margin_db=row.get("runner_up_margin_db"),
                        block_low_hz=row.get("block_low_hz"),
                        block_high_hz=row.get("block_high_hz"),
                    )
                    logger.info(
                        "%.3f MHz gsm -> skipped: %.3f MHz decoded %s at a "
                        "higher margin (%.2f vs %.2f dB); no capture taken",
                        row["centre_hz"] / 1e6, blocker["centre_hz"] / 1e6,
                        blocker["cell_id"], blocker["margin_db"], _margin_of(row),
                    )
                    _record([(finding, None)])
                    neighbour_row_keys.add(_row_key(finding))
                    counts["_neighbour_skipped"] = counts.get("_neighbour_skipped", 0) + 1
                    done_keys.add(key)
                    _write_checkpoint(checkpoint_path, done_keys)
                    continue

                # Only block on this row's own decode when a neighbour of it
                # is still undecided and could therefore be saved by it.
                needs_result = any(
                    _is_adjacent(row["centre_hz"], other["centre_hz"])
                    for other in pending_members
                )
                result = dispatch_row(
                    row, productive=productive, timestamps=timestamps,
                    capturer=capturer, output_root=args.output_root.resolve(),
                    session_id=session_id, keep_iq=args.keep_iq,
                    decode_pool=None if needs_result else decode_pool,
                    use_hints=args.decode_hints,
                )
                if not needs_result:
                    _handle(result, key)
                    continue
                pairs, row_warnings = result
                warnings.extend(row_warnings)
                _record(pairs)
                _checkpoint_unless_infra_failure(key, pairs)
                cell_id = _decoded_identity(pairs)
                if cell_id is not None:
                    decided.append({
                        "centre_hz": row["centre_hz"],
                        "margin_db": _margin_of(row),
                        "cell_id": cell_id,
                    })

        for group in localized_lte_groups:
            key = _localized_group_key(group)
            if key in done_keys:
                skipped_checkpointed += 1
                continue
            _handle(dispatch_lte_localized_group(
                group, timestamps=timestamps, capturer=capturer,
                output_root=args.output_root.resolve(), session_id=session_id,
                keep_iq=args.keep_iq, confirmed_carriers=confirmed_lte_carriers,
                decode_pool=decode_pool, use_hints=args.decode_hints,
            ), key)

        for cluster in lte_clusters:
            key = _cluster_key(cluster)
            if key in done_keys:
                skipped_checkpointed += 1
                continue
            _handle(dispatch_lte_cluster(
                cluster, stage_c_captures=stage_c_captures, dwell_s=stage_c_dwell_s,
                timestamps=timestamps, capturer=capturer,
                output_root=args.output_root.resolve(), session_id=session_id,
                keep_iq=args.keep_iq, confirmed_carriers=confirmed_lte_carriers,
                decode_pool=decode_pool, use_hints=args.decode_hints,
            ), key)
    try:
        previous_centres: list[tuple[float, str]] = []
        for batch in row_batches:
            batch = _filter_only(batch)
            if not batch:
                continue
            batch_index += 1
            n_rows_seen += len(batch)
            plan = _plan_batch(batch)
            _warn_cross_batch_adjacency(batch, previous_centres, warnings)
            previous_centres.extend(
                (r["centre_hz"], r.get("technology") or "")
                for r in batch if r.get("outcome") == "classified"
            )
            logger.info(
                "dispatch batch %d: %d row(s) -- %d GSM run(s), %d localized "
                "LTE group(s), %d LTE cluster(s), %d other",
                batch_index, len(batch), len(plan["gsm_runs"]),
                len(plan["localized_lte_groups"]), len(plan["lte_clusters"]),
                len(plan["other_rows"]),
            )
            _dispatch_batch(plan)
    finally:
        # M16 task 2: a crashed dispatch must never leave an SDR session
        # open and locked, same discipline as tools/survey_sweep.py's. The
        # radio is released *first* -- the in-flight decodes below do not
        # need it and there is no reason to hold the device open for them.
        capturer.close_all()
        try:
            _settle(decode_pool.drain())
        finally:
            decode_pool.close()

    if bookkeeping_pairs:
        batch_results = import_findings_batch(conn, args.sweep_id, bookkeeping_pairs, location)
        for (finding, _report), result in zip(bookkeeping_pairs, batch_results):
            counts[finding.outcome.value] = counts.get(finding.outcome.value, 0) + 1
            _tally(finding, _report)
        logger.info("batched %d bookkeeping finding(s) (energy_no_match/unclassified)",
                    len(bookkeeping_pairs))

    finish_sweep(conn, args.sweep_id, datetime.now(UTC).isoformat())
    conn.close()

    elapsed = time.monotonic() - started
    logger.info(
        "dispatch done: %d rows in %d batch(es), %.1f s, outcomes=%s, "
        "%d warning(s), %d item(s) skipped via checkpoint",
        n_rows_seen, batch_index, elapsed, counts, len(warnings),
        skipped_checkpointed,
    )
    for w in warnings:
        logger.info("  warning: %s", w)

    # Step 4 task 4: per-row capture/decode wall-clock split, written next to
    # the checkpoint so cellscan.cli's stageE_dispatch StageStatus (which
    # calls this main() as a plain function, not a subprocess -- there is no
    # other channel back) can read it and fold it into `detail` rather than
    # leaving that stage's timing breakdown as counts alone.
    timings_path = args.scores.parent / "dispatch_timings.json"
    timing_summary = _summarize_row_timings(row_timings)
    # `counts` is Stage E's own per-item tally, written here for the same
    # reason the timings are: `cellscan.cli` calls this main() as a plain
    # function and has no other channel back, and its stageE_dispatch
    # StageStatus needs real item counts rather than a whole-stage 1/0
    # (docs/SURVEY_ORCHESTRATION_STATUS.md "Left / not implemented" item 1).
    #
    #   item_count      every scores row this run saw, across all batches
    #   completed_count rows that produced a finding this run
    #   skipped_count   rows an earlier run had already checkpointed, plus
    #                   GSM neighbours deliberately not captured
    #   failure_count   findings whose outcome is decode_failed
    n_skipped_neighbours = counts.get("_neighbour_skipped", 0)
    n_findings = sum(v for k, v in counts.items() if not k.startswith("_"))
    # M26: the invariant `item_count == completed + skipped + failure` is in
    # ROWS. It used to mix units -- `completed_count` was the number of
    # *findings* (so every extra cell of a multi-cell row inflated it, and a
    # decode_failed row was counted as both completed and failed), which made
    # `_check_stage_counts` warn on every normal multi-cell sweep. Rows that
    # produced a finding, less the neighbour-skipped and decode_failed ones,
    # are completed; the other units get their own fields.
    # A neighbour-skipped row is recorded as `decode_failed` (with
    # `detail.skipped`) but is counted once, as skipped, not as a failure.
    failed_rows = failed_row_keys - neighbour_row_keys
    completed_rows = finding_row_keys - failed_row_keys - neighbour_row_keys
    stage_counts = {
        "item_count": n_rows_seen,
        "completed_count": len(completed_rows),
        "skipped_count": skipped_checkpointed + n_skipped_neighbours,
        "failure_count": len(failed_rows),
        "outcomes": {k: v for k, v in counts.items() if not k.startswith("_")},
        "batches": batch_index,
        "row_count": n_rows_seen,
        "carrier_count": len(dispatched_carriers),
        "finding_count": n_findings,
        "cell_count": unit_tally["cells"],
    }
    timings_path.write_text(json.dumps(
        {"rows": row_timings, "summary": timing_summary, "counts": stage_counts},
        indent=2,
    ) + "\n")
    if timing_summary:
        logger.info("dispatch timing by technology: %s", timing_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
