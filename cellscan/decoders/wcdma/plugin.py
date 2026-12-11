# SPDX-License-Identifier: AGPL-3.0-or-later
"""WCDMA decoder plugin -- Stage A-C driven in-process, wired to the
DecoderPlugin protocol.

docs/ARCHITECTURE.md §5, docs/PLUGIN_CONTRACT.md, docs/ROADMAP.md M12,
docs/WCDMA_DECODER.md §5.6/§6 (M12 Stage C2). Structurally different from
`cellscan/decoders/{lte,gsm}/plugin.py`: there is no subprocess and no log
parser. Stage A (`tools/wcdma_spike.py`), Stage B (`cellscan/decoders/wcdma/
ssch.py`) and Stage C (`cellscan/decoders/wcdma/cpich.py`) are called
directly on the capture's own IQ. No D18 stream-until-marker loop, no
exit-code handling.

Stage A's detector (`tools/wcdma_spike.py`) has never been moved into
`cellscan/`, per that module's own docstring: "M12 Stage A is a detection
spike only". Stage B and C's detector maths *did* graduate into
`cellscan/decoders/wcdma/{ssch,cpich}.py` when each stage was built; Stage A
did not, and this plugin imports it from `tools/` rather than duplicating
250+ lines of CFO-search/surrogate logic. That is a real seam -- a plugin
under `cellscan/` depending on a module excluded from
`[tool.setuptools.packages.find]` -- worth a decision (move Stage A's driver
into `cellscan/decoders/wcdma/` alongside B and C) but out of scope for a
"do not modify detector maths" integration session; flagged rather than
silently patched around, per docs/PLUGIN_CONTRACT.md §6.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from cellscan.capture.base import DEFAULT_CAPTURE_BACKEND, CaptureResult
from cellscan.capture.sigmf import read_capture_datetime_utc, read_rssi_dbm
from cellscan.decoders.wcdma import cpich, fine_cfo, pccpch, sib_collect, ssch, timing
from cellscan.model.arfcn import ArfcnError, nearest_uarfcn
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.model.wcdma_constants import (
    CHIPS_PER_SLOT,
    NOMINAL_CHANNEL_BANDWIDTH_HZ,
    SLOTS_PER_FRAME,
)
from tools.wcdma_spike import analyse_cfo_and_profile, load_samples, samples_per_chip
from tools.wcdma_ssch_spike import usable_slots

logger = logging.getLogger("cellscan.decoders.wcdma.plugin")

_DECODER_VERSION = "cellscan-wcdma-stage-e@m13"

# docs/WCDMA_DECODER.md §2.4/§4/§5.4: every live round in M12 analysed a
# 20-frame (200 ms, 300-slot) window. Kept as the plugin's fixed detection
# window rather than deriving it from `--duration`, matching the fixed
# capture argument set CLAUDE.md §3 rule 4 already applies elsewhere.
# Identity extraction (M13 Stage E, below) reads the rest of the capture.
ANALYSIS_FRAMES = 20

# docs/WCDMA_DECODER.md §11: SIB1 is scheduled at rep64 (640 ms/cycle) and a
# live identity needs several cycles, so identity extraction reads as much
# of the capture as `--duration` produced -- this is just a generous upper
# bound on the read, mirroring `tools/wcdma_stage_e.py`'s own `--max-frames`
# default, not a target duration `cellscan wcdma` is expected to reach.
IDENTITY_LOAD_FRAMES_MAX = 10_000

# 28-bit WCDMA Cell Identity (TS 25.331 Annex, `CellIdentity ::= BIT STRING
# (SIZE (28))`), formatted the same way as LTE's `cellIdentity`
# (docs/PLUGIN_CONTRACT.md §3) for a consistent `cell_id` shape across RATs.
_CELL_IDENTITY_BITS = 28


# `cellscan wcdma`'s own `--duration` default. Canonical here since M15
# Stage E (docs/ARCHITECTURE.md D24) -- `cellscan.cli` imports it rather
# than carrying its own literal, so a targeted re-capture through the
# registry gets the identical figure the single-frequency CLI always has.
DEFAULT_DWELL_S = 3.0


@dataclass(frozen=True)
class StageABest:
    """What the plugin and Stage C's confirmer read from Stage A: the CFO."""

    best_cfo_hz: float


def stage_a_analyse(samples: np.ndarray, fs: float) -> tuple[StageABest, np.ndarray]:
    """Stage A in its minimal mode: ``(StageABest, slot_profile)``.

    `decode` and `cellscan/survey/wcdma_confirm.py::confirm` read only the best
    CFO and the slot profile, so this runs `tools.wcdma_spike.
    analyse_cfo_and_profile` -- bit-identical to `analyse`'s own CFO and
    profile -- and skips the surrogate sweep, the at-zero-CFO correlation and
    the gate arithmetic, which neither consumer reads (M34, docs/ARCHITECTURE.md
    D79). Anything wanting Stage A's verdict or diagnostics calls
    `tools.wcdma_spike.analyse`, which is unchanged.
    """
    cfo_hz, profile = analyse_cfo_and_profile(samples, fs)
    return StageABest(best_cfo_hz=cfo_hz), profile


class WcdmaPlugin:
    technology = "wcdma"

    def __init__(self, fine_cfo: bool | None = None) -> None:
        """``fine_cfo``: None is automatic, on when the recording's capture backend is
        not the OTA backend's (``DEFAULT_CAPTURE_BACKEND``, i.e. ``uhd`` and ``file``) and off
        for ``ota``; True/False override. Off leaves the chain, and every output
        including ``extra``, exactly as before (docs/ARCHITECTURE.md D87)."""
        self._fine_cfo = fine_cfo

    def _fine_cfo_enabled(self, capture: CaptureResult) -> bool:
        if self._fine_cfo is not None:
            return self._fine_cfo
        return capture.capture_backend != DEFAULT_CAPTURE_BACKEND

    def required_sample_rate(self, bandwidth_hz: float) -> float:
        """WCDMA's channel bandwidth is fixed at 5 MHz (nominal); `bandwidth_hz`
        is accepted only to satisfy the DecoderPlugin protocol shape shared
        with LTE and GSM and is not consulted. docs/WCDMA_DECODER.md §2.1:
        7.68 MS/s (decimation 1/8, verified 2026-08-22) is the chosen rate --
        two samples per chip, full 5 MHz analysis bandwidth, no filtering
        away the edges of the signal being hunted the way 3.84 MS/s would.
        """
        return 7_680_000.0

    def required_dwell_s(self, bandwidth_hz: float) -> float:
        return DEFAULT_DWELL_S

    def decode(self, capture: CaptureResult) -> list[CellReport]:
        timestamp_utc = read_capture_datetime_utc(capture.meta_path)
        source = f"sigmf:{capture.data_path.stem}"
        rssi_dbm = read_rssi_dbm(capture.meta_path)
        band, arfcn = _resolve_band_and_arfcn(capture.actual_centre_hz)

        # The full capture, for Stage E identity extraction below -- detection
        # (Stage A/B/C) still runs on the fixed ANALYSIS_FRAMES window taken
        # off the front of it, exactly as before this stage.
        samples, fs = load_samples(capture.meta_path, IDENTITY_LOAD_FRAMES_MAX)
        sps = samples_per_chip(fs)
        frame_samples = SLOTS_PER_FRAME * CHIPS_PER_SLOT * sps
        detect_samples = samples[: (ANALYSIS_FRAMES + 1) * frame_samples]

        stage_a, slot_profile = stage_a_analyse(detect_samples, fs)
        cfo_hz = stage_a.best_cfo_hz
        cells = _find_cells(detect_samples, sps, fs, cfo_hz, slot_profile)
        fine_on = self._fine_cfo_enabled(capture)

        base_kwargs = dict(
            schema_version=SCHEMA_VERSION,
            technology="wcdma",
            timestamp_utc=timestamp_utc,
            centre_freq_hz=capture.actual_centre_hz,
            arfcn=arfcn,
            band=band,
            rssi_dbm=rssi_dbm,
            rsrp_dbm=None,
            rsrq_db=None,
            snr_db=None,
            decoder=_DECODER_VERSION,
            source=source,
        )

        if not cells:
            extra: dict[str, object] = {"cfo_hz": cfo_hz}
            if fine_on:
                extra["fine_cfo"] = {"enabled": True, "ran": False, "reason": "no_cell_detected"}
            if rssi_dbm is not None:
                extra["power_calibrated"] = False
            return [
                CellReport(
                    bandwidth_hz=None,
                    pci=None,
                    cell_id=None,
                    plmn=None,
                    tac_lac=None,
                    confidence="unverified",
                    extra=extra,
                    **base_kwargs,
                )
            ]

        n_frames_available = samples.size // frame_samples
        reports = []
        for found in cells:
            stages: dict[str, object] = {}
            cfo_use = cfo_hz
            fine_extra: dict[str, object] | None = None
            if fine_on:
                fine = fine_cfo.estimate(
                    samples, sps, fs, cfo_hz, found.frame_start, found.sample_phase,
                    found.primary_scrambling_code, n_frames_available,
                )
                if fine.estimate_hz is not None:
                    cfo_use = cfo_hz + fine.estimate_hz
                else:
                    logger.warning(
                        "psc %d: fine CFO estimate unavailable (%s); keeping grid value %.0f Hz",
                        found.primary_scrambling_code, fine.reason, cfo_hz,
                    )
                fine_extra = {
                    "enabled": True,
                    "ran": True,
                    "applied": fine.estimate_hz is not None,
                    "estimate_hz": fine.estimate_hz,
                    "coarse_hz": fine.coarse_hz,
                    "fine_hz": fine.fine_hz,
                    "coherence": fine.coherence,
                    "n_pairs": fine.n_pairs,
                    "grid_cfo_hz": cfo_hz,
                    "used_cfo_hz": cfo_use,
                    "reason": fine.reason,
                }
            identity = _extract_identity(
                samples, sps, fs, cfo_use,
                found.frame_start, found.sample_phase, found.primary_scrambling_code,
                n_frames_available, trace=stages,
            )

            extra = {
                "identifier_kind": "primary_scrambling_code",
                "code_group": found.code_group,
                "code_group_source": found.code_group_source,
                "psc_margin_db": found.margin_db,
                "n_slots_confirmed": found.n_slots_confirmed,
                "cfo_hz": cfo_hz,
                "frame_start_source": found.frame_start_source,
                # M27: per-PSC record of how far identity extraction got and
                # where it stopped. Diagnostic only; read off objects the
                # chain below already computes, never fed back into it.
                "identity_stages": stages,
            }
            if fine_extra is not None:
                # D87: present only when the step is enabled, so an OTA report is unchanged.
                extra["fine_cfo_hz"] = fine_extra["estimate_hz"]
                extra["fine_cfo"] = fine_extra
            if rssi_dbm is not None:
                extra["power_calibrated"] = False

            plmn = cell_id = tac_lac = None
            if identity is not None:
                extra["identity_notes"] = identity.notes
                if identity.plmn is not None:
                    plmn = Plmn(mcc=identity.plmn[0], mnc=identity.plmn[1])
                tac_lac = identity.lac
                if identity.cell_identity is not None:
                    cell_id = f"0x{identity.cell_identity:0{(_CELL_IDENTITY_BITS + 3) // 4}X}"

            confidence = (
                "decoded" if (plmn is not None and cell_id is not None and tac_lac is not None)
                else "partial"
            )

            reports.append(
                CellReport(
                    bandwidth_hz=NOMINAL_CHANNEL_BANDWIDTH_HZ,
                    pci=found.primary_scrambling_code,
                    cell_id=cell_id,
                    plmn=plmn,
                    tac_lac=tac_lac,
                    confidence=confidence,
                    extra=extra,
                    **base_kwargs,
                )
            )
        return reports


class _FoundCell:

    def __init__(
        self,
        primary_scrambling_code: int,
        code_group: int,
        margin_db: float,
        n_slots_confirmed: int | None,
        frame_start_source: str,
        code_group_source: str,
        frame_start: int,
        sample_phase: int,
    ) -> None:
        self.primary_scrambling_code = primary_scrambling_code
        self.code_group = code_group
        self.margin_db = margin_db
        self.n_slots_confirmed = n_slots_confirmed
        self.frame_start_source = frame_start_source
        self.code_group_source = code_group_source
        # M13 Stage F: the frame boundary and sub-chip sample phase, kept so
        # `_extract_identity` can re-derive the same alignment over the whole
        # capture instead of only the ANALYSIS_FRAMES detection window --
        # docs/WCDMA_DECODER.md §9.8's "that seam has to be widened" note,
        # widened here rather than in `tools/wcdma_stage_d.py::find_boundaries`.
        self.frame_start = frame_start
        self.sample_phase = sample_phase


def _find_cells(samples, sps, fs, cfo_hz, slot_profile) -> list[_FoundCell]:
    """Stage B, then Stage C, at every PSC arrival Stage A found.

    M34 (docs/ARCHITECTURE.md D79): the whole body runs inside one
    `cpich.call_scope`, so the de-rotation and each phase-search winner are
    computed once per call and dropped when it returns. Bit-identical output.

"""
    with cpich.call_scope(samples, fs, cfo_hz):
        return _find_cells_in_scope(samples, sps, fs, cfo_hz, slot_profile)


def _find_cells_in_scope(samples, sps, fs, cfo_hz, slot_profile) -> list[_FoundCell]:
    arrivals = ssch.psc_arrivals(slot_profile, sps)

    # (offset, frame_start_sample) -> list[SschResult] sharing that boundary.
    boundaries: dict[tuple[int, int], list] = {}
    for offset in arrivals:
        n_slots = min(
            ANALYSIS_FRAMES * SLOTS_PER_FRAME, usable_slots(samples.size, offset, sps)
        )
        if n_slots < 2 * SLOTS_PER_FRAME:
            continue
        ssch_cells, _, _ = ssch.detect_cells(samples, sps, fs, cfo_hz, offset, n_slots)
        for cell in ssch_cells:
            frame_start = offset + cell.frame_start_slot_index * CHIPS_PER_SLOT * sps
            boundaries.setdefault((offset, int(frame_start)), []).append(cell)

    # Stage C recovering the frame boundary on its own, at arrivals Stage B
    # found no cell at all -- docs/WCDMA_DECODER.md §5.4: Stage C is the more
    # sensitive of the two stages.
    recovered_frame_starts: set[int] = set()
    for offset in arrivals:
        if any(o == offset for o, _ in boundaries):
            continue
        try:
            phase, _, _ = cpich.search_frame_phase(
                samples, sps, fs, cfo_hz, offset, ANALYSIS_FRAMES
            )
        except ValueError:
            continue
        frame_start = offset + phase * CHIPS_PER_SLOT * sps
        boundaries.setdefault((offset, int(frame_start)), [])
        recovered_frame_starts.add(int(frame_start))

    found: list[_FoundCell] = []
    for (_offset, frame_start), ssch_cells in sorted(boundaries.items()):
        groups = tuple(sorted({c.code_group for c in ssch_cells}))
        result, _powers = cpich.analyse(
            samples, sps, fs, cfo_hz, frame_start,
            ANALYSIS_FRAMES, stage_b_code_groups=groups,
        )
        is_recovered = frame_start in recovered_frame_starts
        frame_start_source = "stage_c_recovered" if is_recovered else "stage_b"
        code_group_source = "derived_from_scrambling_code" if is_recovered else "stage_b"
        n_slots_confirmed = None if is_recovered else ssch_cells[0].n_slots
        for cell in result.cells:
            found.append(
                _FoundCell(
                    primary_scrambling_code=cell.primary_scrambling_code,
                    code_group=cell.code_group,
                    margin_db=cell.margin_db,
                    n_slots_confirmed=n_slots_confirmed,
                    frame_start_source=frame_start_source,
                    code_group_source=code_group_source,
                    frame_start=frame_start,
                    sample_phase=result.sample_phase,
                )
            )
    return found


def _choose_tti_hypothesis(
    frames_soft: np.ndarray,
) -> tuple[int | None, dict[int, list]]:
    """Which of the two TTI pairings the CRC selects, over a tracked window.

    Exact copy of `tools/wcdma_stage_e.py::_choose_hypothesis`'s decision
    rule: both pairings are decoded, the one with CRC passes wins, and a tie
    (both pass, or neither does) yields no answer rather than a guess --
    there is no scoring and no tie-break, here or there.
    """
    by_hypothesis = {h: sib_collect.tti_decodes(frames_soft, h) for h in (0, 1)}
    passing = {h: sum(1 for d in decodes if d.crc_ok) for h, decodes in by_hypothesis.items()}
    winners = [h for h, n in passing.items() if n > 0]
    if len(winners) != 1:
        return None, by_hypothesis
    return winners[0], by_hypothesis


def _extract_identity(
    samples: np.ndarray,
    sps: int,
    fs: float,
    cfo_hz: float,
    frame_start: int,
    sample_phase: int,
    code: int,
    n_frames_available: int,
    trace: dict[str, object] | None = None,
) -> sib_collect.IdentityReport | None:
    """One cell's PLMN/LAC/Cell Identity, tracked over the whole capture.

    Mirrors `tools/wcdma_stage_e.py::run_cell`'s identity half exactly:
    fit the frame-boundary drift (`timing.estimate_frame_timing`), assemble
    each frame from its own tracked start (`timing.to_chips_tracked`),
    decode P-CCPCH from that (`pccpch.extract_from_chips`), pick the TTI
    pairing the CRC selects, and read off whatever SIB1/SIB3 reassemble to
    (`sib_collect.identity_from_decodes`). Returns ``None`` -- never raises
    -- when the window is too short to track at all or the CRC selects no
    TTI pairing; CLAUDE.md rule 8 makes that a null identity, not a guess.

    M27: when `trace` is given it is filled with a per-stage outcome (see
    `_trace_*` helpers). It is write-only diagnostics: the computation, its
    order, and the return value are identical with or without it.
    """
    if trace is not None:
        trace["last_stage"] = "synchronisation"
        trace["n_frames_available"] = int(n_frames_available)
    if n_frames_available < 1:
        _trace_fail(trace, "timing_track", "no_frames_available")
        return None

    track = timing.estimate_frame_timing(
        samples, sps, fs, cfo_hz, frame_start, n_frames_available, code
    )
    starts = timing.frame_starts(track, n_frames_available)
    frame_samples = SLOTS_PER_FRAME * CHIPS_PER_SLOT * sps
    usable = int(np.searchsorted(starts + frame_samples + sps, samples.size))
    starts = starts[:usable]
    if trace is not None:
        trace["n_frames_tracked"] = int(len(starts))
    if len(starts) < 1:
        _trace_fail(trace, "timing_track", "no_usable_frame_starts")
        return None
    if trace is not None:
        trace["last_stage"] = "timing_track"

    try:
        chips = timing.to_chips_tracked(samples, sps, fs, cfo_hz, starts, sample_phase)
        tracked = pccpch.extract_from_chips(chips, len(starts), code, sample_phase=sample_phase)
    except ValueError as exc:
        logger.debug("psc %d: identity extraction window unusable: %s", code, exc)
        _trace_fail(trace, "pccpch", f"ValueError: {exc}")
        return None
    if trace is not None:
        trace["last_stage"] = "pccpch"
        trace["n_frames_soft"] = int(np.shape(tracked.frames_soft)[0])

    hypothesis, by_hypothesis = _choose_tti_hypothesis(tracked.frames_soft)
    _safe_trace(trace, _trace_bch, hypothesis, by_hypothesis)
    if hypothesis is None:
        _trace_fail(trace, "bch_crc", _bch_failure_reason(by_hypothesis))
        return None

    identity = sib_collect.identity_from_decodes(by_hypothesis[hypothesis])
    _safe_trace(trace, _trace_identity, by_hypothesis[hypothesis], identity)
    return identity


# --- M27 stage trace (diagnostic, write-only) ------------------------------

# Ordered stages of identity extraction; `last_stage` names the last one that
# produced output and `failed_stage` (when set) the one that did not.
_STAGE_ORDER = (
    "synchronisation", "timing_track", "pccpch", "bch_crc", "mib",
    "sfn_alignment", "sib1", "sib3", "identity",
)
_MAX_TTI_ERRORS_RECORDED = 5  # bound `extra` size; counts are exact, samples are not


def _safe_trace(trace: dict[str, object] | None, fn, *args) -> None:
    """Run a trace helper; a diagnostic can never cost a decode (rule 8: the
    failure is recorded, not swallowed silently)."""
    if trace is None:
        return
    try:
        fn(trace, *args)
    except Exception as exc:  # noqa: BLE001 -- diagnostics only
        trace["trace_error"] = f"{type(exc).__name__}: {exc}"


def _trace_fail(trace: dict[str, object] | None, stage: str, reason: str) -> None:
    if trace is None:
        return
    trace["failed_stage"] = stage
    trace["failure_reason"] = reason
    trace["outcome"] = f"{stage}_failed"


def _bch_failure_reason(by_hypothesis: dict[int, list]) -> str:
    """Why `_choose_tti_hypothesis` returned no pairing, from the same data it
    used: neither pairing passed CRC anywhere, or both did (a tie is no
    answer by that function's own rule)."""
    passing = [sum(1 for d in decodes if d.crc_ok) for decodes in by_hypothesis.values()]
    if not any(passing):
        return "no_crc_pass_in_either_tti_pairing"
    return "crc_pass_in_both_tti_pairings"


def _trace_bch(
    trace: dict[str, object],
    hypothesis: int | None,
    by_hypothesis: dict[int, list],
) -> None:
    if hypothesis is not None:
        trace["last_stage"] = "bch_crc"
    trace["selected_tti_hypothesis"] = hypothesis
    trace["tti_pairings"] = {
        str(h): {
            "n_ttis": len(decodes),
            "n_crc_pass": sum(1 for d in decodes if d.crc_ok),
        }
        for h, decodes in sorted(by_hypothesis.items())
    }


def _trace_identity(
    trace: dict[str, object],
    decodes: list,
    identity: sib_collect.IdentityReport,
) -> None:
    """MIB, SFN alignment, SIB1 and SIB3 assembly counts, from the selected
    pairing's decodes and the `IdentityReport` already built from them."""
    crc_ok = [d for d in decodes if d.crc_ok]
    errors = [e for e in (getattr(d, "error", None) for d in crc_ok) if e is not None]
    trace["tti_crc_pass_without_error"] = len(crc_ok) - len(errors)
    trace["tti_decode_errors"] = {
        "count": len(errors),
        "first": errors[:_MAX_TTI_ERRORS_RECORDED],
    }
    n_mib = sum(1 for d in decodes if getattr(d, "mib", None) is not None)
    trace["n_mib_decoded"] = n_mib
    trace["plmn_from_mib"] = identity.plmn is not None
    n_sfn = sum(1 for d in crc_ok if getattr(d, "sfn_prime", None) is not None)
    trace["n_tti_with_sfn_prime"] = n_sfn
    trace["sib1_scheduled"] = any(s.sib_type == sib_collect.SIB1_TYPE for s in identity.schedules)
    trace["sib3_scheduled"] = any(s.sib_type == sib_collect.SIB3_TYPE for s in identity.schedules)
    for key, occurrences in (("sib1", identity.sib1), ("sib3", identity.sib3)):
        trace[f"{key}_cycles"] = len(occurrences)
        trace[f"{key}_cycles_reassembled"] = sum(1 for o in occurrences if o.complete)
        trace[f"{key}_cycles_decoded"] = sum(1 for o in occurrences if o.decoded is not None)
        trace[f"{key}_cycle_errors"] = sorted({o.error for o in occurrences if o.error})
    trace["lac_read"] = identity.lac is not None
    trace["cell_identity_read"] = identity.cell_identity is not None

    # The first stage in chain order that did not deliver.
    if n_mib == 0:
        failed, reason = "mib", "no_mib_decoded_in_window"
    elif n_sfn == 0:
        failed, reason = "sfn_alignment", "no_sfn_prime_on_any_crc_passing_tti"
    elif not trace["sib1_scheduled"]:
        failed, reason = "sib1", "sib1_not_scheduled_in_mib"
    elif identity.lac is None:
        failed, reason = "sib1", "no_lac_from_any_sib1_cycle"
    elif not trace["sib3_scheduled"]:
        failed, reason = "sib3", "sib3_not_scheduled_in_mib"
    elif identity.cell_identity is None:
        failed, reason = "sib3", "no_cell_identity_from_any_sib3_cycle"
    elif identity.plmn is None:
        failed, reason = "mib", "no_unique_plmn_in_mib"
    else:
        trace["last_stage"] = "identity"
        trace["outcome"] = "identity_complete"
        return
    trace["last_stage"] = _STAGE_ORDER[max(0, _STAGE_ORDER.index(failed) - 1)]
    trace["failed_stage"] = failed
    trace["failure_reason"] = reason
    trace["outcome"] = f"{failed}_failed"


def _resolve_band_and_arfcn(centre_freq_hz: float) -> tuple[int | None, int | None]:
    """Best-effort UARFCN/band resolution from the tuned centre alone.

    Mirrors cellscan/decoders/lte/parsers.py's `_resolve_band_and_arfcn`: pure
    TS 25.101 geometry, independent of whether anything was detected. Snaps
    to the nearest UARFCN rather than requiring an exact on-raster centre
    (docs/WCDMA_DECODER.md §3 -- a catalogue centre is frequently off-raster
    by design of the survey, not of the capture), since `arfcn` here is a
    best-effort label, not a claim the capture itself was on-raster --
    `cellscan wcdma`'s `--snap-to-raster` handling is what acts on that.
    """
    try:
        match = nearest_uarfcn(centre_freq_hz)
    except ArfcnError as exc:
        logger.debug("could not resolve UARFCN for %.0f Hz: %s", centre_freq_hz, exc)
        return None, None
    return match.band, match.uarfcn
