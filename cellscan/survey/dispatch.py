# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage E -- decoder dispatch: hand a classified candidate to the plugin
that owns it, through the registry, with no technology named in this module.

Everything here is pure over Stage C's classification result and Stage D's
outcome model. It captures nothing and decodes nothing -- the hardware and
registry-call glue lives in `tools/survey_dispatch_capture.py`, which is the
only place in this stage that touches the radio, exactly as Stage 0's
`survey_sweep.py` and Stage C's `survey_classify_capture.py` are the only
files in *their* stages that do.

The rule ROADMAP.md M15 Stage E states as a boundary is enforced by
construction: nothing below inspects a `technology` string to decide what to
do with it. `plan_recapture()` asks `cellscan.decoders.registry.get()` for
the plugin and then asks *that plugin* what it needs
(`required_sample_rate`, `required_dwell_s` -- docs/ARCHITECTURE.md D24). If a
technology Stage C can name has no registered plugin, `NoDecoderRegistered` is
raised rather than special-cased (docs/PLUGIN_CONTRACT.md §6,
docs/ARCHITECTURE.md D24). NR was the first technology that exercised this
path; it is now registered (`NrPlugin`, MIB level, D44), so it no longer
raises -- the mechanism is unchanged, and no technology string is branched on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from cellscan.decoders.base import DecoderPlugin
from cellscan.decoders.registry import get as get_plugin
from cellscan.model.cell_report import CellReport
from cellscan.model.survey_finding import (
    SurveyFinding,
    SurveyOutcome,
    outcome_for_confidence,
)
from cellscan.survey.hypotheses import ChannelHypothesis, rank_key

logger = logging.getLogger("cellscan.survey.dispatch")


class NoDecoderRegistered(LookupError):
    """A classifier named a technology the registry has no plugin for.

    Not a decode failure in M4/M10/M13/M11's sense: nothing ran, so nothing
    can have gone wrong in the DSP. docs/PLUGIN_CONTRACT.md §6: confirmed true
    for NR, whose M11 spike tooling was never wired into a registered
    `NrPlugin`. Wiring it up is new decode capability that M15's boundaries
    forbid acquiring mid-survey, so this is raised rather than fixed.
    """


@dataclass(frozen=True)
class RecapturePlan:
    """What the plugin owning `technology` needs for a targeted re-capture.

    Both `sample_rate_hz` and `dwell_s` come from the plugin
    (docs/ROADMAP.md M15 Stage E task 1: "the plugin must declare what it
    needs; the survey must not know"). Nothing here hardcodes a rate or a
    dwell for any technology.
    """

    technology: str
    sample_rate_hz: float
    dwell_s: float
    bandwidth_hz: float


def plan_recapture(technology: str, bandwidth_hz: float) -> RecapturePlan:
    """Ask the registered plugin for `technology` what it needs.

    Raises `NoDecoderRegistered` — translated from the registry's own
    `KeyError` — for a technology with no registered plugin. The caller
    decides what finding that becomes; this function does not know about
    findings at all.
    """
    try:
        plugin: DecoderPlugin = get_plugin(technology)
    except KeyError as exc:
        raise NoDecoderRegistered(str(exc)) from exc
    return RecapturePlan(
        technology=technology,
        sample_rate_hz=plugin.required_sample_rate(bandwidth_hz),
        dwell_s=plugin.required_dwell_s(bandwidth_hz),
        bandwidth_hz=bandwidth_hz,
    )


def bandwidth_for_candidate(
    hypotheses: list[ChannelHypothesis], technology: str, centre_hz: float
) -> float | None:
    """The channel bandwidth Stage B proposed for the winning (technology,
    centre) pair: its top-ranked hypothesis there, by Stage B's own
    `rank_key` (docs/SURVEY.md §3.5) — the same ordering Stage B uses to pick
    a most-likely candidate, reused rather than re-invented.

    Returns `None` when Stage C classified a centre Stage B never proposed a
    hypothesis for there -- the known-carrier and negative-control centres
    `tools/survey_classify.py` classifies with all four detectors regardless
    of Stage B (docs/SURVEY.md §4.1). The caller falls back to the block
    width in that case.
    """
    matches = [
        h for h in hypotheses
        if h.technology.value == technology and h.centre_hz == centre_hz
    ]
    if not matches:
        return None
    return min(matches, key=rank_key).channel_bandwidth_hz


def energy_no_match_finding(
    *,
    timestamp_utc: str,
    centre_hz: float,
    classifier_outcome: str,
    tile_index: int | None = None,
    block_low_hz: float | None = None,
    block_high_hz: float | None = None,
    peak_over_floor_db: float | None = None,
    source: str | None = None,
    detail: dict | None = None,
) -> SurveyFinding:
    """Task 3: unclassified (or ambiguous) -> energy present, no technology
    matched, carrying the block's bandwidth and its level above the floor.

    `classifier_outcome` is Stage C's own `Outcome` value ("unclassified" or
    "ambiguous") -- both collapse to `SurveyOutcome.ENERGY_NO_MATCH` at the
    survey level (neither committed to a technology), while the distinction
    between them is kept in `detail` for a reader who wants it. Also used for
    a block Stage C could never capture at all (`classifier_outcome=
    "block_too_wide_for_capture"`, no classifier having run) -- see
    `tools/survey_classify_capture.py::build_plan`'s `skipped_blocks`.
    """
    occupied_bandwidth_hz = (
        block_high_hz - block_low_hz
        if block_low_hz is not None and block_high_hz is not None
        else None
    )
    return SurveyFinding(
        outcome=SurveyOutcome.ENERGY_NO_MATCH,
        timestamp_utc=timestamp_utc,
        centre_freq_hz=centre_hz,
        technology=None,
        tile_index=tile_index,
        block_low_hz=block_low_hz,
        block_high_hz=block_high_hz,
        occupied_bandwidth_hz=occupied_bandwidth_hz,
        peak_over_floor_db=peak_over_floor_db,
        classifier_outcome=classifier_outcome,
        source=source,
        detail=detail or {},
    )


def decode_failed_finding(
    *,
    timestamp_utc: str,
    centre_hz: float,
    technology: str,
    surrogate_margin_db: float | None,
    runner_up: str | None = None,
    runner_up_margin_db: float | None = None,
    tile_index: int | None = None,
    block_low_hz: float | None = None,
    block_high_hz: float | None = None,
    source: str | None = None,
    detail: dict | None = None,
) -> SurveyFinding:
    """Task 3: classified and decode failed -> technology matched, decode
    failed, carrying the classifier's surrogate margin so the finding is
    quantified. `technology` is always set here -- a decode failure is never
    recorded as `energy_no_match`, by `SurveyFinding.__post_init__`'s own
    check as well as by construction here.
    """
    return SurveyFinding(
        outcome=SurveyOutcome.DECODE_FAILED,
        timestamp_utc=timestamp_utc,
        centre_freq_hz=centre_hz,
        technology=technology,
        tile_index=tile_index,
        block_low_hz=block_low_hz,
        block_high_hz=block_high_hz,
        classifier_outcome="classified",
        surrogate_margin_db=surrogate_margin_db,
        runner_up=runner_up,
        runner_up_margin_db=runner_up_margin_db,
        source=source,
        detail=detail or {},
    )


def findings_for_reports(
    reports: list[CellReport],
    *,
    tile_index: int | None,
    surrogate_margin_db: float | None,
    runner_up: str | None,
    runner_up_margin_db: float | None,
    detail: dict[str, Any] | None = None,
) -> list[tuple[SurveyFinding, CellReport]]:
    """Task 4, §6 item 1: one `(finding, report)` pair per `CellReport`, in
    the order the plugin returned them. **No argmax**: every report the
    plugin produced is turned into a finding, so WCDMA and NR's several
    cells per capture all survive, exactly as M13 Stage D required
    (docs/WCDMA_DECODER.md §5.5).

    `detail` (M18 step 4) is applied to every finding this call produces --
    e.g. the capture/decode wall-clock split, or an LTE cross-check warning
    between Stage C's classified PCI/N_RB and this capture's own srsue
    result. Never a per-report value here: a caller with several reports
    from one capture (WCDMA/NR) shares one capture, so it shares one detail.
    """
    out = []
    for report in reports:
        outcome = outcome_for_confidence(report.confidence)
        finding = SurveyFinding(
            outcome=outcome,
            timestamp_utc=report.timestamp_utc,
            centre_freq_hz=report.centre_freq_hz,
            technology=report.technology,
            tile_index=tile_index,
            classifier_outcome="classified",
            surrogate_margin_db=surrogate_margin_db,
            runner_up=runner_up,
            runner_up_margin_db=runner_up_margin_db,
            source=report.source,
            detail=dict(detail) if detail else {},
        )
        out.append((finding, report))
    return out


def neighbour_skipped_finding(
    *,
    timestamp_utc: str,
    centre_hz: float,
    technology: str,
    surrogate_margin_db: float | None,
    decided_by_centre_hz: float,
    decided_by_margin_db: float | None,
    decided_by_cell_id: str | None,
    spacing_hz: float,
    runner_up: str | None = None,
    runner_up_margin_db: float | None = None,
    tile_index: int | None = None,
    block_low_hz: float | None = None,
    block_high_hz: float | None = None,
) -> SurveyFinding:
    """A classified candidate Stage E deliberately did **not** capture,
    because an immediate raster neighbour with a *higher* surrogate margin
    already decoded a full identity (GSM neighbour dedup).

    Recorded as `decode_failed` rather than `energy_no_match` because the
    classifier did match a technology with a quantified margin, and that
    must not be collapsed into "no technology matched". What separates this
    from an ordinary `decode_failed` is `detail["skipped"]`, which names the
    neighbour that decided it, that neighbour's margin and decoded identity,
    and the raster spacing used -- so a reader can always tell a decoder
    that ran and found nothing from a capture this project chose not to
    take, and can re-run the skipped centre by hand from the finding alone
    (CLAUDE.md rule 8: never a silent absence).
    """
    return decode_failed_finding(
        timestamp_utc=timestamp_utc,
        centre_hz=centre_hz,
        technology=technology,
        surrogate_margin_db=surrogate_margin_db,
        runner_up=runner_up,
        runner_up_margin_db=runner_up_margin_db,
        tile_index=tile_index,
        block_low_hz=block_low_hz,
        block_high_hz=block_high_hz,
        source=None,  # no capture was taken, so there are no bytes to cite
        detail={
            "skipped": {
                "reason": "adjacent_channel_decoded",
                "decided_by_centre_hz": decided_by_centre_hz,
                "decided_by_margin_db": decided_by_margin_db,
                "decided_by_cell_id": decided_by_cell_id,
                "spacing_hz": spacing_hz,
                "no_capture_taken": True,
            }
        },
    )
