# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage C's WCDMA confirmer: the registered decoder, used as the oracle.

This module replaces the verdict -- not the score -- with the decoder's own
answer, exactly the way `cellscan/survey/lte_cellsearch.py` replaced LTE's
(docs/ARCHITECTURE.md D38, and D41 here): a row is `classified` as WCDMA when
`cellscan/decoders/wcdma/plugin.py`'s own Stage A -> Stage B -> Stage C chain
finds at least one cell whose primary scrambling code is consistent with an
SSCH code group, and not otherwise. The correlator's score and surrogate
margin are kept verbatim as diagnostics so the margin-ordered reports and
`tools/survey_truth_compare.py`'s leak view keep working.

**This adds no decode capability to the survey** (CLAUDE.md §2's last
bullet). Nothing here correlates, folds or despreads anything: every line of
DSP is `WcdmaPlugin`'s, reached through `stage_a_analyse` and `_find_cells`,
which are the same two calls `WcdmaPlugin.decode` itself makes. If this
module and a `cellscan wcdma` run disagree about a carrier, that is a bug in
M12/M13 to be raised, not something to patch around here.

**It is not a CRC.** A CPICH scrambling code confirmed against an SSCH code
group is two independent code families agreeing (docs/WCDMA_DECODER.md §5.6),
which is strong -- 13 for 13 across M12's live rounds -- but it is not a
checksum-protected message. So `detail["crc_verified"]` is deliberately never
set here, and `classify.decide()`'s CRC short-circuit does not apply to a
WCDMA row; it competes on margin like any other classifier. Calling it
CRC-verified to win that comparison would be precisely CLAUDE.md rule 8's
fabricated default.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cellscan.model.wcdma_constants import CHIPS_PER_SLOT, SLOTS_PER_FRAME

logger = logging.getLogger("cellscan.survey.wcdma_confirm")

# How far below a gate a candidate may sit and still be handed to the
# confirmer. The point of confirming is that the *detector* is the thing under
# suspicion, so the pass has to reach candidates the detector rejected -- a
# confirmer that only ever sees rows that already fired can raise precision
# and can never raise recall, which is the half docs/SURVEY.md §9V.8 says is
# missing (weak-tier candidates never reaching dispatch).
#
CONFIRM_SLACK_DB = 3.0

# `WcdmaPlugin` detects over `ANALYSIS_FRAMES + 1` radio frames. A window
# shorter than that cannot be confirmed at all, and saying so is better than
# handing the plugin a short array and reading whatever falls out.
# `classify.WCDMA_WINDOW_S` is chosen to clear this.
_CONFIRM_MIN_FRAMES = 21


@dataclass(frozen=True)
class ConfirmedCell:
    """One cell the decoder found, with the provenance M12 Stage C records."""

    primary_scrambling_code: int
    code_group: int
    margin_db: float
    n_slots_confirmed: int | None
    frame_start_source: str
    code_group_source: str

    @property
    def independently_corroborated(self) -> bool:
        """True when the code group is an *independent* SSCH reading.

"""
        return self.code_group_source == "stage_b"

    def as_record(self) -> dict[str, Any]:
        return {
            "primary_scrambling_code": self.primary_scrambling_code,
            "code_group": self.code_group,
            "cpich_margin_db": round(float(self.margin_db), 2),
            "n_slots_confirmed": self.n_slots_confirmed,
            "frame_start_source": self.frame_start_source,
            "code_group_source": self.code_group_source,
            "independently_corroborated": self.independently_corroborated,
        }


@dataclass(frozen=True)
class ConfirmResult:
    """What the confirmation pass concluded at one candidate centre."""

    attempted: bool
    """False when the row was nowhere near firing, or the window was too short."""
    cell_found: bool
    cells: list[ConfirmedCell] = field(default_factory=list)
    skip_reason: str | None = None
    error: str | None = None
    cfo_hz: float | None = None
    n_frames: int | None = None
    elapsed_s: float | None = None

    def as_record(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "cell_found": self.cell_found,
            "n_cells": len(self.cells),
            # Rule 11: every cell on the carrier, never the strongest one.
            "cells": [c.as_record() for c in self.cells],
            "primary_scrambling_codes": [
                c.primary_scrambling_code for c in self.cells
            ],
            "skip_reason": self.skip_reason,
            "error": self.error,
            "cfo_hz": self.cfo_hz,
            "n_frames": self.n_frames,
            "elapsed_s": self.elapsed_s,
        }


def should_confirm(score: Any, slack_db: float = CONFIRM_SLACK_DB) -> tuple[bool, str | None]:
    """Is this row worth a confirmation pass? Returns (yes, why-not).

    Yes when the detector fired, or when both of its dB-valued gates are
    within `slack_db` of their thresholds. The thresholds are read off the
    reused detector rather than restated, so this cannot drift away from
    `tools/wcdma_spike.py` the way docs/SURVEY.md §9R describes.
    """
    if score is None:
        return False, "no wcdma score at this centre"
    if score.detected:
        return True, None

    from cellscan.survey.classify import _load_reused_detector

    spike = _load_reused_detector("wcdma_spike")
    if score.score_db < spike.GATE_SNR_DB - slack_db:
        return False, (
            f"peak-to-floor {score.score_db:.2f} dB is more than {slack_db:.1f} dB "
            f"below the {spike.GATE_SNR_DB:.1f} dB gate"
        )
    if score.surrogate_margin_db < spike.GATE_PSC_SPECIFICITY_DB - slack_db:
        return False, (
            f"surrogate margin {score.surrogate_margin_db:.2f} dB is more than "
            f"{slack_db:.1f} dB below the {spike.GATE_PSC_SPECIFICITY_DB:.1f} dB gate"
        )
    return True, None


def confirm(iq: np.ndarray, sample_rate_hz: float) -> ConfirmResult:
    """Run `WcdmaPlugin`'s own Stage A/B/C over one candidate's baseband.

"""
    from cellscan.decoders.wcdma.plugin import _find_cells, stage_a_analyse
    from tools.wcdma_spike import samples_per_chip

    started = time.monotonic()
    try:
        sps = samples_per_chip(sample_rate_hz)
    except ValueError as exc:
        return ConfirmResult(attempted=False, cell_found=False, skip_reason=str(exc))

    frame_samples = SLOTS_PER_FRAME * CHIPS_PER_SLOT * sps
    n_frames = int(iq.size // frame_samples)
    if n_frames < _CONFIRM_MIN_FRAMES:
        return ConfirmResult(
            attempted=False,
            cell_found=False,
            n_frames=n_frames,
            skip_reason=(
                f"{n_frames} radio frames in the window, the decoder's "
                f"detection chain needs {_CONFIRM_MIN_FRAMES}"
            ),
        )

    detect = np.ascontiguousarray(iq[: _CONFIRM_MIN_FRAMES * frame_samples])
    try:
        stage_a, slot_profile = stage_a_analyse(detect, sample_rate_hz)
        found = _find_cells(detect, sps, sample_rate_hz, stage_a.best_cfo_hz, slot_profile)
    except Exception as exc:  # the decoder's failure is a finding, not a crash
        logger.warning("wcdma confirmation failed: %s", exc)
        return ConfirmResult(
            attempted=True,
            cell_found=False,
            error=f"{type(exc).__name__}: {exc}",
            n_frames=n_frames,
            elapsed_s=round(time.monotonic() - started, 3),
        )

    cells = [
        ConfirmedCell(
            primary_scrambling_code=int(f.primary_scrambling_code),
            code_group=int(f.code_group),
            margin_db=float(f.margin_db),
            n_slots_confirmed=f.n_slots_confirmed,
            frame_start_source=f.frame_start_source,
            code_group_source=f.code_group_source,
        )
        for f in found
    ]
    return ConfirmResult(
        attempted=True,
        cell_found=bool(cells),
        cells=cells,
        cfo_hz=float(stage_a.best_cfo_hz),
        n_frames=n_frames,
        elapsed_s=round(time.monotonic() - started, 3),
    )
