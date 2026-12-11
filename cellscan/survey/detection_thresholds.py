# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-technology detection thresholds, enforcement, and provenance."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from cellscan.survey.hypotheses import Technology


class ThresholdStatus(str, Enum):
    """How much evidence stands behind a threshold."""

    INHERITED = "inherited"
    """Taken from another detector and never re-derived for this technology.

"""

    PROVISIONAL = "provisional"
    """Derived from a negative control, not yet validated.

    Good enough to propose a candidate for decoding; not good enough to report
    as a finding without saying so.
    """

    VALIDATED = "validated"
    """Derived from a negative control, held against out-of-sample negatives,
    and confirmed by at least one decode. Nothing carries this yet."""


class ThresholdEnforcement(str, Enum):
    """Whether editing the registry entry changes a decision."""

    CELLSCAN = "cellscan"
    """`cellscan/survey/` applies it. Editing it takes effect."""

    REUSED_DETECTOR = "reused_detector"
    """The reused M11/M12 detector applies its own constant and this entry
    mirrors it. Editing it here would **not** take effect; the tool would have
    to change, which docs/ROADMAP.md M15 Stage C forbids."""


@dataclass(frozen=True)
class Calibration:
    """Recorded calibration evidence, when available."""

    control_session: str
    """Capture session id of the negative control, e.g. `negative-control`."""
    control_kind: str
    """`terminated`, `empty_spectrum`, or `none`."""
    control_date: str
    """UTC date the control was captured, ISO `YYYY-MM-DD`."""
    n_negative_tests: int
    """Number of negative tests."""
    max_negative_db: float
    """The largest value the statistic reached anywhere in that population."""
    false_alarm_rate_per_test: float
    """False-alarm rate per negative test."""
    rule: str
    """How the threshold follows from the evidence."""
    document: str
    """Reference for the evidence."""

    def summary(self) -> str:
        return (
            f"{self.control_session} ({self.control_kind}, {self.control_date}): "
            f"max {self.max_negative_db:+.2f} dB over {self.n_negative_tests} "
            f"tests, pfa {self.false_alarm_rate_per_test:.1e}; {self.document}"
        )


@dataclass(frozen=True)
class DetectionThreshold:
    """One technology's gates, with the evidence for them."""

    technology: str
    peak_to_floor_db: float
    surrogate_margin_db: float
    status: ThresholdStatus
    enforced_by: ThresholdEnforcement
    provenance: str
    """One line on where these numbers came from, for a human reading a report."""
    calibration: Calibration | None = None
    peak_to_floor_calibration: Calibration | None = None
    """Evidence for the separate peak-to-floor gate, when available."""
    weak_candidate_margin_db: float | None = None
    """The lower edge of a second, softer band below `surrogate_margin_db`.

"""
    weak_candidate_calibration: Calibration | None = None

    @property
    def is_validated(self) -> bool:
        """Only `VALIDATED` counts. `INHERITED` and `PROVISIONAL` both mean a
        report must say the number is not yet earned, for different reasons."""
        return self.status is ThresholdStatus.VALIDATED

    def as_record(self) -> dict:
        """Flat dict for embedding in a result row."""
        return {
            "technology": self.technology,
            "peak_to_floor_gate_db": self.peak_to_floor_db,
            "surrogate_margin_gate_db": self.surrogate_margin_db,
            "weak_candidate_margin_gate_db": self.weak_candidate_margin_db,
            "status": self.status.value,
            "enforced_by": self.enforced_by.value,
            "provenance": self.provenance,
            "calibration": (
                self.calibration.summary() if self.calibration else None
            ),
            "peak_to_floor_calibration": (
                self.peak_to_floor_calibration.summary()
                if self.peak_to_floor_calibration
                else None
            ),
            "weak_candidate_calibration": (
                self.weak_candidate_calibration.summary()
                if self.weak_candidate_calibration
                else None
            ),
        }


# Observation-specific calibration details are not distributed. The
# threshold entries retain their numeric gate values and report no calibration
# object when the underlying evidence is unavailable.
LTE_MARGIN_CALIBRATION = None
LTE_PEAK_TO_FLOOR_NOTE = None
LTE_FOLD_GATE_CALIBRATION = None
LTE_WEAK_CANDIDATE_CALIBRATION = None


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

_INHERITED_PEAK_TO_FLOOR_DB = 10.0
_INHERITED_SURROGATE_MARGIN_DB = 6.0

THRESHOLDS: dict[str, DetectionThreshold] = {
    Technology.GSM.value: DetectionThreshold(
        technology=Technology.GSM.value,
        peak_to_floor_db=_INHERITED_PEAK_TO_FLOOR_DB,
        surrogate_margin_db=_INHERITED_SURROGATE_MARGIN_DB,
        status=ThresholdStatus.INHERITED,
        enforced_by=ThresholdEnforcement.CELLSCAN,
        provenance="Inherited detector thresholds; not calibrated against a "
                   "GSM negative control.",
    ),
    Technology.WCDMA.value: DetectionThreshold(
        technology=Technology.WCDMA.value,
        peak_to_floor_db=_INHERITED_PEAK_TO_FLOOR_DB,
        surrogate_margin_db=_INHERITED_SURROGATE_MARGIN_DB,
        status=ThresholdStatus.INHERITED,
        enforced_by=ThresholdEnforcement.REUSED_DETECTOR,
        provenance="M12 Stage A's own GATE_SNR_DB / GATE_PSC_SPECIFICITY_DB, "
                   "applied inside tools/wcdma_spike.py alongside its slot-"
                   "rhythm and consecutive-slot gates; mirrored here",
    ),
    Technology.LTE.value: DetectionThreshold(
        technology=Technology.LTE.value,
        peak_to_floor_db=_INHERITED_PEAK_TO_FLOOR_DB,
        # docs/SURVEY.md §9R.4. NOT final -- see ThresholdStatus.PROVISIONAL.
        surrogate_margin_db=2.0,
        status=ThresholdStatus.PROVISIONAL,
        enforced_by=ThresholdEnforcement.CELLSCAN,
        provenance="Provisional LTE candidate threshold calibrated against "
                   "terminated-input controls. The fold gate can reject real "
                   "signals and its counterexample remains unresolved. "
                   "The margin does not localise a carrier; a weak band is "
                   "dispatched to decoding without claiming detection. This "
                   "registry verdict is diagnostic; classification uses a "
                   "confirmed MIB from the raster cell search.",
        calibration=LTE_MARGIN_CALIBRATION,
        peak_to_floor_calibration=LTE_PEAK_TO_FLOOR_NOTE,
        weak_candidate_margin_db=1.5,
        weak_candidate_calibration=LTE_WEAK_CANDIDATE_CALIBRATION,
    ),
    Technology.NR.value: DetectionThreshold(
        technology=Technology.NR.value,
        peak_to_floor_db=_INHERITED_PEAK_TO_FLOOR_DB,
        surrogate_margin_db=_INHERITED_SURROGATE_MARGIN_DB,
        status=ThresholdStatus.INHERITED,
        enforced_by=ThresholdEnforcement.REUSED_DETECTOR,
        provenance="M11 Stage A's own PEAK_TO_FLOOR_GATE_DB / "
                   "SURROGATE_MARGIN_GATE_DB, applied inside tools/nr_spike.py "
                   "where it also gates the fine-CFO refinement pass, so it "
                   "changes what NR reports and not only what it concludes; "
                   "mirrored here and asserted equal by test",
    ),
}


def threshold_for(technology: str | Technology) -> DetectionThreshold:
    """The registry entry for one technology. Raises rather than defaulting.

    CLAUDE.md §3 rule 8: a missing threshold is a loud error, never a silent
    fallback to somebody else's number — which is the failure mode this whole
    module exists to undo.
    """
    key = technology.value if isinstance(technology, Technology) else str(technology)
    try:
        return THRESHOLDS[key]
    except KeyError:
        raise KeyError(
            f"no detection threshold registered for {key!r}; "
            f"known technologies are {sorted(THRESHOLDS)}"
        ) from None


def unvalidated_technologies() -> list[str]:
    """Technologies whose threshold is not yet validated — every one of them,
    today. Reports say so rather than implying four earned numbers."""
    return sorted(k for k, v in THRESHOLDS.items() if not v.is_validated)


def technologies_with_status(status: ThresholdStatus) -> list[str]:
    return sorted(k for k, v in THRESHOLDS.items() if v.status is status)
