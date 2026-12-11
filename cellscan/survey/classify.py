# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — the cheap classification layer.

Given a Stage B candidate — a legal channel centre, proposed from the raster
and not yet falsified — decide **which technology it is, or that it cannot be
told**, for a fraction of the cost of a decode (docs/ROADMAP.md M15 design
decision 4).

Four classifiers, one per technology, each returning a score and a surrogate
margin on the same scale:

| Technology | Signature | Where the detector comes from |
|---|---|---|
| GSM | FCCH pure tone at +1625/24 kHz | `cellscan/survey/gsm_fcch.py`, new here |
| WCDMA | PSC correlation, 2560-chip slot rhythm | `tools/wcdma_spike.py`, **M12 Stage A, reused unchanged** |
| NR | PSS m-sequence, length 127 | `tools/nr_spike.py`, **M11 Stage A, reused unchanged** |
| LTE | cell search + MIB, gated on the PBCH CRC (D38) | `cellscan/survey/lte_cellsearch.py` driving `tools/lte_cellsearch_file` (srsRAN's PHY library); the length-62 PSS correlator `cellscan/survey/lte_pss.py` is kept as a diagnostic score only |

**An absolute score is not a detection.** Each classifier uses a surrogate
comparison to assess its candidate.

**"Unclassified" is a first-class outcome.** A candidate where no classifier
beats its surrogate is not a failure of the survey; it is the survey saying
what it knows. So is a candidate where *two* classifiers fire within
`AMBIGUITY_GUARD_DB` of each other — a scanner that confidently mislabels NR
as LTE is worse than one that says it does not know.

"""

from __future__ import annotations

import importlib.util
import logging
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cellscan.survey import gsm_fcch
from cellscan.survey.detection_thresholds import (
    DetectionThreshold,
    ThresholdEnforcement,
    threshold_for,
)
from cellscan.survey.hypotheses import Technology
from cellscan.survey.lte_pss import LtePssCorrelator
from cellscan.runtime_paths import runtime_root

if TYPE_CHECKING:
    from cellscan.survey.lte_cellsearch import CentreResult
    from cellscan.survey.nr_confirm import ConfirmResult as NrConfirmResult
    from cellscan.survey.wcdma_confirm import ConfirmResult as WcdmaConfirmResult

logger = logging.getLogger("cellscan.survey.classify")

_REPO_ROOT = runtime_root()


def _load_reused_detector(name: str):
    """Import one of `tools/`'s detector modules by path, unmodified.

    Registered in `sys.modules` before execution because a module loaded by
    spec alone has `__module__` pointing at nothing, and `dataclasses` reads
    `sys.modules[cls.__module__].__dict__` while processing a class -- both
    tools define dataclasses and both would fail on import without this.
    """
    key = f"cellscan._reused.{name}"
    if key in sys.modules:
        return sys.modules[key]
    path = _REPO_ROOT / "tools" / f"{name}.py"
    if not path.is_file():
        raise ModuleNotFoundError(
            f"{path} is missing; Stage C reuses the M11 and M12 detectors "
            "rather than reimplementing them (docs/ROADMAP.md M15 Stage C)"
        )
    spec = importlib.util.spec_from_file_location(key, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Detector operating points
# ---------------------------------------------------------------------------

# Every classifier's sub-band is extracted at a rate its own detector can use
# without resampling. None of them needs 23.04 MS/s -- the rate a 15 MHz LTE
# *decode* needs and the reason docs/ROADMAP.md M15 Stage C asks about this
# explicitly. Classification is cheap because the sync signals are narrow:
#
#   GSM   400 kHz   the 200 kHz channel plus room for surrogate offsets
#   WCDMA 7.68 MS/s two samples per 3.84 Mcps chip, the M12 correlator's grid
#   LTE   n/a       the PSS correlator slices the capture spectrum directly
#   NR    n/a       the M11 correlator slices the capture spectrum directly
GSM_SUBBAND_RATE_HZ = gsm_fcch.SUBBAND_HZ
WCDMA_SUBBAND_RATE_HZ = 7_680_000.0

# Analysis window. 100 ms is M11 Stage A's, and using the same one means the
# NR figures this stage reports can be read against that stage's. It is also
# what makes the FFT bin size 10 Hz at every rate on the capture ladder, which
# every slice boundary below has to land on exactly.
ANALYSIS_WINDOW_S = 0.100

# The FCCH rhythm is 46.15 ms and the 51-multiframe is 235.4 ms, so the GSM
# classifier gets a longer window than the other three -- 250 ms holds five
# FCCH bursts where 100 ms holds two. It costs nothing: the GSM sub-band is
# 400 kHz, so 250 ms of it is 100 000 samples.
GSM_WINDOW_S = 0.250
WCDMA_WINDOW_S = 0.250

# Candidate centres are on a raster (Stage B) and the capture tune is rounded
# to 100 kHz by `align_centre`, so every offset is a whole number of 10 kHz
# and lands exactly on a 10 Hz bin. The alignment is done by mixing rather
# than by re-tuning: it moves the capture's own DC spur with it, keeping the
# spur where `cellscan/survey/targeted.py` put it.
CENTRE_ALIGNMENT_HZ = 100_000.0
WCDMA_CFO_GRID_HZ = (-4_000.0, -2_000.0, 0.0, 2_000.0, 4_000.0)

# Two classifiers firing within this of each other is not a classification.
# Half the 6 dB surrogate gate: far enough apart that the winner's margin is
# not explicable by the loser's noise, close enough that a genuine
# co-channel pair is reported as ambiguous rather than as the louder one.
AMBIGUITY_GUARD_DB = 3.0


class Outcome(str, Enum):
    """What a candidate's classification concluded."""

    CLASSIFIED = "classified"
    UNCLASSIFIED = "unclassified"
    """No classifier beat its surrogate."""
    AMBIGUOUS = "ambiguous"
    """More than one did, too close together to choose between."""


@dataclass(frozen=True)
class ClassifierScore:
    """One technology's verdict on one candidate centre, and the gate it met.

"""

    technology: str
    score_db: float
    """Peak-to-floor of the detector's own statistic, in dB."""
    surrogate_margin_db: float
    """Score minus the best score any surrogate reached on the same data."""
    detected: bool
    threshold: DetectionThreshold | None = None
    """The registry entry this verdict was judged against."""
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def threshold_status(self) -> str | None:
        return self.threshold.status.value if self.threshold else None

    @property
    def margin_over_gate_db(self) -> float | None:
        """How much headroom this result had. Negative means it did not fire."""
        if self.threshold is None:
            return None
        return round(
            self.surrogate_margin_db - self.threshold.surrogate_margin_db, 2
        )

    def provenance_record(self) -> dict[str, Any]:
        """What a report or a stored row carries alongside the score."""
        if self.threshold is None:
            return {"threshold": None}
        return {
            "threshold": self.threshold.as_record(),
            "margin_over_gate_db": self.margin_over_gate_db,
            "threshold_status": self.threshold.status.value,
        }


@dataclass(frozen=True)
class CandidateClassification:
    """The four scores at one candidate centre, and what they add up to."""

    centre_hz: float
    outcome: Outcome
    technology: str | None
    margin_db: float | None
    """The winning classifier's surrogate margin, or None if there is none."""
    runner_up: str | None
    runner_up_margin_db: float | None
    scores: list[ClassifierScore] = field(default_factory=list)

    @property
    def classified(self) -> bool:
        return self.outcome is Outcome.CLASSIFIED


def decide(centre_hz: float, scores: list[ClassifierScore]) -> CandidateClassification:
    """Turn four scores into one outcome. Margins decide; scores never do.

    **A CRC-verified detection outranks every margin** (docs/LTE_CELLSEARCH.md,
    ARCHITECTURE.md D38). A score whose `detail["crc_verified"]` is true
    decoded a checksum-protected message at this exact centre, which no
    surrogate margin can imitate; it classifies the candidate as its own
    technology whatever the other classifiers' margins say, and the loudest
    other fired classifier is kept as the runner-up for the record. Two
    CRC-verified technologies at one centre are reported as ambiguous, never
    resolved.
    """
    crc_verified = [s for s in scores if s.detected and s.detail.get("crc_verified")]
    if crc_verified:
        winner = crc_verified[0]
        others = sorted(
            (s for s in scores if s.detected and s is not winner),
            key=lambda s: s.surrogate_margin_db,
            reverse=True,
        )
        runner_up = others[0] if others else None
        several = len({s.technology for s in crc_verified}) > 1
        return CandidateClassification(
            centre_hz=float(centre_hz),
            outcome=Outcome.AMBIGUOUS if several else Outcome.CLASSIFIED,
            technology=None if several else winner.technology,
            margin_db=winner.surrogate_margin_db,
            runner_up=runner_up.technology if runner_up is not None else None,
            runner_up_margin_db=(
                runner_up.surrogate_margin_db if runner_up is not None else None
            ),
            scores=list(scores),
        )

    fired = sorted(
        (s for s in scores if s.detected),
        key=lambda s: s.surrogate_margin_db,
        reverse=True,
    )
    if not fired:
        return CandidateClassification(
            centre_hz=float(centre_hz),
            outcome=Outcome.UNCLASSIFIED,
            technology=None,
            margin_db=None,
            runner_up=None,
            runner_up_margin_db=None,
            scores=list(scores),
        )
    winner = fired[0]
    runner_up = fired[1] if len(fired) > 1 else None
    gap = (
        winner.surrogate_margin_db - runner_up.surrogate_margin_db
        if runner_up is not None
        else float("inf")
    )
    outcome = Outcome.CLASSIFIED if gap >= AMBIGUITY_GUARD_DB else Outcome.AMBIGUOUS
    return CandidateClassification(
        centre_hz=float(centre_hz),
        outcome=outcome,
        technology=winner.technology if outcome is Outcome.CLASSIFIED else None,
        margin_db=winner.surrogate_margin_db,
        runner_up=runner_up.technology if runner_up is not None else None,
        runner_up_margin_db=(
            runner_up.surrogate_margin_db if runner_up is not None else None
        ),
        scores=list(scores),
    )


# ---------------------------------------------------------------------------
# Getting each classifier the samples it wants
# ---------------------------------------------------------------------------


def align_centre(
    iq: np.ndarray,
    sample_rate_hz: float,
    centre_hz: float,
    grid_hz: float = CENTRE_ALIGNMENT_HZ,
) -> tuple[np.ndarray, float]:
    """Mix `iq` so its nominal centre is the nearest multiple of `grid_hz`.

    The targeted captures are tuned to `block_high + 500 kHz`, and a block
    edge is a Stage A bin edge at 1.875 kHz resolution -- so a tune is not on
    any round grid, and a candidate's offset from it is not a whole number of
    FFT bins. Every correlator here refuses a fractional-bin offset rather
    than rounding one (`LtePssCorrelator._sub_band_spectrum`,
    `tools/nr_spike.py::PssCorrelator._sub_band_spectrum`), and refusing would
    silently drop the candidate.

    Mixing rather than re-tuning is what keeps the DC guard: the capture's own
    DC spur stays at the frequency the hardware put it at, which
    `cellscan/survey/targeted.py` placed outside the block.
    """
    aligned = round(float(centre_hz) / grid_hz) * grid_hz
    delta = aligned - float(centre_hz)
    if delta == 0.0:
        return np.asarray(iq), aligned
    t = np.arange(len(iq), dtype=np.float64) / float(sample_rate_hz)
    shifted = np.asarray(iq) * np.exp(-2j * np.pi * delta * t).astype(np.complex64)
    return shifted.astype(np.complex64), aligned


class Subband:
    """One FFT of one capture window, sliced into whatever a detector wants.

    The same trick `tools/nr_spike.py` uses to make a whole raster affordable,
    generalised to an arbitrary output rate: band-limiting and mixing to
    baseband are both just choosing which bins to copy, and the cost per
    extraction is one inverse FFT of the *output* length rather than of the
    capture length.

    Extracting at a rate higher than the capture's is allowed and is exact
    interpolation, not invention: the sub-band is already band-limited by the
    capture, and zero-padding its spectrum is the ideal interpolator. The
    WCDMA classifier needs it whenever a block was captured below 7.68 MS/s,
    and the caller is told so through `upsampled`.
    """

    def __init__(self, iq: np.ndarray, sample_rate_hz: float) -> None:
        self.n = len(iq)
        self.sample_rate_hz = float(sample_rate_hz)
        self.bin_hz = self.sample_rate_hz / self.n
        self.spectrum = np.fft.fft(np.asarray(iq, dtype=np.complex64))

    def upsampled(self, out_rate_hz: float) -> bool:
        return out_rate_hz > self.sample_rate_hz

    def extract(self, offset_hz: float, out_rate_hz: float) -> np.ndarray:
        """`out_rate_hz` of spectrum centred on `offset_hz`, as a time series."""
        m = out_rate_hz / self.bin_hz
        if abs(m - round(m)) > 1e-6:
            raise ValueError(
                f"{out_rate_hz} Hz is not a whole number of {self.bin_hz} Hz bins"
            )
        m = int(round(m))
        centre_bin = offset_hz / self.bin_hz
        if abs(centre_bin - round(centre_bin)) > 1e-6:
            raise ValueError(
                f"offset {offset_hz} Hz is not a whole number of "
                f"{self.bin_hz} Hz bins"
            )
        centre_bin = int(round(centre_bin))
        keep = min(m, self.n)
        signed = np.arange(-(keep // 2), keep - keep // 2)
        out = np.zeros(m, dtype=np.complex64)
        out[signed % m] = self.spectrum[(centre_bin + signed) % self.n]
        return (np.fft.ifft(out) * (m / self.n)).astype(np.complex64)


# ---------------------------------------------------------------------------
# The four classifiers
# ---------------------------------------------------------------------------


def classify_gsm(subband: Subband, centre_hz: float, capture_centre_hz: float) -> ClassifierScore:
    """FCCH tone detection. `cellscan/survey/gsm_fcch.py`."""
    iq = subband.extract(centre_hz - capture_centre_hz, GSM_SUBBAND_RATE_HZ)
    result = gsm_fcch.analyse(iq, GSM_SUBBAND_RATE_HZ, centre_hz)
    return ClassifierScore(
        technology=Technology.GSM.value,
        score_db=result.peak_to_floor_db,
        surrogate_margin_db=result.surrogate_margin_db,
        detected=result.detected,
        threshold=threshold_for(Technology.GSM),
        detail={
            "peak_time_s": result.peak_time_s,
            "n_bursts": result.n_bursts,
            "median_burst_spacing_ms": result.median_burst_spacing_ms,
            "surrogate_best_db": result.surrogate_best_db,
        },
    )


def classify_wcdma(
    subband: Subband,
    centre_hz: float,
    capture_centre_hz: float,
    *,
    baseband: np.ndarray | None = None,
) -> ClassifierScore:
    """The M12 Stage A PSC correlator, reused unchanged.

    `tools/wcdma_spike.py::analyse` is called with a narrowed CFO grid and
    nothing else changed: same PSC, same fold, same eight surrogates, same
    period sweep, same floor estimator. `detected` requires all four of M12
    Gate A's measurements, not just the two this module scores on -- the slot
    rhythm and the consecutive-slot count are what separate a UMTS carrier
    from anything else that folds cleanly at 2560 chips, and dropping them
    here would weaken a gate M12 paid for.

    ``baseband`` (M34, docs/ARCHITECTURE.md D79) is this candidate's sub-band
    exactly as ``subband.extract(centre_hz - capture_centre_hz,
    WCDMA_SUBBAND_RATE_HZ)`` returns it, for a caller that has already
    extracted it and will hand the same array to the confirmation; it is used
    instead of extracting again. ``analyse`` is asked for ``diagnostics=False``
    because this function reads none of the four diagnostics that skips (the
    at-zero-CFO SNR, the CFO gain, the peak-spacing fields); the verdict and
    every field the returned score carries are unchanged.
    """
    spike = _load_reused_detector("wcdma_spike")
    iq = (
        baseband if baseband is not None
        else subband.extract(centre_hz - capture_centre_hz, WCDMA_SUBBAND_RATE_HZ)
    )
    result, _profile = spike.analyse(
        iq, WCDMA_SUBBAND_RATE_HZ, cfo_grid=np.asarray(WCDMA_CFO_GRID_HZ),
        diagnostics=False,
    )
    detected = bool(result.detected)
    # The verdict is the reused M12 detector's own -- it also requires the
    # slot rhythm and the consecutive-slot run, which are not in the registry
    # -- and the registry entry records the two gates that detector applies.
    # `ThresholdEnforcement.REUSED_DETECTOR` says editing them here would not
    # take effect, and `test_registry_mirrors_the_reused_detectors` asserts
    # they still agree with `tools/wcdma_spike.py`.
    threshold = threshold_for(Technology.WCDMA)
    assert threshold.enforced_by is ThresholdEnforcement.REUSED_DETECTOR
    return ClassifierScore(
        technology=Technology.WCDMA.value,
        score_db=round(result.psc_fold_snr_db, 2),
        surrogate_margin_db=round(result.psc_specificity_db, 2),
        detected=detected,
        threshold=threshold,
        detail={
            "measured_period_chips": result.measured_period_chips,
            "period_matches_slot": result.period_matches_slot,
            "longest_consecutive_slot_run": result.longest_consecutive_slot_run,
            "reason": result.reason,
            "best_cfo_hz": result.best_cfo_hz,
            "upsampled": subband.upsampled(WCDMA_SUBBAND_RATE_HZ),
        },
    )


def classify_nr(
    iq: np.ndarray,
    sample_rate_hz: float,
    capture_centre_hz: float,
    candidates: list[tuple[int, float]],
    scs_khz_list: tuple[int, ...] = (15, 30),
) -> list[ClassifierScore]:
    """The M11 Stage A PSS correlator, reused unchanged, over many candidates.

    `tools/nr_spike.py::analyse_window` takes the whole window and a candidate
    list because it shares one FFT across all of them; it is called once per
    capture rather than once per candidate for that reason. One score is
    returned per (GSCN, SCS) hypothesis, in the order given.
    """
    spike = _load_reused_detector("nr_spike")
    out: list[ClassifierScore] = []
    for h in spike.analyse_window(
        iq, sample_rate_hz, capture_centre_hz, candidates, scs_khz_list
    ):
        out.append(
            ClassifierScore(
                technology=Technology.NR.value,
                score_db=h.peak_to_floor_db,
                surrogate_margin_db=h.surrogate_margin_db,
                detected=h.detected,
                # M11's gate, applied inside `tools/nr_spike.py`, where it also
                # gates that detector's fine-CFO refinement pass -- so it
                # changes what NR reports, not only what it concludes.
                threshold=threshold_for(Technology.NR),
                detail={
                    "gscn": h.gscn,
                    "ssb_freq_hz": h.ssb_freq_hz,
                    "scs_khz": h.scs_khz,
                    "n_id_2": h.best_n_id_2,
                    "cfo_hz": h.best_cfo_hz,
                    "fold_period_ms": h.fold_period_ms,
                    "surrogate_best_db": h.surrogate_best_db,
                },
            )
        )
    return out


def classify_nr_confirmed(
    pss_score: ClassifierScore | None, result: "NrConfirmResult"
) -> ClassifierScore:
    """NR's Stage C verdict from the ssb_file_test confirmer
    (`cellscan/survey/nr_confirm.py`, ARCHITECTURE.md D44, operator decision
    2026-09-15 / M14-lite).

    The exact shape of `classify_lte_cellsearch` and
    `classify_wcdma_confirmed`, for the same reason (D38, D41): `detected`
    becomes the decoder's own answer -- a CRC-valid MIB, not the M11
    correlator's surrogate margin -- and the correlator's `score_db` and
    `surrogate_margin_db` stay in the row verbatim as diagnostics, with its
    inherited-gate verdict preserved in
    `detail["nr_detected_at_registry_gate"]` so nothing that used to read it
    loses the number.

    Unlike WCDMA's CPICH/SSCH agreement, `detail["crc_verified"]` **is** set
    here: PBCH's CRC-24C is a real checksum over a PCI-scrambled payload
    (`cellscan/survey/nr_confirm.py`'s own docstring), so
    `classify.decide()`'s CRC short-circuit applies to a confirmed NR row
    exactly as it already does to a confirmed LTE one.
    """
    detail: dict[str, Any] = dict(pss_score.detail) if pss_score is not None else {}
    detail.update(
        crc_verified=result.cell_found,
        nr_detected_at_registry_gate=pss_score.detected if pss_score is not None else None,
        pss_threshold=pss_score.provenance_record() if pss_score is not None else None,
        pss_absent=pss_score is None,
        confirmation=result.as_record(),
    )
    return ClassifierScore(
        technology=Technology.NR.value,
        score_db=pss_score.score_db if pss_score is not None else 0.0,
        surrogate_margin_db=(
            pss_score.surrogate_margin_db if pss_score is not None else 0.0
        ),
        detected=result.cell_found,
        threshold=None,
        detail=detail,
    )


def classify_lte(
    correlator: LtePssCorrelator, centre_hz: float, capture_centre_hz: float
) -> ClassifierScore | None:
    """The new LTE PSS correlator. `None` if the candidate is off the bin grid."""
    result = correlator.analyse(centre_hz, capture_centre_hz)
    if result is None:
        return None
    return ClassifierScore(
        technology=Technology.LTE.value,
        score_db=result.peak_to_floor_db,
        surrogate_margin_db=result.surrogate_margin_db,
        detected=result.detected,
        threshold=threshold_for(Technology.LTE),
        detail={
            "n_id_2": result.best_n_id_2,
            "cfo_hz": result.best_cfo_hz,
            "fold_period_ms": result.fold_period_ms,
            "peak_time_s": result.peak_time_s,
            "surrogate_best_db": result.surrogate_best_db,
            "tier": result.tier,
        },
    )


def classify_lte_cellsearch(
    pss_score: ClassifierScore | None,
    result: "CentreResult",
    pss_attempted: bool = True,
) -> ClassifierScore:
    """LTE's Stage C verdict from the raster cell search (docs/LTE_CELLSEARCH.md).

    `detected` is the cell search's confirmed MIB and nothing else. The PSS
    correlator's score is kept as a diagnostic: `score_db` and
    `surrogate_margin_db` are still its numbers (so the margin-ordered reports
    and the truth-comparison leak view keep working), its own 2.00 dB verdict is
    in `detail["pss_detected_at_registry_gate"]`, and `threshold` is None
    because no registry threshold decided this result.

    **`pss_attempted`** (2026-09-25 operator decision, Phase 2 of the survey
    speed plan): the caller now runs the correlator lazily, only for centres
    where the cell search already found a CRC-valid MIB, because the margin
    is only ever consumed downstream for a *confirmed* row (the LTE dispatch
    tie-break, `tools/survey_dispatch_capture.py:1096`
    `dispatch_lte_localized_group`, `:1301` `dispatch_lte_cluster`). Pass
    `False` when the caller skipped the correlator outright rather than
    running it and getting `None` back for landing off the bin grid --
    those are different facts and this keeps them distinguishable:
    `detail["pss_skipped"] = "no_crc_mib"` records the former,
    `detail["pss_off_grid"]` (unchanged meaning) the latter. `pss_off_grid`
    stays `False` on a skip -- marking it `True` there would claim a
    (never-run) grid check happened, which CLAUDE.md rule 8 forbids.
    `score_db`/`surrogate_margin_db` keep the established `0.0` sentinel
    (not `None`) on a skip, same as the pre-existing off-grid case: several
    consumers rank these numerically across rows without a `None` guard --
    `tools/survey_truth_compare.py`'s `classify_leak`/`best_score_for_tech`
    does `candidate["surrogate_margin_db"] > best["surrogate_margin_db"]`,
    which raises `TypeError` on a `None` operand -- and `0.0` can never
    out-rank a real detection or a real off-grid diagnostic there, so the
    skip cannot be mistaken for a stronger candidate. `detail["pss_skipped"]`
    is the unambiguous signal that no number was computed at all.
    """
    from cellscan.survey.lte_cellsearch import row_detail

    detail: dict[str, Any] = dict(pss_score.detail) if pss_score is not None else {}
    detail.update(
        crc_verified=result.cell_found,
        pss_detected_at_registry_gate=pss_score.detected if pss_score is not None else None,
        pss_threshold=pss_score.provenance_record() if pss_score is not None else None,
        pss_off_grid=pss_attempted and pss_score is None,
        pss_skipped="no_crc_mib" if not pss_attempted else None,
        cellsearch=row_detail(result),
        cellsearch_error=result.error,
        cellsearch_candidates=[
            {"pci": c.pci, "n_id_2": c.n_id_2, "psr": c.psr, "crc_passes": c.crc_passes,
             "mib_found": c.mib_found}
            for c in result.candidates
        ],
    )
    return ClassifierScore(
        technology=Technology.LTE.value,
        score_db=pss_score.score_db if pss_score is not None else 0.0,
        surrogate_margin_db=pss_score.surrogate_margin_db if pss_score is not None else 0.0,
        detected=result.cell_found,
        threshold=None,
        detail=detail,
    )


def classify_wcdma_confirmed(
    pss_score: ClassifierScore | None, result: "WcdmaConfirmResult"
) -> ClassifierScore:
    """WCDMA's Stage C verdict from the decoder (`cellscan/survey/wcdma_confirm.py`).

    The exact shape of `classify_lte_cellsearch`, for the same reason
    (docs/ARCHITECTURE.md D38, D41): `detected` becomes the decoder's own
    answer, and the M12 correlator's `score_db` and `surrogate_margin_db` stay
    in the row verbatim as diagnostics, with its four-clause verdict preserved
    in `detail["psc_detected_at_registry_gate"]` so nothing that used to read
    it loses the number.

    `threshold` is None because no registry threshold decided this result --
    same convention as LTE. `detail["crc_verified"]` is **not** set: a
    CPICH/SSCH agreement is not a checksum, see this module's sibling's
    docstring.
    """
    detail: dict[str, Any] = dict(pss_score.detail) if pss_score is not None else {}
    detail.update(
        psc_confirmed=result.cell_found,
        psc_detected_at_registry_gate=(
            pss_score.detected if pss_score is not None else None
        ),
        correlator_threshold=(
            pss_score.provenance_record() if pss_score is not None else None
        ),
        correlator_absent=pss_score is None,
        confirmation=result.as_record(),
    )
    return ClassifierScore(
        technology=Technology.WCDMA.value,
        score_db=pss_score.score_db if pss_score is not None else 0.0,
        surrogate_margin_db=(
            pss_score.surrogate_margin_db if pss_score is not None else 0.0
        ),
        detected=result.cell_found,
        threshold=None,
        detail=detail,
    )
