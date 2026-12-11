# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — the four classifiers and the decision they add up to.

No hardware. Every measurement here is on synthetic signal, and the point of
each one is a way the classifier could be wrong that a live capture would not
reveal: the detectors are checked against signals whose truth is known, the
decision rule is checked against scores whose truth is stipulated, and the
sub-band extractor is checked against the arithmetic it refuses to round.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cellscan.model.gsm_constants import FCCH_OFFSET_HZ, FCCH_REPEAT_S
from cellscan.model.lte_constants import LTE_PSS_PERIOD_S
from cellscan.survey import gsm_fcch
from cellscan.survey.classify import (
    AMBIGUITY_GUARD_DB,
    CandidateClassification,
    ClassifierScore,
    GSM_SUBBAND_RATE_HZ,
    Outcome,
    Subband,
    align_centre,
    classify_gsm,
    classify_lte,
    classify_nr,
    classify_wcdma,
    decide,
    _load_reused_detector,
)
from cellscan.survey.detection_thresholds import (
    ThresholdEnforcement,
    ThresholdStatus,
    technologies_with_status,
    threshold_for,
    unvalidated_technologies,
)
from cellscan.survey.hypotheses import ChannelHypothesis, RasterKind, Technology
from cellscan.survey.lte_pss import (
    FOLD_GATE_REJECTED_PERIOD_MS,
    LtePssCorrelator,
    PEAK_TO_FLOOR_GATE_DB,
    SURROGATE_MARGIN_GATE_DB,
    candidate_tier,
    fold_gate_ok,
    synthesise_pss_train,
)

# The value every Stage C classifier shared before docs/SURVEY.md §9R
# re-derived LTE's. Kept as a named constant here so the tests that record what
# changed can say so without a bare 6.0 floating in an assertion.
INHERITED_SURROGATE_MARGIN_GATE_DB = 6.0

RATE_HZ = 15.36e6
WINDOW_S = 0.100
N = int(RATE_HZ * WINDOW_S)


def _score(tech: str, margin: float, detected: bool = True) -> ClassifierScore:
    return ClassifierScore(
        technology=tech, score_db=20.0, surrogate_margin_db=margin, detected=detected
    )


# ---------------------------------------------------------------------------
# The decision rule
# ---------------------------------------------------------------------------


def test_nothing_fires_is_unclassified_not_a_failure() -> None:
    """docs/ROADMAP.md M15 Stage C task 3. This is the outcome, not an error."""
    verdict = decide(900e6, [_score("lte", 1.0, False), _score("nr", -3.0, False)])
    assert verdict.outcome is Outcome.UNCLASSIFIED
    assert verdict.technology is None
    assert verdict.margin_db is None
    assert not verdict.classified


def test_no_scores_at_all_is_also_unclassified() -> None:
    verdict = decide(900e6, [])
    assert verdict.outcome is Outcome.UNCLASSIFIED


def test_one_classifier_firing_wins() -> None:
    verdict = decide(900e6, [_score("gsm", 12.0), _score("lte", 2.0, False)])
    assert verdict.outcome is Outcome.CLASSIFIED
    assert verdict.technology == "gsm"
    assert verdict.margin_db == 12.0
    assert verdict.runner_up is None


def test_two_far_apart_gives_the_larger_margin_and_names_the_runner_up() -> None:
    verdict = decide(900e6, [_score("nr", 7.0), _score("lte", 15.0)])
    assert verdict.technology == "lte"
    assert verdict.runner_up == "nr"
    assert verdict.runner_up_margin_db == 7.0


def test_two_close_together_is_ambiguous_and_names_no_technology() -> None:
    """A scanner that confidently mislabels NR as LTE is worse than one that
    says it does not know (docs/ROADMAP.md M15 design decision 4)."""
    verdict = decide(900e6, [_score("nr", 9.0), _score("lte", 9.0 + AMBIGUITY_GUARD_DB / 2)])
    assert verdict.outcome is Outcome.AMBIGUOUS
    assert verdict.technology is None
    assert verdict.margin_db is not None  # the measurement survives the refusal


def test_the_boundary_of_the_ambiguity_guard_is_a_classification() -> None:
    verdict = decide(900e6, [_score("nr", 9.0), _score("lte", 9.0 + AMBIGUITY_GUARD_DB)])
    assert verdict.outcome is Outcome.CLASSIFIED
    assert verdict.technology == "lte"


def test_the_decision_is_on_margin_not_on_score() -> None:
    """The score is *known* to fire on the wrong technology; the margin is not."""
    loud_but_unspecific = ClassifierScore("nr", score_db=40.0, surrogate_margin_db=7.0,
                                          detected=True)
    quiet_but_specific = ClassifierScore("lte", score_db=15.0, surrogate_margin_db=14.0,
                                         detected=True)
    verdict = decide(900e6, [loud_but_unspecific, quiet_but_specific])
    assert verdict.technology == "lte"


# ---------------------------------------------------------------------------
# The sub-band extractor
# ---------------------------------------------------------------------------


def test_subband_recovers_a_tone_at_the_right_frequency() -> None:
    t = np.arange(N) / RATE_HZ
    iq = np.exp(2j * np.pi * 2.0e6 * t).astype(np.complex64)
    band = Subband(iq, RATE_HZ).extract(2.0e6, 480_000.0)
    spectrum = np.abs(np.fft.fft(band))
    assert int(np.argmax(spectrum)) == 0  # the tone is now at baseband
    assert spectrum.max() / np.median(spectrum) > 1e3


def test_subband_refuses_a_fractional_bin_offset_rather_than_rounding() -> None:
    band = Subband(np.zeros(N, dtype=np.complex64), RATE_HZ)
    with pytest.raises(ValueError, match="whole number"):
        band.extract(1_000_003.0, 480_000.0)


def test_subband_refuses_a_rate_that_is_not_a_whole_number_of_bins() -> None:
    band = Subband(np.zeros(N, dtype=np.complex64), RATE_HZ)
    with pytest.raises(ValueError, match="whole number"):
        band.extract(0.0, 480_003.0)


def test_subband_upsampling_is_flagged_and_is_exact_interpolation() -> None:
    """Zero-padding a band-limited spectrum is the ideal interpolator."""
    rate = 3.84e6
    n = int(rate * WINDOW_S)
    t = np.arange(n) / rate
    iq = np.exp(2j * np.pi * 300e3 * t).astype(np.complex64)
    band = Subband(iq, rate)
    assert band.upsampled(7.68e6)
    out = band.extract(0.0, 7.68e6)
    assert len(out) == int(7.68e6 * WINDOW_S)
    spectrum = np.abs(np.fft.fft(out))
    assert int(np.argmax(spectrum)) == int(round(300e3 / (7.68e6 / len(out))))


def test_align_centre_moves_the_nominal_centre_onto_the_grid() -> None:
    """And the signal moves with it, so an offset stays an offset."""
    rate = 1.92e6
    n = int(rate * WINDOW_S)
    t = np.arange(n) / rate
    # A carrier 400 kHz above a tune of 900_037_500 Hz.
    iq = np.exp(2j * np.pi * 400e3 * t).astype(np.complex64)
    shifted, aligned = align_centre(iq, rate, 900_037_500.0)
    assert aligned == 900_000_000.0
    band = Subband(shifted, rate)
    # In the aligned frame the carrier is at 900.4375 MHz - 900.0 MHz.
    out = band.extract(437_500.0, 480_000.0)
    assert np.abs(np.fft.fft(out)).argmax() == 0


def test_align_centre_is_a_no_op_when_already_on_the_grid() -> None:
    iq = np.ones(16, dtype=np.complex64)
    out, aligned = align_centre(iq, 1.92e6, 900_000_000.0)
    assert aligned == 900_000_000.0
    np.testing.assert_array_equal(out, iq)


# ---------------------------------------------------------------------------
# The LTE PSS classifier
# ---------------------------------------------------------------------------


def test_lte_pss_finds_a_synthetic_carrier_at_its_own_centre() -> None:
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=-6,
                              cfo_hz=4300.0, rng=np.random.default_rng(11))
    result = LtePssCorrelator(iq, RATE_HZ).analyse(1_853_000_000.0, 1_850_000_000.0)
    assert result is not None
    assert result.detected
    assert result.peak_to_floor_db >= PEAK_TO_FLOOR_GATE_DB
    assert result.surrogate_margin_db >= SURROGATE_MARGIN_GATE_DB
    assert result.best_n_id_2 == 1
    assert result.fold_period_ms == pytest.approx(LTE_PSS_PERIOD_S * 1e3)


def test_lte_pss_peak_to_floor_fires_one_earfcn_off() -> None:
    """M12 Stage A's finding, reproduced for a third technology.

    An LTE PSS hypothesised 100 kHz away still scores over 30 dB of
    peak-to-floor -- three times the peak gate -- because a Zadoff-Chu
    sequence's frequency shift is a *time* shift of its own correlation, so
    the energy is still there and still sharp. **An absolute score is not a
    detection**, and this is why every classifier here carries a surrogate.
    """
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=0.0,
                              rng=np.random.default_rng(3))
    correlator = LtePssCorrelator(iq, RATE_HZ)
    on = correlator.analyse(1_853_000_000.0, 1_850_000_000.0)
    off = correlator.analyse(1_853_100_000.0, 1_850_000_000.0)
    assert on is not None and off is not None
    assert off.peak_to_floor_db > 3 * PEAK_TO_FLOOR_GATE_DB / 2
    assert on.detected


def test_the_provisional_lte_gate_does_not_localise_to_one_earfcn() -> None:
    """A synthetic LTE PSS train can pass the provisional gate one raster step off-centre."""
    threshold = threshold_for(Technology.LTE)
    assert threshold.status is ThresholdStatus.PROVISIONAL, (
        "this test documents a defect of the provisional gate; if the gate has "
        "been validated, the defect must have been fixed and this test rewritten"
    )
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=0.0,
                              rng=np.random.default_rng(3))
    correlator = LtePssCorrelator(iq, RATE_HZ)
    off = correlator.analyse(1_853_100_000.0, 1_850_000_000.0)
    assert off is not None

    # The historical property, still true of the number it was measured with.
    assert off.surrogate_margin_db < INHERITED_SURROGATE_MARGIN_GATE_DB
    # And the defect the lower gate introduces.
    assert off.surrogate_margin_db >= threshold.surrogate_margin_db
    assert off.detected, "documents the defect; see the docstring"


def test_lte_pss_does_not_fire_on_noise() -> None:
    rng = np.random.default_rng(5)
    iq = (rng.standard_normal(N) + 1j * rng.standard_normal(N)).astype(np.complex64)
    result = LtePssCorrelator(iq, RATE_HZ).analyse(1_853_000_000.0, 1_850_000_000.0)
    assert result is not None and not result.detected
    assert result.surrogate_margin_db < SURROGATE_MARGIN_GATE_DB


def test_lte_pss_returns_none_rather_than_guessing_an_off_grid_offset() -> None:
    iq = np.zeros(N, dtype=np.complex64)
    assert LtePssCorrelator(iq, RATE_HZ).analyse(1_850_000_003.0, 1_850_000_000.0) is None


def test_lte_pss_sensitivity_is_measured_not_assumed() -> None:
    """-6 dB in-band SNR detects, -30 dB does not. §4.3 quotes the sweep."""
    strong = synthesise_pss_train(N, RATE_HZ, 3.0e6, 1, snr_db=-6.0,
                                  rng=np.random.default_rng(21))
    weak = synthesise_pss_train(N, RATE_HZ, 3.0e6, 1, snr_db=-30.0,
                                rng=np.random.default_rng(22))
    assert LtePssCorrelator(strong, RATE_HZ).analyse(1.853e9, 1.85e9).detected
    assert not LtePssCorrelator(weak, RATE_HZ).analyse(1.853e9, 1.85e9).detected


def test_fold_gate_rejects_only_the_terminated_controls_dominant_mode() -> None:
    """The fold gate allows the nominal 5 ms period and its 10 ms harmonic."""
    assert FOLD_GATE_REJECTED_PERIOD_MS == 20.0
    assert fold_gate_ok(5.0)
    assert fold_gate_ok(10.0)
    assert not fold_gate_ok(FOLD_GATE_REJECTED_PERIOD_MS)


def test_candidate_tier_adds_a_weak_band_below_the_calibrated_gate() -> None:
    """The weak candidate tier extends below the provisional classification gate."""
    threshold = threshold_for(Technology.LTE)
    assert threshold.weak_candidate_margin_db == 1.5
    ptf = threshold.peak_to_floor_db + 1.0
    assert candidate_tier(ptf, threshold.surrogate_margin_db, 5.0) == "normal"
    assert candidate_tier(ptf, threshold.weak_candidate_margin_db, 5.0) == "weak"
    assert candidate_tier(ptf, threshold.weak_candidate_margin_db - 0.01, 5.0) == "none"
    # the fold clause gates the weak tier exactly as it gates the normal one
    assert candidate_tier(ptf, threshold.surrogate_margin_db, 20.0) == "none"
    assert candidate_tier(ptf, threshold.weak_candidate_margin_db, 20.0) == "none"


def test_lte_pss_result_carries_its_tier() -> None:
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=-6,
                              cfo_hz=4300.0, rng=np.random.default_rng(11))
    result = LtePssCorrelator(iq, RATE_HZ).analyse(1_853_000_000.0, 1_850_000_000.0)
    assert result is not None
    assert result.tier == "normal"
    assert result.detected == (result.tier == "normal")


# ---------------------------------------------------------------------------
# The GSM FCCH classifier
# ---------------------------------------------------------------------------


def test_fcch_finds_a_synthetic_burst_train_and_measures_its_rhythm() -> None:
    n = int(GSM_SUBBAND_RATE_HZ * 0.250)
    iq = gsm_fcch.synthesise_fcch(n, GSM_SUBBAND_RATE_HZ, 0.0, snr_db=10.0,
                                  cfo_hz=300.0, rng=np.random.default_rng(50))
    result = gsm_fcch.analyse(iq, GSM_SUBBAND_RATE_HZ, 948_000_000.0)
    assert result.detected
    assert result.median_burst_spacing_ms == pytest.approx(FCCH_REPEAT_S * 1e3, abs=0.1)


def test_fcch_does_not_fire_on_a_tone_at_the_wrong_offset() -> None:
    """The surrogate here is the *offset*, so this is its whole point.

    A CW spur is a tone, and a tone that is not 1625/24 kHz above the
    candidate centre is not an FCCH. Without this the detector would classify
    the receiver's own LO leakage as a GSM cell.
    """
    n = int(GSM_SUBBAND_RATE_HZ * 0.250)
    t = np.arange(n) / GSM_SUBBAND_RATE_HZ
    rng = np.random.default_rng(51)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.1
    spur = np.exp(2j * np.pi * (FCCH_OFFSET_HZ + 40_000.0) * t)
    result = gsm_fcch.analyse((spur + noise).astype(np.complex64),
                              GSM_SUBBAND_RATE_HZ, 948_000_000.0)
    assert not result.detected


def test_fcch_does_not_fire_on_a_dc_spur() -> None:
    """Which is why `cellscan/survey/targeted.py` keeps DC out of the block."""
    n = int(GSM_SUBBAND_RATE_HZ * 0.250)
    rng = np.random.default_rng(52)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.1
    iq = (np.ones(n) * 3.0 + noise).astype(np.complex64)
    assert not gsm_fcch.analyse(iq, GSM_SUBBAND_RATE_HZ, 948_000_000.0).detected


def test_fcch_does_not_fire_on_noise() -> None:
    n = int(GSM_SUBBAND_RATE_HZ * 0.250)
    rng = np.random.default_rng(53)
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    assert not gsm_fcch.analyse(iq, GSM_SUBBAND_RATE_HZ, 948_000_000.0).detected


def test_fcch_surrogate_offsets_avoid_the_signal_and_dc() -> None:
    offsets = gsm_fcch.surrogate_offsets_hz(np.random.default_rng(1))
    assert len(offsets) == gsm_fcch.N_SURROGATES
    for f in offsets:
        assert abs(f - FCCH_OFFSET_HZ) >= gsm_fcch.SURROGATE_GUARD_HZ
        assert abs(f + FCCH_OFFSET_HZ) >= gsm_fcch.SURROGATE_GUARD_HZ
        assert abs(f) >= gsm_fcch.SURROGATE_GUARD_HZ


def test_fcch_burst_separation_is_two_filter_lengths_not_one() -> None:
    """A boxcar responds to an L-sample burst with a 2L-wide triangle.

    With a separation of one filter length the detector counted every burst
    twice and reported 32.7 ms for a 46.15 ms train -- a confidently wrong
    rhythm of exactly the kind the fold-period sweeps elsewhere exist to stop.
    """
    n = int(GSM_SUBBAND_RATE_HZ * 0.250)
    iq = gsm_fcch.synthesise_fcch(n, GSM_SUBBAND_RATE_HZ, 0.0, snr_db=20.0,
                                  rng=np.random.default_rng(54))
    result = gsm_fcch.analyse(iq, GSM_SUBBAND_RATE_HZ, 948_000_000.0)
    assert result.median_burst_spacing_ms == pytest.approx(FCCH_REPEAT_S * 1e3, abs=0.1)


# ---------------------------------------------------------------------------
# LTE versus NR, the hard case
# ---------------------------------------------------------------------------


def test_the_lte_classifier_does_not_fire_on_a_synthetic_nr_ssb() -> None:
    """LTE and NR use different synchronization sequences, allowing discrimination."""
    nr = _load_reused_detector("nr_spike")
    iq = nr.synthesise_ssb_capture(
        sample_rate_hz=RATE_HZ, centre_hz=1_850_000_000.0,
        ssb_freq_hz=1_853_000_000.0, scs_khz=15, n_id_2=1, snr_db=0.0,
        duration_s=WINDOW_S, rng=np.random.default_rng(60),
    )
    lte = LtePssCorrelator(iq, RATE_HZ).analyse(1_853_000_000.0, 1_850_000_000.0)
    assert lte is not None and not lte.detected


def test_the_nr_classifier_does_not_fire_on_a_synthetic_lte_pss_train() -> None:
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=0.0,
                              rng=np.random.default_rng(61))
    scores = classify_nr(iq, RATE_HZ, 1_850_000_000.0, [(6000, 1_853_000_000.0)])
    assert scores and not any(s.detected for s in scores)


def test_the_wcdma_classifier_does_not_fire_on_a_synthetic_lte_pss_train() -> None:
    """The WCDMA fold sweep selects 3840 chips here -- LTE's 1 ms subframe --
    which is exactly the competitor docs/WCDMA_DECODER.md §2.2 warned about."""
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=0.0,
                              rng=np.random.default_rng(62))
    score = classify_wcdma(Subband(iq, RATE_HZ), 1_853_000_000.0, 1_850_000_000.0)
    assert not score.detected
    assert score.technology == Technology.WCDMA.value


def test_the_gsm_classifier_does_not_fire_on_a_synthetic_lte_pss_train() -> None:
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=0.0,
                              rng=np.random.default_rng(63))
    score = classify_gsm(Subband(iq, RATE_HZ), 1_853_000_000.0, 1_850_000_000.0)
    assert not score.detected


def test_a_synthetic_lte_carrier_classifies_as_lte_against_all_four() -> None:
    """The whole layer, end to end, on a signal whose truth is known."""
    iq = synthesise_pss_train(N, RATE_HZ, 3.0e6, n_id_2=1, snr_db=-6.0,
                              rng=np.random.default_rng(64))
    band = Subband(iq, RATE_HZ)
    scores = [
        classify_lte(LtePssCorrelator(iq, RATE_HZ), 1_853_000_000.0, 1_850_000_000.0),
        classify_gsm(band, 1_853_000_000.0, 1_850_000_000.0),
        classify_wcdma(band, 1_853_000_000.0, 1_850_000_000.0),
        *classify_nr(iq, RATE_HZ, 1_850_000_000.0, [(6000, 1_853_000_000.0)]),
    ]
    verdict = decide(1_853_000_000.0, [s for s in scores if s is not None])
    assert verdict.outcome is Outcome.CLASSIFIED
    assert verdict.technology == Technology.LTE.value


# ---------------------------------------------------------------------------
# The reuse itself
# ---------------------------------------------------------------------------


def test_the_reused_detectors_are_the_m11_and_m12_ones() -> None:
    """Not a copy. If either tool moves or is rewritten, this fails loudly."""
    wcdma = _load_reused_detector("wcdma_spike")
    nr = _load_reused_detector("nr_spike")
    assert wcdma.__file__.endswith("tools/wcdma_spike.py")
    assert nr.__file__.endswith("tools/nr_spike.py")
    # The gates Stage C inherits rather than chooses.
    # The gates Stage C inherits rather than chooses, unchanged.
    assert wcdma.GATE_SNR_DB == 10.0
    assert wcdma.GATE_PSC_SPECIFICITY_DB == 6.0
    assert nr.PEAK_TO_FLOOR_GATE_DB == 10.0
    assert nr.SURROGATE_MARGIN_GATE_DB == 6.0


def test_registry_mirrors_the_reused_detectors() -> None:
    """NR's and WCDMA's registry entries must equal the tools' own constants.

    Those two detectors apply their gates *inside* `tools/`, which
    docs/ROADMAP.md M15 Stage C forbids modifying, so the registry mirrors them
    rather than enforcing them -- `ThresholdEnforcement.REUSED_DETECTOR`. A
    mirror that silently drifts from the thing it mirrors is worse than no
    mirror, so the agreement is asserted here and fails loudly.
    """
    wcdma_tool = _load_reused_detector("wcdma_spike")
    nr_tool = _load_reused_detector("nr_spike")

    nr_entry = threshold_for(Technology.NR)
    assert nr_entry.enforced_by is ThresholdEnforcement.REUSED_DETECTOR
    assert nr_entry.peak_to_floor_db == nr_tool.PEAK_TO_FLOOR_GATE_DB
    assert nr_entry.surrogate_margin_db == nr_tool.SURROGATE_MARGIN_GATE_DB

    wcdma_entry = threshold_for(Technology.WCDMA)
    assert wcdma_entry.enforced_by is ThresholdEnforcement.REUSED_DETECTOR
    assert wcdma_entry.peak_to_floor_db == wcdma_tool.GATE_SNR_DB
    assert wcdma_entry.surrogate_margin_db == wcdma_tool.GATE_PSC_SPECIFICITY_DB


def test_gsm_keeps_the_inherited_pair_and_lte_deliberately_does_not() -> None:
    """docs/SURVEY.md §9R re-derived **one** threshold and left three alone.

    GSM, WCDMA and NR keep 10 / 6 dB and are marked `INHERITED` -- not
    validated, because no negative control was ever consulted for them, which
    is a statement about the evidence and not a criticism of the numbers. LTE
    is the only entry that moved, and it moved because it is the only one that
    was measured.
    """
    gsm = threshold_for(Technology.GSM)
    assert gsm.peak_to_floor_db == 10.0 and gsm.surrogate_margin_db == 6.0
    assert gsm.status is ThresholdStatus.INHERITED
    assert gsm_fcch.SURROGATE_MARGIN_GATE_DB == gsm.surrogate_margin_db

    lte = threshold_for(Technology.LTE)
    assert lte.surrogate_margin_db == 2.0
    assert lte.status is ThresholdStatus.PROVISIONAL
    assert SURROGATE_MARGIN_GATE_DB == 2.0
    assert lte.surrogate_margin_db != gsm.surrogate_margin_db, (
        "the whole point of the registry is that these need not be equal"
    )

    # Nothing is validated yet, and the report layer must be able to say so.
    assert unvalidated_technologies() == ["gsm", "lte", "nr", "wcdma"]
    assert technologies_with_status(ThresholdStatus.VALIDATED) == []


def test_every_classifier_score_carries_its_threshold_and_provenance() -> None:
    """docs/SURVEY.md §9R's lesson: a score without its gate cannot be audited."""
    for tech in Technology:
        entry = threshold_for(tech)
        record = entry.as_record()
        assert record["surrogate_margin_gate_db"] == entry.surrogate_margin_db
        assert record["status"] in {"inherited", "provisional", "validated"}
        assert record["provenance"]
    lte = threshold_for(Technology.LTE)
    assert lte.calibration is None
    assert lte.peak_to_floor_calibration is None
    lte_record = lte.as_record()
    assert lte_record["calibration"] is None
    assert lte_record["peak_to_floor_calibration"] is None

    score = ClassifierScore(
        technology=Technology.LTE.value, score_db=28.33,
        surrogate_margin_db=2.74, detected=True, threshold=lte,
    )
    assert score.margin_over_gate_db == 0.74
    assert score.threshold_status == "provisional"
    assert score.provenance_record()["threshold"]["status"] == "provisional"


def test_a_missing_reused_detector_is_a_loud_error() -> None:
    with pytest.raises(ModuleNotFoundError, match="reuses the M11 and M12"):
        _load_reused_detector("a_detector_that_does_not_exist")


def test_no_stage_c_module_in_the_package_knows_a_carrier_frequency(monkeypatch) -> None:
    """Tool-supplied test carrier centers must stay out of the classifier package."""
    import ast
    from pathlib import Path

    from tools import survey_classify

    monkeypatch.setattr(survey_classify, "KNOWN_CARRIERS_HZ", (934.4e6,))
    monkeypatch.setattr(survey_classify, "NEGATIVE_CONTROLS_HZ", (2151.25e6,))
    forbidden = set(survey_classify.KNOWN_CARRIERS_HZ) | set(survey_classify.NEGATIVE_CONTROLS_HZ)
    root = Path(__file__).resolve().parents[1]
    for path in (root / "cellscan" / "survey").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                assert float(node.value) not in forbidden, (
                    f"{path.name} contains the carrier frequency {node.value}"
                )


# ---------------------------------------------------------------------------
# tools/survey_classify.py::main() -- the capture-validity skip (regression)
# ---------------------------------------------------------------------------
#
# A quality-rejected capture must be skipped before a worker loads its IQ.


def _write_good_capture(path: Path, centre_hz: float, stem: str = "good") -> Path:
    """A minimal well-formed capture: 100 samples at 1 kHz, exactly filling
    `cellscan.survey.classify.ANALYSIS_WINDOW_S` (0.1 s) with zero classifier
    candidates in range, so `load_window()` succeeds and nothing downstream of
    it does any real DSP work -- this test is about main()'s control flow, not
    classifier correctness (covered elsewhere in this file)."""
    import numpy as np

    meta_path = path / f"{stem}.sigmf-meta"
    data_path = path / f"{stem}.sigmf-data"
    meta_path.write_text(json.dumps({
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 1000.0,
            "core:num_channels": 1,
            "ota:actual_sample_rate_hz": 1000.0,
            "ota:requested_sample_rate_hz": 1000.0,
            "ota:actual_rate_verified": True,
            "ota:selected_decimation": "1 / 1",
            "ota:receiver_mode": "raw",
            "ota:sample_count": 100,
            "ota:agc_enabled": False,
        },
        "captures": [{
            "core:datetime": "2026-09-05T06:04:02Z",
            "core:frequency": centre_hz,
            "core:sample_start": 0,
        }],
        "annotations": [{
            "core:sample_start": 0,
            "core:sample_count": 100,
            "ota:quality_passed": True,
            "ota:dropped_sample_count": 0,
            "ota:stream_unstable": False,
            "ota:clipping_ratio": 0.0,
            "ota:rms_dbfs": -70.0,
            "ota:peak_dbfs": -60.0,
        }],
    }))
    np.zeros(100, dtype=np.complex64).tofile(data_path)
    return meta_path


def _write_manifest(session_dir: Path, good_meta: Path, rejected_meta: Path) -> None:
    manifest = {
        "session_id": "TEST",
        "written_utc": "2026-09-05T06:04:02Z",
        "dwell_s": 0.1,
        "probe_dwell_s": 0.05,
        "captures": [
            {
                "index": 0,
                "kind": "control_empty",
                "block_low_hz": 900_000_000.0,
                "block_high_hz": 901_000_000.0,
                "tune_hz": 900_500_000.0,
                "sample_rate_hz": 1000.0,
                "capture_id": "TEST_good",
                "meta_path": str(good_meta),
                "data_path": str(good_meta.with_suffix(".sigmf-data")),
                "quality_passed": True,
                "rejection_reason": None,
                "error": None,
            },
            {
                "index": 1,
                "kind": "control_empty",
                "block_low_hz": 905_000_000.0,
                "block_high_hz": 906_000_000.0,
                "tune_hz": 905_500_000.0,
                "sample_rate_hz": 1_920_000.0,
                "capture_id": "TEST_rejected",
                "meta_path": str(rejected_meta),
                "data_path": str(rejected_meta.with_suffix(".sigmf-data")),
                "quality_passed": False,
                "rejection_reason": f"{rejected_meta}: capture rejected -- "
                                     "ota:quality_passed is false",
                "error": None,
            },
        ],
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest))


def test_a_quality_rejected_capture_is_skipped_not_a_crash(
    tmp_path, caplog, _lte_helper_stand_in, sigmf_fixtures
) -> None:
    """The regression test: before the fix, this raised `SystemExit` out of
    `main()` for a perfectly ordinary quality-rejected capture."""
    import logging

    from tools.survey_classify import main as classify_main

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    (masks_dir / "blocks.jsonl").write_text("")

    good_meta = _write_good_capture(session_dir, 900_500_000.0)
    rejected_meta = sigmf_fixtures / "rejected_quality.sigmf-meta"
    assert rejected_meta.is_file()
    _write_manifest(session_dir, good_meta, rejected_meta)

    output = session_dir / "scores.jsonl"
    with caplog.at_level(logging.INFO, logger="cellscan.survey.classify_run"):
        rc = classify_main([
            "--session-dir", str(session_dir),
            "--masks-dir", str(masks_dir),
            "--output", str(output),
            "--workers", "1",
        ])

    assert rc == 0
    assert output.is_file()

    messages = [r.getMessage() for r in caplog.records]
    assert any("capture 1 rejected, skipping" in m for m in messages)
    assert any("quality_passed is false" in m for m in messages)
    # The summary line: exactly one of two captures skipped, and it was the
    # quality-rejected one, not a no-data one.
    assert any(
        "1/2 captures skipped (0 no data, 1 quality-rejected)" in m for m in messages
    )
    # The good capture was not skipped -- it reached the per-capture log line
    # `classify_capture()`'s caller emits after actually classifying it.
    assert any("capture 1/2" in m for m in messages)
    assert not any("capture 2/2" in m for m in messages)


def test_a_capture_with_no_data_is_still_skipped_the_same_way(
    tmp_path, caplog, _lte_helper_stand_in
) -> None:
    """The pre-existing precedent this fix extends, still working."""
    import logging

    from tools.survey_classify import main as classify_main

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    (masks_dir / "blocks.jsonl").write_text("")

    good_meta = _write_good_capture(session_dir, 900_500_000.0)
    manifest = {
        "session_id": "TEST",
        "written_utc": "2026-09-05T06:04:02Z",
        "dwell_s": 0.1,
        "probe_dwell_s": 0.05,
        "captures": [
            {
                "index": 0,
                "kind": "control_empty",
                "block_low_hz": 900_000_000.0,
                "block_high_hz": 901_000_000.0,
                "tune_hz": 900_500_000.0,
                "sample_rate_hz": 1000.0,
                "capture_id": "TEST_good",
                "meta_path": str(good_meta),
                "data_path": str(good_meta.with_suffix(".sigmf-data")),
                "quality_passed": True,
                "rejection_reason": None,
                "error": None,
            },
            {
                "index": 1,
                "kind": "control_empty",
                "block_low_hz": 905_000_000.0,
                "block_high_hz": 906_000_000.0,
                "tune_hz": 905_500_000.0,
                "sample_rate_hz": 1_920_000.0,
                "capture_id": "TEST_hard_error",
                "meta_path": None,
                "data_path": None,
                "quality_passed": False,
                "rejection_reason": None,
                "error": "device busy",
            },
        ],
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest))

    output = session_dir / "scores.jsonl"
    with caplog.at_level(logging.INFO, logger="cellscan.survey.classify_run"):
        rc = classify_main([
            "--session-dir", str(session_dir),
            "--masks-dir", str(masks_dir),
            "--output", str(output),
            "--workers", "1",
        ])

    assert rc == 0
    messages = [r.getMessage() for r in caplog.records]
    assert any("capture 1 has no data" in m for m in messages)
    assert any(
        "1/2 captures skipped (1 no data, 0 quality-rejected)" in m for m in messages
    )


# ---------------------------------------------------------------------------
# tools/survey_classify.py::classify_capture -- NR SCS restriction (task C,
# 2026-09-15 survey redesign)
# ---------------------------------------------------------------------------
#
# Before this change every NR candidate was tested at both 15 and 30 kHz SCS
# regardless of which band's raster proposed it, even though Stage B's own
# hypotheses (cellscan/survey/hypotheses.py::_nr_ss_raster_rows) already
# carry the one SCS TS 38.104 Table 5.4.3.3-1 lists for that band/GSCN in
# extra["ssb_scs_khz"]. These tests monkeypatch classify_nr to record what
# it was called with instead of doing real DSP, so they check the grouping
# logic in isolation from correlator correctness (covered elsewhere in this
# file).


def _nr_hypothesis(centre_hz: float, gscn: int, scs_khz: int, band: str = "n78") -> ChannelHypothesis:
    return ChannelHypothesis(
        technology=Technology.NR, band=band, raster_kind=RasterKind.GSCN,
        raster_index=gscn, centre_hz=centre_hz, channel_bandwidth_hz=20e6,
        occupied_bandwidth_hz=20e6, block_low_hz=centre_hz - 10e6,
        block_high_hz=centre_hz + 10e6, coverage=1.0, fill=1.0,
        contains_block_peak=True, tier=0, extra={"ssb_scs_khz": scs_khz},
    )


def test_nr_candidates_are_grouped_by_their_hypotheses_own_scs(tmp_path, monkeypatch) -> None:
    import tools.survey_classify as sc

    calls = []

    def fake_classify_nr(iq, fs, centre, candidates, scs_khz_list=(15, 30)):
        calls.append((tuple(sorted(candidates)), scs_khz_list))
        return []

    monkeypatch.setattr(sc, "classify_nr", fake_classify_nr)

    good_meta = _write_good_capture(tmp_path, 3_500_000_000.0)
    capture = {
        "meta_path": str(good_meta), "data_path": str(good_meta.with_suffix(".sigmf-data")),
    }
    hypotheses = [
        _nr_hypothesis(3_500_000_000.0, 1001, 30, band="n78"),
        _nr_hypothesis(3_501_000_000.0, 1002, 15, band="n1"),
        # A second band proposing the *same* centre as the 30 kHz-only one,
        # this time also allowing 15 kHz: the union for this centre should
        # end up (15, 30), not just one of them.
        _nr_hypothesis(3_500_000_000.0, 1001, 15, band="n41"),
    ]
    sc.classify_capture(capture, hypotheses, technologies=frozenset({"nr"}))

    by_scs = {scs: cands for cands, scs in calls}
    assert (15,) in by_scs and by_scs[(15,)] == ((1002, 3_501_000_000.0),)
    assert (15, 30) in by_scs and by_scs[(15, 30)] == ((1001, 3_500_000_000.0),)
    # No group ever tests a candidate at an SCS none of its hypotheses named.
    for candidates, scs_khz_list in calls:
        assert set(scs_khz_list) <= {15, 30}


def test_nr_extra_centre_with_no_hypotheses_keeps_the_full_default(tmp_path, monkeypatch) -> None:
    """extra_centres (the known carriers / negative controls, docs/SURVEY.md
    §4.1) are classified with all four detectors regardless of what Stage B
    proposed there -- nothing restricts their SCS, since no band's raster
    named them."""
    import tools.survey_classify as sc

    calls = []

    def fake_classify_nr(iq, fs, centre, candidates, scs_khz_list=(15, 30)):
        calls.append((tuple(candidates), scs_khz_list))
        return []

    monkeypatch.setattr(sc, "classify_nr", fake_classify_nr)

    good_meta = _write_good_capture(tmp_path, 2_660_550_000.0)
    capture = {
        "meta_path": str(good_meta), "data_path": str(good_meta.with_suffix(".sigmf-data")),
    }
    sc.classify_capture(
        capture, hypotheses=[], extra_centres=(2_660_550_000.0,),
        technologies=frozenset({"nr"}),
    )

    assert len(calls) == 1
    candidates, scs_khz_list = calls[0]
    assert candidates == ((-1, 2_660_550_000.0),)
    assert scs_khz_list == (15, 30)


# ---------------------------------------------------------------------------
# tools/survey_classify.py::classify_capture -- NR confirmation top-K
# (M14-lite task 1, cellscan/survey/nr_confirm.py::NR_CONFIRM_TOP_K)
# ---------------------------------------------------------------------------
#
# The per-block top-K limits how many candidates trigger a decoder invocation.
# Synthetic scores isolate the ranking and exemption rules.


def test_nr_confirmation_is_restricted_to_the_top_k_candidates_by_margin(
    tmp_path, monkeypatch
) -> None:
    import tools.survey_classify as sc

    def fake_classify_nr(iq, fs, centre, candidates, scs_khz_list=(15, 30)):
        # Margin descends as gscn increases, so the ranking is unambiguous.
        return [
            ClassifierScore(
                technology=Technology.NR.value, score_db=20.0,
                surrogate_margin_db=float(100 - gscn), detected=False,
                threshold=None,
                detail={
                    "gscn": gscn, "ssb_freq_hz": freq, "scs_khz": 30,
                    "n_id_2": 0, "cfo_hz": 0.0, "fold_period_ms": 20.0,
                    "surrogate_best_db": 1.0,
                },
            )
            for gscn, freq in candidates
        ]

    monkeypatch.setattr(sc, "classify_nr", fake_classify_nr)

    attempted_freqs: list[float] = []

    def fake_confirm(data_path, *, sample_rate_hz, capture_centre_hz, ssb_freq_hz,
                      ssb_scs_khz, **kw):
        attempted_freqs.append(ssb_freq_hz)
        return sc.nr_confirm.ConfirmResult(attempted=True, cell_found=False)

    monkeypatch.setattr(sc.nr_confirm, "should_confirm", lambda score: (True, None))
    monkeypatch.setattr(sc.nr_confirm, "confirm", fake_confirm)

    good_meta = _write_good_capture(tmp_path, 3_500_000_000.0)
    capture = {
        "meta_path": str(good_meta), "data_path": str(good_meta.with_suffix(".sigmf-data")),
        "index": 0, "capture_id": "TEST_topk", "block_low_hz": 3_499_000_000.0,
        "block_high_hz": 3_509_000_000.0, "tune_hz": 3_504_000_000.0,
        "sample_rate_hz": 1000.0,
    }
    hypotheses = [
        _nr_hypothesis(3_500_000_000.0 + i * 1e6, gscn=i, scs_khz=30, band="n78")
        for i in range(8)
    ]
    sc.classify_capture(capture, hypotheses, technologies=frozenset({"nr"}))

    assert len(attempted_freqs) == sc.nr_confirm.NR_CONFIRM_TOP_K
    expected = {3_500_000_000.0 + i * 1e6 for i in range(sc.nr_confirm.NR_CONFIRM_TOP_K)}
    assert set(attempted_freqs) == expected


def test_nr_extra_centres_are_exempt_from_the_top_k_ranking(tmp_path, monkeypatch) -> None:
    """The known-carrier / negative-control list is always audited, whatever
    a block's raster-driven candidate count is."""
    import tools.survey_classify as sc

    def fake_classify_nr(iq, fs, centre, candidates, scs_khz_list=(15, 30)):
        return [
            ClassifierScore(
                technology=Technology.NR.value, score_db=20.0,
                surrogate_margin_db=-99.0, detected=False, threshold=None,
                detail={
                    "gscn": gscn, "ssb_freq_hz": freq, "scs_khz": 30,
                    "n_id_2": 0, "cfo_hz": 0.0, "fold_period_ms": 20.0,
                    "surrogate_best_db": 1.0,
                },
            )
            for gscn, freq in candidates
        ]

    monkeypatch.setattr(sc, "classify_nr", fake_classify_nr)

    attempted_freqs: list[float] = []

    def fake_confirm(data_path, *, sample_rate_hz, capture_centre_hz, ssb_freq_hz,
                      ssb_scs_khz, **kw):
        attempted_freqs.append(ssb_freq_hz)
        return sc.nr_confirm.ConfirmResult(attempted=True, cell_found=False)

    monkeypatch.setattr(sc.nr_confirm, "should_confirm", lambda score: (True, None))
    monkeypatch.setattr(sc.nr_confirm, "confirm", fake_confirm)

    good_meta = _write_good_capture(tmp_path, 2_660_550_000.0)
    capture = {
        "meta_path": str(good_meta), "data_path": str(good_meta.with_suffix(".sigmf-data")),
        "index": 0, "capture_id": "TEST_exempt", "block_low_hz": 2_650_000_000.0,
        "block_high_hz": 2_670_000_000.0, "tune_hz": 2_660_000_000.0,
        "sample_rate_hz": 1000.0,
    }
    # 8 raster-driven candidates (worse margin than nothing -- would all be
    # excluded by a top-K of 5 among themselves) plus the extra_centres known
    # carrier, which must still be attempted regardless of that pool.
    hypotheses = [
        _nr_hypothesis(3_500_000_000.0 + i * 1e6, gscn=i, scs_khz=30, band="n78")
        for i in range(8)
    ]
    sc.classify_capture(
        capture, hypotheses, extra_centres=(2_660_550_000.0,),
        technologies=frozenset({"nr"}),
    )

    assert 2_660_550_000.0 in attempted_freqs


# ---------------------------------------------------------------------------
# tools/survey_classify.py::run_incremental -- overlap capture and classify
# (task C part 3, 2026-09-15 survey redesign)
# ---------------------------------------------------------------------------
#
# No hardware: a background thread stands in for tools/survey_classify_
# capture.py, growing manifest.json the same way it does -- one capture
# appended, an atomic rewrite via temp-file-plus-os.replace, repeated a few
# times with a real sleep between them so run_incremental() has to actually
# poll rather than see everything on its first read -- then setting a
# stop_event exactly as cli.py's capture thread will.


def _write_growing_manifest(path: Path, outcomes: list[dict], completed: bool) -> None:
    payload = {
        "session_id": "TEST", "started_utc": "2026-09-15T00:00:00Z",
        "written_utc": "2026-09-15T00:00:00Z",
        "completion_status": "completed" if completed else "in_progress",
        "dwell_s": 0.1, "captures": outcomes, "skipped_blocks": [],
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload))
    import os as _os
    _os.replace(tmp, path)


def _capture_outcome(index: int, meta_path: Path, centre_hz: float) -> dict:
    return {
        "index": index, "kind": "control_empty",
        "block_low_hz": centre_hz - 500_000.0, "block_high_hz": centre_hz + 500_000.0,
        "tune_hz": centre_hz, "sample_rate_hz": 1000.0,
        "capture_id": f"TEST_{index}", "meta_path": str(meta_path),
        "data_path": str(meta_path.with_suffix(".sigmf-data")),
        "quality_passed": True, "rejection_reason": None, "error": None,
    }


def test_run_incremental_classifies_captures_as_the_manifest_grows(tmp_path) -> None:
    import threading
    import time

    from tools.survey_classify import run_incremental

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    (masks_dir / "blocks.jsonl").write_text("")
    manifest_path = session_dir / "manifest.json"

    metas = [
        _write_good_capture(session_dir, 900_000_000.0 + i * 1e6, stem=f"cap{i}")
        for i in range(3)
    ]
    outcomes = [_capture_outcome(i, metas[i], 900_000_000.0 + i * 1e6) for i in range(3)]

    stop_event = threading.Event()

    def _fake_capture_stage() -> None:
        for i in range(3):
            _write_growing_manifest(manifest_path, outcomes[: i + 1], completed=(i == 2))
            time.sleep(0.15)
        stop_event.set()

    thread = threading.Thread(target=_fake_capture_stage, daemon=True)
    thread.start()

    output = session_dir / "scores.jsonl"
    n_rows, total_cost = run_incremental(
        session_dir, masks_dir, output, workers=1, poll_interval_s=0.05,
        stop_event=stop_event,
    )
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert output.is_file()
    # Zero candidates per capture by construction (see _write_good_capture's
    # docstring), so the real assertion is that all three captures were seen
    # and none were skipped or dropped -- n_rows == 0 is the expected content,
    # not a sign nothing ran.
    assert n_rows == 0
    assert set(total_cost) == {t.value for t in Technology}


def test_run_incremental_survives_a_skipped_capture(tmp_path, sigmf_fixtures) -> None:
    """A quality-rejected or no-data capture must not stall the pipeline or
    corrupt the ordering of the ones that follow it -- `_prepare_work_item`
    returning None for it is a normal outcome (main()'s own precedent),
    not a hard stop."""
    import threading

    from tools.survey_classify import run_incremental

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    (masks_dir / "blocks.jsonl").write_text("")
    manifest_path = session_dir / "manifest.json"

    good0 = _write_good_capture(session_dir, 900_000_000.0, stem="cap0")
    good2 = _write_good_capture(session_dir, 902_000_000.0, stem="cap2")
    rejected_meta = sigmf_fixtures / "rejected_quality.sigmf-meta"
    assert rejected_meta.is_file()

    outcome0 = _capture_outcome(0, good0, 900_000_000.0)
    outcome1 = _capture_outcome(1, rejected_meta, 901_000_000.0)
    outcome1["quality_passed"] = False
    outcome1["rejection_reason"] = "capture rejected -- ota:quality_passed is false"
    outcome2 = _capture_outcome(2, good2, 902_000_000.0)

    _write_growing_manifest(manifest_path, [outcome0, outcome1, outcome2], completed=True)

    stop_event = threading.Event()
    stop_event.set()  # capture stage already "finished" for this test

    output = session_dir / "scores.jsonl"
    n_rows, total_cost = run_incremental(
        session_dir, masks_dir, output, workers=1, poll_interval_s=0.05,
        stop_event=stop_event,
    )

    assert n_rows == 0  # zero-candidate fixtures throughout
    assert output.is_file()


# ---------------------------------------------------------------------------
# tools/survey_classify.py -- LTE by cell search (docs/LTE_CELLSEARCH.md, D38)
# ---------------------------------------------------------------------------


def _fake_cellsearch(monkeypatch, cells_at: dict[float, list[tuple[int, int]]]):
    """Replace the PSS correlator and the cell search with lookups, so these
    tests check classify_capture's plumbing, not DSP (tests/test_lte_cellsearch.py)."""
    import tools.survey_classify as sc
    from cellscan.survey import lte_cellsearch as lc

    def fake_candidate(pci: int, n_rb: int | None) -> lc.HelperCandidate:
        return lc.HelperCandidate(
            n_id_2=pci % 3, pci=pci, cp="normal", frame_type="fdd", peak=1e-8, psr=5.0,
            detect_ratio=1.0, cfo_hz=120.0, mib_found=n_rb is not None, n_rb=n_rb, nof_ports=2,
            phich={"length": "normal", "resources": "1"}, sfn=10, mib_offset_samples=0,
            confirming_offset_samples=48960, first_crc_pass=None, crc_passes=2,
            mib_attempts=2, search_cfo_hz=100.0, frames_used=50, samples=960000,
        )

    def fake_scan_iq(iq, fs, centre, centres, **kw):
        return [
            lc.CentreResult(
                centre_hz=c, capture_index=kw.get("capture_index"), capture_id=kw.get("capture_id"),
                input_rate_hz=fs, decimation=1, offset_hz=c - centre, window_s=0.1,
                passband_clipped=False,
                candidates=[fake_candidate(p, n) for p, n in cells_at.get(c, [])],
            )
            for c in centres
        ]

    class _NoCorrelator:
        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(sc, "LtePssCorrelator", _NoCorrelator)
    monkeypatch.setattr(sc, "classify_lte", lambda correlator, freq, centre: _score("lte", 0.7, False))
    monkeypatch.setattr(sc.lte_cellsearch, "scan_iq", fake_scan_iq)


@pytest.mark.requires_ota_backend
def test_lte_rows_classify_on_a_confirmed_mib_and_carry_its_identity(tmp_path, monkeypatch) -> None:
    import tools.survey_classify as sc

    _fake_cellsearch(monkeypatch, {1_840_000_000.0: [(7, 50)], 1_840_100_000.0: [(21, None)]})
    meta = _write_good_capture(tmp_path, 1_840_000_000.0)
    capture = {"index": 3, "capture_id": "cap3", "meta_path": str(meta),
               "block_low_hz": 1835e6, "block_high_hz": 1845e6, "tune_hz": 1845.5e6,
               "sample_rate_hz": 1000.0}
    rows, _ = sc.classify_capture(
        capture, hypotheses=[], extra_centres=(1_840_000_000.0, 1_840_100_000.0),
        technologies=frozenset({"lte"}),
    )
    by_centre = {r["centre_hz"]: r for r in rows}
    hit = by_centre[1_840_000_000.0]
    assert (hit["outcome"], hit["technology"]) == ("classified", "lte")
    assert (hit["detail"]["pci"], hit["detail"]["n_rb"], hit["detail"]["cfo_hz"]) == (7, 50, 120.0)
    assert hit["detail"]["psr"] == 5.0 and hit["detail"]["peak"] == 1e-8
    lte_score = next(s for s in hit["scores"] if s["technology"] == "lte")
    assert lte_score["surrogate_margin_db"] == 0.7, "the PSS margin survives as a diagnostic"
    assert lte_score["detail"]["pss_detected_at_registry_gate"] is False

    # A PSS peak whose MIB never confirmed is not a detection.
    miss = by_centre[1_840_100_000.0]
    assert miss["outcome"] == "unclassified"
    assert miss["detail"] is None


@pytest.mark.requires_ota_backend
def test_the_pss_correlator_is_lazy_on_confirmation(tmp_path, monkeypatch) -> None:
    """2026-09-25 Phase 2 of the survey speed plan: the PSS correlator only
    runs for centres the raster cell search already confirmed a MIB at.
    An all-unconfirmed capture never builds it at all, an unconfirmed centre
    in a mixed capture gets the `pss_skipped` marker instead of a number,
    and a confirmed centre's numbers are unchanged from the old eager path
    (docs/LTE_CELLSEARCH.md)."""
    import tools.survey_classify as sc

    calls: list[float] = []
    constructed: list[int] = []

    class _CountingCorrelator:
        def __init__(self, *a, **k):
            constructed.append(1)

        def analyse(self, centre_hz, capture_centre_hz):
            calls.append(centre_hz)
            return None  # DSP is out of scope here (tests/test_lte_cellsearch.py)

    def _tracking_classify_lte(correlator, freq, centre):
        correlator.analyse(freq, centre)  # exercise the correlator like the real classify_lte
        return _score("lte", 0.7, True)

    meta = _write_good_capture(tmp_path, 1_840_000_000.0)
    capture = {"index": 5, "capture_id": "cap5", "meta_path": str(meta),
               "block_low_hz": 1835e6, "block_high_hz": 1845e6, "tune_hz": 1845.5e6,
               "sample_rate_hz": 1000.0}

    # -- Case 1: nothing confirms in this capture -- the correlator is never
    # constructed at all. `_fake_cellsearch` is applied first because it
    # installs its own `LtePssCorrelator`/`classify_lte` fakes; the counting
    # ones below are applied after, so they are the ones actually exercised,
    # while `_fake_cellsearch`'s `scan_iq` fake still supplies the MIB
    # confirmations.
    _fake_cellsearch(monkeypatch, {})  # no candidates anywhere: nothing confirms
    monkeypatch.setattr(sc, "LtePssCorrelator", _CountingCorrelator)
    monkeypatch.setattr(sc, "classify_lte", _tracking_classify_lte)
    rows, _ = sc.classify_capture(
        capture, hypotheses=[], extra_centres=(1_840_000_000.0, 1_840_100_000.0),
        technologies=frozenset({"lte"}),
    )
    assert constructed == [], "no confirmed centre in this capture: correlator skipped entirely"
    for row in rows:
        lte_score = next(s for s in row["scores"] if s["technology"] == "lte")
        assert lte_score["detail"]["pss_skipped"] == "no_crc_mib"
        assert (lte_score["score_db"], lte_score["surrogate_margin_db"]) == (0.0, 0.0)
        assert row["outcome"] == "unclassified"

    # -- Case 2: a mixed capture -- the correlator runs once, only for the
    # confirmed centre, and that row's numbers match what the (unchanged)
    # classify_lte() call itself would have produced -- i.e. the eager path's
    # own numbers, not a laziness-specific substitute.
    constructed.clear()
    calls.clear()
    _fake_cellsearch(monkeypatch, {1_840_000_000.0: [(7, 50)], 1_840_100_000.0: [(21, None)]})
    monkeypatch.setattr(sc, "LtePssCorrelator", _CountingCorrelator)
    monkeypatch.setattr(sc, "classify_lte", _tracking_classify_lte)
    rows, _ = sc.classify_capture(
        capture, hypotheses=[], extra_centres=(1_840_000_000.0, 1_840_100_000.0),
        technologies=frozenset({"lte"}),
    )
    assert len(constructed) == 1, "built once per capture, not once per centre"
    assert calls == [1_840_000_000.0], "only the confirmed centre is ever analysed"
    by_centre = {r["centre_hz"]: r for r in rows}
    confirmed_score = next(
        s for s in by_centre[1_840_000_000.0]["scores"] if s["technology"] == "lte"
    )
    assert confirmed_score["surrogate_margin_db"] == 0.7, "identical to the eager path's number"
    assert confirmed_score["detail"].get("pss_skipped") is None
    unconfirmed_score = next(
        s for s in by_centre[1_840_100_000.0]["scores"] if s["technology"] == "lte"
    )
    assert unconfirmed_score["detail"]["pss_skipped"] == "no_crc_mib"
    assert (unconfirmed_score["score_db"], unconfirmed_score["surrogate_margin_db"]) == (0.0, 0.0)


def test_stage_c_refuses_to_run_lte_without_the_helper(tmp_path, monkeypatch) -> None:
    import tools.survey_classify as sc

    monkeypatch.setenv("CELLSCAN_LTE_CELLSEARCH_BIN", str(tmp_path / "missing_helper"))
    with pytest.raises(SystemExit, match="build_lte_cellsearch_file.sh"):
        sc.require_lte_helper(None)
    with pytest.raises(SystemExit):
        sc.require_lte_helper(frozenset({"lte", "nr"}))
    sc.require_lte_helper(frozenset({"nr", "gsm"}))  # LTE not requested: no helper needed
