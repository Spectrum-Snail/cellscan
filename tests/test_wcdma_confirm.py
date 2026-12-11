# SPDX-License-Identifier: AGPL-3.0-or-later
"""M17 task 3: the WCDMA confirmation pass (`cellscan/survey/wcdma_confirm.py`).

No hardware. The confirmer's DSP is entirely `WcdmaPlugin`'s and is covered by
`tests/test_wcdma_*`; what is tested here is the decision layer around it --
which candidates get confirmed, what a confirmed row reports, and the two
things the module deliberately refuses to claim.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.survey import wcdma_confirm as wc
from cellscan.survey.classify import (
    WCDMA_SUBBAND_RATE_HZ,
    WCDMA_WINDOW_S,
    ClassifierScore,
    classify_wcdma_confirmed,
    decide,
)
from cellscan.survey.hypotheses import Technology


def _score(*, detected: bool, score_db: float, margin_db: float) -> ClassifierScore:
    return ClassifierScore(
        technology=Technology.WCDMA.value,
        score_db=score_db,
        surrogate_margin_db=margin_db,
        detected=detected,
        threshold=None,
        detail={"longest_consecutive_slot_run": 14, "measured_period_chips": 2560},
    )


# --- should_confirm -------------------------------------------------------


def test_a_row_that_fired_is_always_confirmed():
    ok, why = wc.should_confirm(_score(detected=True, score_db=10.9, margin_db=8.5))
    assert ok and why is None


def test_a_near_miss_within_the_slack_is_confirmed():
    """A synthetic score falls short on the consecutive-slot clause and meets both dB gates."""
    ok, why = wc.should_confirm(_score(detected=False, score_db=11.0, margin_db=7.0))
    assert ok and why is None


def test_a_row_just_under_both_db_gates_is_still_confirmed():
    ok, _ = wc.should_confirm(_score(detected=False, score_db=7.5, margin_db=3.5))
    assert ok


def test_a_row_far_below_the_peak_gate_is_not_confirmed():
    ok, why = wc.should_confirm(_score(detected=False, score_db=1.8, margin_db=-0.4))
    assert not ok
    assert "peak-to-floor" in why


def test_a_loud_row_with_no_psc_specificity_is_not_confirmed():
    """Peak-to-floor fires on the wrong technology -- M12 Stage A's whole
    finding. A loud carrier with no surrogate margin must not buy a
    confirmation pass on loudness alone."""
    ok, why = wc.should_confirm(_score(detected=False, score_db=20.0, margin_db=0.1))
    assert not ok
    assert "surrogate margin" in why


def test_no_score_is_not_confirmed():
    ok, why = wc.should_confirm(None)
    assert not ok and "no wcdma score" in why


def test_the_slack_is_read_off_the_reused_detector_not_restated():
    """docs/SURVEY.md §9R: a gate restated in a second place drifts from the
    one that is enforced. These must be the same numbers."""
    from cellscan.survey.classify import _load_reused_detector

    spike = _load_reused_detector("wcdma_spike")
    just_under = spike.GATE_PSC_SPECIFICITY_DB - wc.CONFIRM_SLACK_DB + 0.01
    just_over = spike.GATE_PSC_SPECIFICITY_DB - wc.CONFIRM_SLACK_DB - 0.01
    assert wc.should_confirm(_score(detected=False, score_db=99.0, margin_db=just_under))[0]
    assert not wc.should_confirm(_score(detected=False, score_db=99.0, margin_db=just_over))[0]


# --- confirm() ------------------------------------------------------------


def test_a_window_shorter_than_the_decoders_own_is_refused_not_guessed():
    """CLAUDE.md rule 8: too little data is said out loud, not papered over
    by handing the plugin a short array."""
    short = np.zeros(int(WCDMA_SUBBAND_RATE_HZ * 0.100), dtype=np.complex64)
    result = wc.confirm(short, WCDMA_SUBBAND_RATE_HZ)
    assert result.attempted is False
    assert result.cell_found is False
    assert "needs 21" in result.skip_reason


def test_the_chosen_stage_c_window_is_long_enough_for_the_confirmer():
    """The reason WCDMA_WINDOW_S is 250 ms and not ANALYSIS_WINDOW_S."""
    assert WCDMA_WINDOW_S * 1000 >= wc._CONFIRM_MIN_FRAMES * 10


def test_a_non_integer_chip_rate_is_refused():
    result = wc.confirm(np.zeros(1000, dtype=np.complex64), 5_000_000.0)
    assert result.attempted is False
    assert "chip rate" in result.skip_reason


def test_noise_confirms_nothing():
    rng = np.random.default_rng(20260916)
    n = int(WCDMA_SUBBAND_RATE_HZ * WCDMA_WINDOW_S)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    result = wc.confirm(noise, WCDMA_SUBBAND_RATE_HZ)
    assert result.attempted is True
    assert result.cell_found is False
    assert result.cells == []


# --- the row it produces --------------------------------------------------


def test_the_verdict_is_the_confirmers_and_the_score_is_still_the_correlators():
    score = _score(detected=True, score_db=12.44, margin_db=10.01)
    result = wc.ConfirmResult(attempted=True, cell_found=False)
    row = classify_wcdma_confirmed(score, result)

    assert row.detected is False                      # the decoder's answer
    assert row.score_db == 12.44                      # the correlator's, kept
    assert row.surrogate_margin_db == 10.01
    assert row.detail["psc_detected_at_registry_gate"] is True
    assert row.threshold is None


def test_every_cell_on_the_carrier_is_recorded_never_the_strongest():
    """CLAUDE.md rule 11 / docs/WCDMA_DECODER.md §5.5."""
    cells = [
        wc.ConfirmedCell(238, 29, 11.2, 300, "stage_b", "stage_b"),
        wc.ConfirmedCell(103, 12, 8.4, 300, "stage_b", "stage_b"),
    ]
    record = wc.ConfirmResult(attempted=True, cell_found=True, cells=cells).as_record()
    assert record["primary_scrambling_codes"] == [238, 103]
    assert record["n_cells"] == 2


def test_a_stage_c_recovered_cell_says_its_group_was_derived_not_measured():
    derived = wc.ConfirmedCell(284, 35, 9.0, None, "stage_c_recovered",
                               "derived_from_scrambling_code")
    measured = wc.ConfirmedCell(139, 17, 9.0, 300, "stage_b", "stage_b")
    assert derived.independently_corroborated is False
    assert measured.independently_corroborated is True


def test_a_confirmed_wcdma_row_is_never_marked_crc_verified():
    """A CPICH/SSCH agreement is two code families agreeing, not a checksum.
    Claiming crc_verified would let it short-circuit `decide()` past every
    other classifier's margin -- CLAUDE.md rule 8's fabricated default."""
    score = _score(detected=True, score_db=12.0, margin_db=9.0)
    result = wc.ConfirmResult(
        attempted=True, cell_found=True,
        cells=[wc.ConfirmedCell(238, 29, 11.2, 300, "stage_b", "stage_b")],
    )
    row = classify_wcdma_confirmed(score, result)
    assert "crc_verified" not in row.detail or not row.detail["crc_verified"]

    verdict = decide(2137.4e6, [row])
    assert verdict.classified
    assert verdict.technology == Technology.WCDMA.value


def test_an_unconfirmed_row_does_not_classify_the_candidate():
    score = _score(detected=True, score_db=12.0, margin_db=9.0)
    row = classify_wcdma_confirmed(
        score, wc.ConfirmResult(attempted=True, cell_found=False)
    )
    verdict = decide(2148.4e6, [row])
    assert not verdict.classified
    assert verdict.technology is None


def test_a_skipped_confirmation_says_why_in_the_row():
    score = _score(detected=False, score_db=1.8, margin_db=-0.4)
    ok, why = wc.should_confirm(score)
    assert not ok
    row = classify_wcdma_confirmed(
        score, wc.ConfirmResult(attempted=False, cell_found=False, skip_reason=why)
    )
    assert row.detail["confirmation"]["attempted"] is False
    assert "peak-to-floor" in row.detail["confirmation"]["skip_reason"]
