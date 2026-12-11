# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the M12 Stage B SSCH estimator, `cellscan.decoders.wcdma.ssch`.

Three kinds of test, in increasing order of how much they would have caught:

1. **Synthetic signal through the real extraction path.** A SCH is built from
   Table 4 at a known code group and frame offset, buried in noise, and the
   estimator must return that group and offset. This is the only test that
   knows the right answer a priori.

2. **Invariances the design claims.** The estimator is non-coherent
   specifically so that the STTD sign of TS 25.211 §5.3.3.5 and the
   slot-alternating channel of TSTD cannot affect it, and so that its CFO
   tolerance stays Stage A's. Each of those is asserted rather than assumed,
   because a coherent accumulation would pass every test in group 1 on clean
   synthetic signal and then fail silently on air.

3. **Two-cell carriers built in the test.** The recorded live matrices are
   in tests/private/.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma import ssch
from cellscan.decoders.wcdma.sync_codes import psc_samples, secondary_sync_code
from cellscan.model.wcdma_constants import (
    CHIPS_PER_SLOT,
    N_CODE_GROUPS,
    N_SSC,
    SLOTS_PER_FRAME,
    SSC_CODE_GROUPS,
)

FS = 7_680_000.0
SPS = 2


# ---------------------------------------------------------------------------
# Synthetic signal
# ---------------------------------------------------------------------------


def synthesise(
    group: int,
    n_frames: int = 20,
    snr_db: float = -10.0,
    offset: int = 777,
    seed: int = 3,
    sttd: int = 1,
    tstd: bool = False,
    cfo_hz: float = 0.0,
) -> tuple[np.ndarray, int, int]:
    """A synthetic SCH: PSC plus group `group`'s SSC in every slot.

    `snr_db` is per-slot, measured over the 256-chip SCH burst rather than
    over the whole slot, so it is a much harsher number than a channel SNR:
    the SCH is only 1/10 of a slot on air.

    `sttd` is TS 25.211 §5.3.3.5's symbol a, which multiplies both the PSC
    and the SSC and is constant for a cell. `tstd` replaces the per-slot
    random phase with one that alternates between two fixed values, which is
    what §5.3.3.5.1's two-antenna scheme produces at the receiver.
    """
    rng = np.random.default_rng(seed)
    n_slots = n_frames * SLOTS_PER_FRAME
    total = offset + n_slots * CHIPS_PER_SLOT * SPS + 1000
    x = np.zeros(total, dtype=np.complex128)
    psc = psc_samples(SPS)
    window = psc.size

    for n in range(n_slots):
        k = SSC_CODE_GROUPS[group][n % SLOTS_PER_FRAME]
        ssc = np.repeat(secondary_sync_code(k), SPS)
        if tstd:
            phase = np.exp(1j * (0.3 if n % 2 == 0 else 2.4))
        else:
            phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
        start = offset + n * CHIPS_PER_SLOT * SPS
        x[start : start + window] += sttd * phase * (psc + ssc)

    burst_power = float(np.mean(np.abs(x[x != 0]) ** 2))
    noise_power = burst_power / (10.0 ** (snr_db / 10.0))
    x = x + np.sqrt(noise_power / 2.0) * (
        rng.normal(size=total) + 1j * rng.normal(size=total)
    )
    if cfo_hz:
        x = x * np.exp(2j * np.pi * cfo_hz * np.arange(total) / FS)
    return x, offset, n_slots


def measure(**kwargs) -> ssch.SschResult:
    group = kwargs.pop("group", 37)
    x, offset, n_slots = synthesise(group, **kwargs)
    magnitudes = ssch.slot_ssc_magnitudes(x, SPS, FS, 0.0, offset, n_slots)
    result, _ = ssch.analyse_magnitudes(magnitudes)
    return result


@pytest.mark.parametrize("group", [0, 1, 17, 29, 35, 57, 63])
def test_a_synthetic_cell_returns_its_own_code_group(group):
    result = measure(group=group)
    assert result.code_group == group
    assert result.frame_shift_slots == 0
    assert result.frames_agreeing == result.n_frames


def test_the_frame_shift_is_recovered(monkeypatch):
    """Start the analysis part-way through a frame and the reported shift must
    take it back to spec slot #0."""
    for start_slot in (0, 1, 7, 14):
        x, offset, n_slots = synthesise(29, n_frames=21)
        skip = start_slot * CHIPS_PER_SLOT * SPS
        magnitudes = ssch.slot_ssc_magnitudes(
            x, SPS, FS, 0.0, offset + skip, 20 * SLOTS_PER_FRAME
        )
        result, _ = ssch.analyse_magnitudes(magnitudes)
        assert result.code_group == 29
        assert result.frame_shift_slots == start_slot % SLOTS_PER_FRAME
        assert result.frame_start_slot_index == (-start_slot) % SLOTS_PER_FRAME


@pytest.mark.parametrize("snr_db", [10.0, 0.0, -10.0, -16.0])
def test_the_estimator_holds_down_to_minus_sixteen_db(snr_db):
    """Where the gate thresholds came from: at -16 dB the synthetic control
    still returns the right answer with every frame agreeing, and scores
    +3.15 dB specificity against a 2.0 dB gate."""
    result = measure(snr_db=snr_db)
    assert result.code_group == 37
    assert result.frames_agreeing == result.n_frames
    assert result.specificity_db > ssch.GATE_SPECIFICITY_DB


# ---------------------------------------------------------------------------
# The invariances the non-coherent design is for
# ---------------------------------------------------------------------------


def test_the_sttd_sign_does_not_change_the_answer():
    """TS 25.211 §5.3.3.5: the synchronisation codes are modulated by a
    symbol a which is +1 when the P-CCPCH is STTD encoded and -1 when it is
    not. It is per cell, not per slot, so it is a global sign on the whole
    15-slot observation and nothing in the observation can resolve it.

    A sign-sensitive match across the 15 positions would therefore be right
    for one cell and exactly wrong for another. This asserts the estimator
    does not care, which it cannot, working on magnitudes.
    """
    positive = measure(sttd=1)
    negative = measure(sttd=-1)
    assert positive.code_group == negative.code_group == 37
    assert positive.frame_shift_slots == negative.frame_shift_slots
    assert abs(positive.specificity_db - negative.specificity_db) < 1.0


def test_tstd_slot_alternating_channel_does_not_change_the_answer():
    """§5.3.3.5.1: under TSTD, even slots come from antenna 1 and odd slots
    from antenna 2 -- two paths, two phases, alternating every slot. TSTD is
    optional in UTRAN and cannot be known in advance, so the estimator has to
    survive it either way."""
    result = measure(tstd=True)
    assert result.code_group == 37
    assert result.frames_agreeing == result.n_frames


@pytest.mark.parametrize("cfo_hz", [0.0, 500.0, 2000.0, 4000.0])
def test_cfo_tolerance_matches_stage_as_rather_than_being_150_times_worse(cfo_hz):
    """The reason the 15 slots are combined non-coherently rather than
    coherently.

    A coherent accumulation across a 10 ms frame integrates 150 times as long
    as Stage A's 66.67 us correlation window, so it would be 150 times as
    sensitive to residual offset -- a few hundred hertz would collapse it.
    Combining magnitudes keeps the coherent span at one 256-chip correlation,
    which is Stage A's span exactly, and Stage A's characterised tolerance
    with it: 4 kHz costs about 1 dB (docs/WCDMA_DECODER.md §3.1).
    """
    result = measure(cfo_hz=cfo_hz)
    assert result.code_group == 37
    assert result.frames_agreeing == result.n_frames
    assert result.specificity_db > ssch.GATE_SPECIFICITY_DB


def test_nothing_in_the_estimator_sums_complex_correlations_across_slots():
    """A structural guard on the above. `slot_ssc_magnitudes` returns
    magnitudes, so its output is real and non-negative; if it ever returned
    complex values, every combination downstream would be coherent and the
    CFO test above would be the only thing standing between that and a
    silently 150x more fragile detector."""
    x, offset, n_slots = synthesise(37, n_frames=3)
    magnitudes = ssch.slot_ssc_magnitudes(x, SPS, FS, 0.0, offset, n_slots)
    assert magnitudes.dtype.kind == "f"
    assert np.all(magnitudes >= 0.0)


# ---------------------------------------------------------------------------
# Null behaviour and the surrogate construction
# ---------------------------------------------------------------------------


def test_pure_noise_produces_no_detection():
    rng = np.random.default_rng(11)
    for _ in range(5):
        magnitudes = np.abs(
            rng.normal(size=(300, N_SSC)) + 1j * rng.normal(size=(300, N_SSC))
        )
        result, _ = ssch.analyse_magnitudes(magnitudes)
        result = ssch.apply_gate(result)
        assert not result.detected
        assert result.specificity_db < ssch.GATE_SPECIFICITY_DB
        assert result.frames_agreeing < result.n_frames * 0.5


def test_the_null_specificity_stays_far_below_the_gate():
    """The gap the thresholds sit in. Over 20 noise trials the specificity
    never approaches +2.0 dB, because both sides of the margin maximise over
    the same 960 hypotheses."""
    rng = np.random.default_rng(12)
    worst = -np.inf
    for _ in range(20):
        magnitudes = np.abs(
            rng.normal(size=(300, N_SSC)) + 1j * rng.normal(size=(300, N_SSC))
        )
        result, _ = ssch.analyse_magnitudes(magnitudes)
        worst = max(worst, result.specificity_db)
    assert worst < 1.0


def test_a_surrogate_table_searches_exactly_the_same_hypothesis_space():
    """The measurement the whole stage rests on, and the asymmetry Stage A2
    was caught by one stage earlier (docs/WCDMA_DECODER.md §3.1).

    A surrogate is a relabelling of Table 4's SSC alphabet, so it has the
    same 64 rows, the same 15 shifts, the same multiplicity of each entry
    within a row, and the same cyclic-shift uniqueness. Only which real code
    each entry points at changes.
    """
    real = np.asarray(SSC_CODE_GROUPS, dtype=np.int64) - 1
    for table in ssch.surrogate_tables(8):
        assert table.shape == real.shape
        assert set(np.unique(table)) <= set(range(N_SSC))
        # Same multiset of entries in every row, position by position.
        for real_row, surrogate_row in zip(real, table):
            assert sorted(np.bincount(real_row, minlength=N_SSC)) == sorted(
                np.bincount(surrogate_row, minlength=N_SSC)
            )
        # Still 960 distinct cyclic shifts: a relabelling is a bijection.
        shifts = {
            tuple(np.roll(row, -s))
            for row in table
            for s in range(SLOTS_PER_FRAME)
        }
        assert len(shifts) == N_CODE_GROUPS * SLOTS_PER_FRAME


def test_surrogate_tables_are_not_the_identity_relabelling():
    real = np.asarray(SSC_CODE_GROUPS, dtype=np.int64) - 1
    for table in ssch.surrogate_tables(8):
        assert not np.array_equal(table, real)


def test_surrogate_tables_are_reproducible_for_a_given_seed():
    """Reproducibility across two captures is the gate; a detector whose own
    output wandered between runs would make that impossible to judge."""
    first = ssch.surrogate_tables(4, seed=1234)
    second = ssch.surrogate_tables(4, seed=1234)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_a_single_shuffled_sequence_would_be_a_max_over_one():
    """Why the surrogate is a whole table rather than one shuffled sequence.

    Against a single alternative hypothesis, pure noise makes the real table
    look meaningfully better -- the margin is measuring the width of the
    64 x 15 search, not the sequence. Scored properly, with the surrogate
    maximising over the same 960 hypotheses, the same noise correctly yields
    nothing. Averaged over ten draws so the comparison does not rest on one
    lucky one.
    """
    rng = np.random.default_rng(7)
    naive, honest = [], []
    for _ in range(10):
        magnitudes = np.abs(
            rng.normal(size=(300, N_SSC)) + 1j * rng.normal(size=(300, N_SSC))
        )
        normalised = ssch.normalise_slots(magnitudes)
        real_best = ssch.score_hypotheses(
            normalised, ssch.hypothesis_indices(300)
        ).max()

        # One shuffled sequence, scored as one hypothesis: row 0 of a
        # relabelled table at shift 0, which is what "shuffle the SSC
        # sequence and compare" would give.
        table = ssch.surrogate_tables(1, seed=99)[0]
        picked = [table[0][slot % SLOTS_PER_FRAME] for slot in range(300)]
        one = float(normalised[np.arange(300), picked].mean())

        naive.append(20.0 * np.log10(real_best / one))
        honest.append(ssch.analyse_magnitudes(magnitudes)[0].specificity_db)

    assert np.mean(naive) > 0.7  # noise looks like something
    assert np.mean(honest) < 0.1  # and correctly does not, done properly
    assert np.mean(naive) - np.mean(honest) > 0.7


# ---------------------------------------------------------------------------
# Mechanics
# ---------------------------------------------------------------------------


def test_hypothesis_indices_agree_with_table_4_read_directly():
    indices = ssch.hypothesis_indices(40)
    for group in (0, 12, 29, 63):
        for shift in (0, 3, 14):
            for slot in (0, 1, 17, 39):
                expected = SSC_CODE_GROUPS[group][(slot + shift) % SLOTS_PER_FRAME] - 1
                assert indices[group, shift, slot] == expected


def test_normalise_slots_makes_pure_noise_score_about_one():
    rng = np.random.default_rng(5)
    magnitudes = np.abs(
        rng.normal(size=(300, N_SSC)) + 1j * rng.normal(size=(300, N_SSC))
    )
    normalised = ssch.normalise_slots(magnitudes)
    assert np.allclose(normalised.mean(axis=1), 1.0)


def test_normalise_slots_rejects_a_wrong_shaped_array():
    with pytest.raises(ValueError, match="magnitude array"):
        ssch.normalise_slots(np.ones((10, 5)))


def test_masking_a_group_removes_it_from_the_landscape():
    rng = np.random.default_rng(6)
    scores = rng.random((N_CODE_GROUPS, SLOTS_PER_FRAME))
    masked = ssch._mask_groups(scores, frozenset({3, 40}))
    assert np.all(np.isneginf(masked[3]))
    assert np.all(np.isneginf(masked[40]))
    assert np.array_equal(masked[4], scores[4])


def test_psc_arrivals_are_separated_by_at_least_one_psc_length():
    """Two maxima closer than 256 chips are one arrival's sidelobe skirt, not
    two arrivals -- the PSC's aperiodic autocorrelation is identically zero
    beyond +/-255 chips."""
    profile = np.ones(CHIPS_PER_SLOT * SPS)
    profile[100] = 10.0
    profile[140] = 9.0  # inside the skirt of the first
    profile[3000] = 8.0
    arrivals = ssch.psc_arrivals(profile, SPS, max_arrivals=3)
    assert arrivals[0] == 100
    assert 140 not in arrivals
    assert 3000 in arrivals


def test_slot_ssc_magnitudes_rejects_a_window_running_off_the_end():
    x = np.zeros(10_000, dtype=np.complex64)
    with pytest.raises(ValueError, match="capture window has"):
        ssch.slot_ssc_magnitudes(x, SPS, FS, 0.0, 0, 300)


def test_a_wrong_slot_period_destroys_the_result():
    """2560 chips is 1/15 of a 10 ms radio frame and LTE has a 10 ms radio
    frame too, so a result arriving at the slot rate is not by itself
    evidence of anything (docs/WCDMA_DECODER.md §2.2). Stepping the
    extraction window at a wrong period must take the score with it."""
    x, offset, n_slots = synthesise(37, snr_db=0.0)
    right = ssch.analyse_magnitudes(
        ssch.slot_ssc_magnitudes(x, SPS, FS, 0.0, offset, n_slots)
    )[0]
    for period in ssch.WRONG_PERIOD_CHIPS:
        window = 256 * SPS
        usable = (x.size - offset - window) // (period * SPS) + 1
        n = (usable // SLOTS_PER_FRAME) * SLOTS_PER_FRAME
        if n < 2 * SLOTS_PER_FRAME:
            continue
        wrong = ssch.analyse_magnitudes(
            ssch.slot_ssc_magnitudes(
                x, SPS, FS, 0.0, offset, n, slot_period_chips=period
            )
        )[0]
        assert wrong.best_score < right.best_score / 2.0


# ---------------------------------------------------------------------------
# Two cells on one carrier, built in the test
# ---------------------------------------------------------------------------


def two_cell_magnitudes(group_a: int, group_b: int, offset: int = 777, snr_db: float = -6.0):
    """Two cells with one frame boundary: the sum of two synthetic SCH trains."""
    xa, _, n_slots = synthesise(group_a, offset=offset, snr_db=snr_db, seed=3)
    xb, _, _ = synthesise(group_b, offset=offset, snr_db=snr_db, seed=4)
    return ssch.slot_ssc_magnitudes(xa + xb, SPS, FS, 0.0, offset, n_slots)


def test_two_cells_on_one_carrier_are_both_found_by_the_greedy_search():
    magnitudes = two_cell_magnitudes(12, 29)
    first, _ = ssch.analyse_magnitudes(magnitudes)
    second, _ = ssch.analyse_magnitudes(magnitudes, exclude_groups=frozenset({first.code_group}))
    assert {first.code_group, second.code_group} == {12, 29}
    assert second.specificity_db >= ssch.GATE_SPECIFICITY_DB
    assert second.halves_agree


def test_two_cells_sharing_a_boundary_report_the_same_frame_shift():
    magnitudes = two_cell_magnitudes(12, 29)
    first, _ = ssch.analyse_magnitudes(magnitudes)
    second, _ = ssch.analyse_magnitudes(magnitudes, exclude_groups=frozenset({first.code_group}))
    assert first.frame_shift_slots == second.frame_shift_slots


def test_the_greedy_search_stops_rather_than_finding_cells_forever():
    magnitudes = two_cell_magnitudes(12, 29)
    excluded: set[int] = set()
    for _ in range(2):
        result, _ = ssch.analyse_magnitudes(magnitudes, exclude_groups=frozenset(excluded))
        excluded.add(result.code_group)
    third = ssch.apply_gate(
        ssch.analyse_magnitudes(magnitudes, exclude_groups=frozenset(excluded))[0]
    )
    assert not third.detected


def test_a_noise_only_matrix_yields_no_code_group():
    rng = np.random.default_rng(21)
    n_slots = 20 * SLOTS_PER_FRAME
    noise = np.abs(rng.normal(size=(n_slots, 16)) + 1j * rng.normal(size=(n_slots, 16)))
    result = ssch.apply_gate(ssch.analyse_magnitudes(noise)[0])
    assert not result.detected
    assert result.specificity_db < ssch.GATE_SPECIFICITY_DB
