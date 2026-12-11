# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage A — the PSS detector in `tools/nr_spike.py`, with no hardware.

These are the tests that make a *null* sweep result mean something. Gate A(b)
is explicit that "found nothing" must be distinguishable from "cannot find
anything", and the only way to tell them apart is to show the detector finding
a signal it was given on purpose, at a stated SNR, under conditions no less
awkward than the live ones.

Windows here are short (10-40 ms rather than the sweep's 100 ms) purely so the
suite stays fast; the detector is identical.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from tools.nr_spike import (
    N_SURROGATES,
    PEAK_TO_FLOOR_GATE_DB,
    SURROGATE_MARGIN_GATE_DB,
    SURROGATE_SEED,
    _fold_period_ms,
    analyse_window,
    pss_time_symbol,
    surrogate_sequences,
    synthesise_ssb_capture,
)
from cellscan.decoders.nr.sync_signals import pss_sequence

FS = 15.36e6
CENTRE = 1_845_000_000.0
SSB = CENTRE + 3_000_000.0


def _detect(iq: np.ndarray, scs_khz: int):
    return analyse_window(iq, FS, CENTRE, [(0, SSB)], scs_khz_list=(scs_khz,))[0]


@pytest.mark.parametrize("scs_khz", [15, 30])
def test_finds_an_injected_ssb(scs_khz: int) -> None:
    """The sensitivity demonstration Gate A(b) requires, in miniature.

    Deliberately awkward: a 3 MHz offset from the capture centre, a CFO of
    4.3 kHz that lands on no grid point, and N_ID^(2) = 1 rather than 0.
    """
    iq = synthesise_ssb_capture(
        FS, CENTRE, SSB, scs_khz, n_id_2=1, snr_db=0.0, duration_s=0.040, cfo_hz=4_300.0
    )
    h = _detect(iq, scs_khz)
    assert h.detected
    assert h.best_n_id_2 == 1
    assert abs(h.best_cfo_hz - 4_300.0) <= 500.0
    assert h.peak_to_floor_db >= PEAK_TO_FLOOR_GATE_DB
    assert h.surrogate_margin_db >= SURROGATE_MARGIN_GATE_DB


@pytest.mark.parametrize("scs_khz", [15, 30])
def test_noise_alone_does_not_fire(scs_khz: int) -> None:
    """The measurement that makes a live null credible."""
    rng = np.random.default_rng(7)
    n = int(FS * 0.040)
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    h = _detect(iq, scs_khz)
    assert not h.detected
    # A random sequence should be worth nothing against noise, either way.
    assert abs(h.surrogate_margin_db) < SURROGATE_MARGIN_GATE_DB


@pytest.mark.parametrize(("injected", "hypothesised"), [(15, 30), (30, 15)])
def test_the_wrong_subcarrier_spacing_is_rejected_by_the_surrogate_test(
    injected: int, hypothesised: int
) -> None:
    """Why the surrogate margin, not peak-to-floor, is the primary measurement.

    A strong SSB puts enough energy in the band that *any* sharp reference
    correlates well: hypothesising the wrong SCS against a 0 dB injection
    still yields a peak-to-floor well over the 10 dB gate. What collapses is
    the margin over shuffled sequences, to roughly zero — because at the wrong
    SCS the real PSS is no better a match than a random sequence is. A
    detector gated on peak-to-floor alone would report a detection here.
    """
    iq = synthesise_ssb_capture(
        FS, CENTRE, SSB, injected, n_id_2=1, snr_db=0.0, duration_s=0.040, cfo_hz=4_300.0
    )
    h = _detect(iq, hypothesised)
    assert h.peak_to_floor_db > PEAK_TO_FLOOR_GATE_DB, "premise of this test"
    assert h.surrogate_margin_db < SURROGATE_MARGIN_GATE_DB
    assert not h.detected


def test_an_ssb_at_the_wrong_frequency_is_not_found() -> None:
    """One GSCN step away (100 kHz) is 6.7 subcarriers — far outside the CFO
    grid, and the detector must stay silent there."""
    iq = synthesise_ssb_capture(
        FS, CENTRE, SSB, 15, n_id_2=1, snr_db=0.0, duration_s=0.040
    )
    h = analyse_window(iq, FS, CENTRE, [(0, SSB + 100_000.0)], scs_khz_list=(15,))[0]
    assert not h.detected


@pytest.mark.parametrize("periodicity_ms", [5, 10, 20])
def test_fold_period_finds_the_true_period_not_a_harmonic(periodicity_ms: int) -> None:
    """The bug `_fold_period_ms` was written to have and then not have.

    Every multiple of the true period folds cleanly too, and scores *higher*
    when the window does not divide evenly. Taking the highest score would
    report 40 ms for a 20 ms signal.
    """
    iq = synthesise_ssb_capture(
        FS, CENTRE, SSB, 15, n_id_2=0, snr_db=6.0, duration_s=0.100,
        periodicity_ms=periodicity_ms,
    )
    h = _detect(iq, 15)
    assert h.detected
    assert h.fold_period_ms == float(periodicity_ms)


def test_surrogates_are_permutations_of_a_real_pss() -> None:
    """Same length, same +/-1 balance, different order.

    Freshly drawn random signs would differ from a PSS in DC content — a PSS
    has 64 of one sign and 63 of the other — and the detector could then be
    separating the two on something other than the sequence.
    """
    rng = np.random.default_rng(SURROGATE_SEED)
    base = pss_sequence(0)
    surrogates = surrogate_sequences(rng)
    assert len(surrogates) == N_SURROGATES
    for s in surrogates:
        assert len(s) == len(base)
        assert sorted(s.tolist()) == sorted(base.tolist())
        assert not np.array_equal(s, base)


def test_pss_time_symbol_round_trips_to_the_sequence() -> None:
    """The time-domain reference really is the PSS on its own subcarriers."""
    from cellscan.decoders.nr.sync_signals import pss_subcarrier_offsets_from_ssb_centre
    from tools.nr_spike import OVERSAMPLE, PSS_GRID_SUBCARRIERS

    for n_id_2 in (0, 1, 2):
        d = pss_sequence(n_id_2)
        h = pss_time_symbol(d)
        grid_len = PSS_GRID_SUBCARRIERS * OVERSAMPLE
        assert len(h) == grid_len
        recovered = np.fft.fft(h) / grid_len
        offsets = pss_subcarrier_offsets_from_ssb_centre().astype(int)
        np.testing.assert_allclose(recovered[offsets % grid_len].real, d, atol=1e-9)
        # Every other bin must be empty: the PSS occupies 127 of 256 and
        # nothing else.
        empty = np.setdiff1d(np.arange(grid_len), offsets % grid_len)
        np.testing.assert_allclose(np.abs(recovered[empty]), 0.0, atol=1e-9)


def test_fold_period_returns_nan_when_the_window_is_too_short() -> None:
    """Below two folds of the shortest periodicity there is nothing to say."""
    rate = 3.84e6
    magnitude = np.ones(int(rate * 0.004))
    assert np.isnan(_fold_period_ms(magnitude, rate))
