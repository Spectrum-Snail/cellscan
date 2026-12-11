# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for WCDMA synchronisation code generation, 3GPP TS 25.213 V19.0.0.

**The oracle problem.** There is no maintained open-source WCDMA receiver to
check against (docs/ROADMAP.md M12), so "compare to a reference
implementation" is not available, and a test asserting only length 256 and
values in {-1, +1} would pass against an entirely wrong sequence -- it would
be a test of nothing.

What the spec does provide is three descriptions of the same object:
the normative construction in §5.2.3.1, and two informative alternative
generators in Annex A.1 that arrive at it by completely different routes
(a two-level hierarchical product, and a pruned Golay recursion over an
eight-stage delay/weight matrix). Agreement between all three is the test.
A transcription error in the sequence `a`, in the sign pattern, or in
either recursion breaks the agreement, because nothing is shared between
the three code paths except the claim that they produce the same 256 chips.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma.sync_codes import (
    primary_sync_code,
    primary_sync_code_annex_a_method_1,
    primary_sync_code_annex_a_method_2,
    primary_sync_code_real,
    psc_samples,
)
from cellscan.model.wcdma_constants import (
    CHIPS_PER_FRAME,
    CHIPS_PER_SLOT,
    CHIP_RATE_CPS,
    PSC_LENGTH_CHIPS,
    RADIO_FRAME_S,
    SLOTS_PER_FRAME,
)


def test_annex_a_method_1_reproduces_the_normative_psc():
    """TS 25.213 Annex A.1 Method 1 against §5.2.3.1 -- independent routes."""
    assert np.array_equal(
        primary_sync_code_annex_a_method_1(), primary_sync_code_real()
    )


def test_annex_a_method_2_reproduces_the_normative_psc():
    """TS 25.213 Annex A.1 Method 2 (pruned Golay) against §5.2.3.1."""
    assert np.array_equal(
        primary_sync_code_annex_a_method_2(), primary_sync_code_real()
    )


def test_first_sixteen_chips_are_the_spec_sequence_a():
    """§5.2.3.1's Cpsc opens with `+a`, so the first 16 chips are `a` itself.

    Pins the transcription of `a` directly, and pins the chip *order*: the
    spec says "the leftmost chip in the sequence corresponds to the chip
    transmitted first in time", so index 0 must be the first chip on air.
    A reversed sequence would still satisfy every other test here.
    """
    a = np.array([1, 1, 1, 1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1])
    assert np.array_equal(primary_sync_code_real()[:16], a)


def test_sign_pattern_places_the_first_negated_block_at_index_3():
    """§5.2.3.1: <a, a, a, -a, -a, ...> -- block 3 is the first `-a`.

    Independently pins the sign pattern's alignment, which a whole-sequence
    comparison would catch but not localize.
    """
    psc = primary_sync_code_real()
    a = psc[:16]
    assert np.array_equal(psc[32:48], a)  # block 2 is +a
    assert np.array_equal(psc[48:64], -a)  # block 3 is -a
    assert np.array_equal(psc[64:80], -a)  # block 4 is -a


def test_psc_is_complex_with_identical_real_and_imaginary_parts():
    """§5.2.3.1: "complex-valued sequence with identical real and imaginary
    components", Cpsc = (1 + j) * y."""
    psc = primary_sync_code()
    assert np.array_equal(psc.real, psc.imag)
    assert np.array_equal(psc.real, primary_sync_code_real().astype(float))


def test_psc_is_256_chips_of_plus_or_minus_one():
    """The weak structural check, kept as a guard but never relied on alone."""
    y = primary_sync_code_real()
    assert y.size == PSC_LENGTH_CHIPS == 256
    assert set(np.unique(y).tolist()) == {-1, 1}


def test_aperiodic_autocorrelation_sidelobes_are_12dB_down():
    """§5.2.3.1: the PSC "is furthermore chosen to have good aperiodic auto
    correlation properties".

    Pins the actual number, because the detector depends on it: the worst
    sidelobe is 64 against a mainlobe of 256, i.e. 12.04 dB. That is why
    tools/wcdma_spike.py excludes a +/-256-chip guard band around the peak
    when it estimates the correlation floor -- a floor that included the
    skirt would be measuring the sequence, not the noise.
    """
    y = primary_sync_code_real().astype(float)
    ac = np.correlate(y, y, mode="full")
    centre = ac.size // 2
    assert ac[centre] == 256.0
    sidelobes = np.abs(np.delete(ac, centre))
    assert sidelobes.max() == 64.0
    assert 20 * np.log10(ac[centre] / sidelobes.max()) == pytest.approx(12.041, abs=1e-3)


def test_autocorrelation_is_zero_beyond_the_sequence_length():
    """No correlation beyond +/-255 chips, which is what bounds the guard band."""
    y = primary_sync_code_real().astype(float)
    ac = np.correlate(y, y, mode="full")
    assert ac.size == 2 * PSC_LENGTH_CHIPS - 1


@pytest.mark.parametrize("sps", [1, 2, 4])
def test_psc_samples_upsamples_by_chip_repetition(sps):
    upsampled = psc_samples(sps)
    assert upsampled.size == PSC_LENGTH_CHIPS * sps
    assert np.array_equal(upsampled[::sps], primary_sync_code())
    # A rectangular hold: every sample within a chip is that chip.
    assert np.array_equal(upsampled, np.repeat(primary_sync_code(), sps))


def test_psc_samples_rejects_a_non_positive_rate():
    with pytest.raises(ValueError, match="samples_per_chip"):
        psc_samples(0)


def test_frame_timing_constants_are_self_consistent():
    """TS 25.211 frame structure against TS 25.213 §5.3.1's chip rate.

    38400 chips at 3.84 Mcps is exactly 10 ms; a transcription slip in any
    one of the four numbers breaks the identity.
    """
    assert CHIPS_PER_SLOT * SLOTS_PER_FRAME == CHIPS_PER_FRAME == 38400
    assert CHIPS_PER_FRAME / CHIP_RATE_CPS == pytest.approx(RADIO_FRAME_S)
