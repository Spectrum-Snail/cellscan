# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage C: P-CCPCH extraction to soft bits.

Two kinds of test, and the split is deliberate (docs/WCDMA_DECODER.md §7.4,
§9.2): tests that check a piece of the receiver against a *figure or clause of
the spec*, and tests that run the synthetic transmitter in `tests/wcdma_tx.py`
through the receiver. Only the first kind can catch a mistake shared by both
halves, so the loopbacks come last and the figure checks come first.

`decode_bch` appears here as an oracle on **synthetic** signals only. Running
a Viterbi decoder or a CRC on live IQ is Stage D and is deliberately not done
in this milestone, in Stage C's code or in its tests.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cellscan.decoders.wcdma import pccpch, sync_codes
from cellscan.decoders.wcdma.bch_codec import bits_to_soft, decode_bch, encode_bch
from cellscan.decoders.wcdma.scrambling import primary_scrambling_code
from cellscan.model.wcdma_constants import (
    BCH_TTI_RADIO_FRAMES,
    CHIPS_PER_FRAME,
    CHIPS_PER_SLOT,
    CPICH_ANTENNA2_SIGNS,
    CPICH_CHANNELISATION_CODE_INDEX,
    CPICH_SPREADING_FACTOR,
    CPICH_SYMBOLS_PER_FRAME,
    CPICH_SYMBOLS_PER_SLOT,
    PCCPCH_BITS_PER_FRAME,
    PCCPCH_BITS_PER_SLOT,
    PCCPCH_CHANNELISATION_CODE_INDEX,
    PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT,
    PCCPCH_SPREADING_FACTOR,
    PCCPCH_SYMBOLS_PER_FRAME,
    PCCPCH_SYMBOLS_PER_SLOT,
    SLOTS_PER_FRAME,
    STTD_BLOCKS_PER_FRAME,
    STTD_UNENCODED_TAIL_BITS,
)
from tests.wcdma_tx import build_frames, qpsk, sttd_encode, to_samples

FS = 7_680_000.0
SPS = 2


# ---------------------------------------------------------------------------
# TS 25.213 §4.3.1 Figure 4 -- the OVSF code tree
# ---------------------------------------------------------------------------

# Every entry drawn in Figure 4 (25213-j00.docx, word/media/image16.wmf).
# These seven values are the whole of the figure's information content and
# they pin the recursion; nothing below is recalled.
FIGURE_4 = {
    (1, 0): (1,),
    (2, 0): (1, 1),
    (2, 1): (1, -1),
    (4, 0): (1, 1, 1, 1),
    (4, 1): (1, 1, -1, -1),
    (4, 2): (1, -1, 1, -1),
    (4, 3): (1, -1, -1, 1),
}


@pytest.mark.parametrize("key", sorted(FIGURE_4))
def test_ovsf_code_reproduces_every_entry_drawn_in_figure_4(key):
    sf, index = key
    assert tuple(int(c) for c in pccpch.ovsf_code(sf, index)) == FIGURE_4[key]


def test_cch_256_1_is_128_plus_ones_then_128_minus_ones():
    """The P-CCPCH channelisation code. TS 25.213 §5.2.1 fixes the index; the
    Figure 4 recursion fixes the sequence. Index 1 is odd, so its parent is
    the all-ones Cch,128,0 and the code is that parent followed by its
    negation -- one sign flip at the halfway chip, not a fast code."""
    code = pccpch.channelisation_code(PCCPCH_CHANNELISATION_CODE_INDEX)
    assert code.size == PCCPCH_SPREADING_FACTOR
    assert np.all(code[:128] == 1.0)
    assert np.all(code[128:] == -1.0)


def test_cch_256_0_is_all_ones_so_cpich_despreading_is_a_sum():
    code = pccpch.channelisation_code(CPICH_CHANNELISATION_CODE_INDEX)
    assert np.all(code == 1.0)


def test_the_two_codes_we_use_are_orthogonal():
    """Whole point of OVSF: the CPICH cannot leak into the P-CCPCH despread.
    Exactly zero, not small."""
    a = pccpch.channelisation_code(CPICH_CHANNELISATION_CODE_INDEX)
    b = pccpch.channelisation_code(PCCPCH_CHANNELISATION_CODE_INDEX)
    assert float(a @ b) == 0.0


def test_the_whole_sf_256_code_set_is_mutually_orthogonal():
    codes = np.stack([pccpch.ovsf_code(256, i) for i in range(256)])
    gram = codes @ codes.T
    assert np.array_equal(gram, 256.0 * np.eye(256))


def test_ovsf_recursion_holds_at_every_level_up_to_sf_256():
    """Cch,2n,2k = (c, c) and Cch,2n,2k+1 = (c, -c) for every node."""
    sf = 1
    while sf < 256:
        for k in range(sf):
            parent = pccpch.ovsf_code(sf, k)
            assert np.array_equal(
                pccpch.ovsf_code(2 * sf, 2 * k), np.concatenate([parent, parent])
            )
            assert np.array_equal(
                pccpch.ovsf_code(2 * sf, 2 * k + 1), np.concatenate([parent, -parent])
            )
        sf *= 2


@pytest.mark.parametrize("sf,index", [(0, 0), (3, 1), (6, 0), (-4, 0)])
def test_ovsf_code_rejects_a_non_power_of_two_spreading_factor(sf, index):
    with pytest.raises(ValueError, match="power of two"):
        pccpch.ovsf_code(sf, index)


@pytest.mark.parametrize("index", [-1, 4, 100])
def test_ovsf_code_rejects_an_index_outside_the_code_tree_level(index):
    with pytest.raises(ValueError, match="index must be"):
        pccpch.ovsf_code(4, index)


# ---------------------------------------------------------------------------
# TS 25.211 §5.3.3.3 Figure 15 -- the frame structure
# ---------------------------------------------------------------------------


def test_the_blanked_region_is_exactly_one_sf_256_symbol():
    """256 chips of Tx OFF against a 256-chip symbol: the exclusion lands on a
    symbol boundary, so it is exact rather than approximate. The same
    arithmetic M12 §5.1 relied on for the CPICH."""
    assert PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT % PCCPCH_SPREADING_FACTOR == 0
    assert (
        PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT // PCCPCH_SPREADING_FACTOR
        == pccpch.pccpch_symbol_indices(1)[0][0]
    )


def test_figure_15s_bit_counts_are_internally_consistent():
    """Figure 15's own labels: 2560 chips = 20 bits per slot, 256 chips
    Tx OFF, Ndata1 = 18 bits. Two of the three determine the third."""
    assert CHIPS_PER_SLOT // PCCPCH_SPREADING_FACTOR * 2 == 20
    assert (
        (CHIPS_PER_SLOT - PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT)
        // PCCPCH_SPREADING_FACTOR
        * 2
        == PCCPCH_BITS_PER_SLOT
    )
    assert PCCPCH_BITS_PER_SLOT * SLOTS_PER_FRAME == PCCPCH_BITS_PER_FRAME == 270


def test_pccpch_symbol_indices_never_touch_a_blanked_symbol():
    idx = pccpch.pccpch_symbol_indices(3)
    assert idx.shape == (3, PCCPCH_SYMBOLS_PER_FRAME)
    assert np.all(idx % CPICH_SYMBOLS_PER_SLOT != 0)
    assert np.all(np.diff(idx.ravel()) > 0)


def test_pccpch_symbol_indices_cover_exactly_chips_256_to_2559_of_each_slot():
    idx = pccpch.pccpch_symbol_indices(1)[0]
    chips = np.concatenate(
        [np.arange(i * PCCPCH_SPREADING_FACTOR, (i + 1) * PCCPCH_SPREADING_FACTOR)
         for i in idx]
    )
    for slot in range(SLOTS_PER_FRAME):
        lo = slot * CHIPS_PER_SLOT
        want = set(range(lo + PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT, lo + CHIPS_PER_SLOT))
        assert want <= set(int(c) for c in chips)
    assert chips.size == PCCPCH_SYMBOLS_PER_FRAME * PCCPCH_SPREADING_FACTOR


# ---------------------------------------------------------------------------
# TS 25.211 §5.3.3.1 Figure 14 -- the antenna 2 CPICH pattern
# ---------------------------------------------------------------------------


def test_antenna2_signs_match_the_pairs_read_off_figure_14():
    """The figure's antenna 2 row, read forward from the drawn frame boundary:
    00 11 11 00 00 11 11 00 00 11 | 11 00 00 11 11 -- ten symbols of slot #0
    then five of slot #1, the slot boundary crossed without a break."""
    figure = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
    signs = pccpch.cpich_antenna2_signs(1)[: len(figure)]
    assert list(signs) == [1.0 if bit == 0 else -1.0 for bit in figure]


def test_the_antenna2_pattern_restarts_at_the_frame_boundary():
    """150 CPICH symbols per frame is not a multiple of the pattern's period
    of 4, so "restarts each frame" and "runs continuously" are different
    sequences. Figure 14 draws the former: its slot #14 symbols line up with
    the period-4 rule only when the index is taken modulo the frame."""
    signs = pccpch.cpich_antenna2_signs(2)
    assert CPICH_SYMBOLS_PER_FRAME % len(CPICH_ANTENNA2_SIGNS) != 0
    assert np.array_equal(signs[:CPICH_SYMBOLS_PER_FRAME], signs[CPICH_SYMBOLS_PER_FRAME:])
    continuous = np.array(CPICH_ANTENNA2_SIGNS, dtype=float)[
        np.arange(2 * CPICH_SYMBOLS_PER_FRAME) % 4
    ]
    assert not np.array_equal(signs, continuous)


def test_the_antenna2_pattern_is_balanced_over_any_four_consecutive_symbols():
    """What makes the two-column least squares well conditioned: over a whole
    period the antenna 2 column sums to zero, so the two antennas' channels
    separate rather than trading off against each other."""
    signs = pccpch.cpich_antenna2_signs(1)[:CPICH_SYMBOLS_PER_FRAME]
    for start in range(0, CPICH_SYMBOLS_PER_FRAME - 4):
        if (start % CPICH_SYMBOLS_PER_FRAME) + 4 <= CPICH_SYMBOLS_PER_FRAME:
            assert abs(float(signs[start : start + 4].sum())) <= 2.0
    assert float(signs[:148].sum()) == 0.0


def test_sch_symbol_mask_marks_the_first_symbol_of_every_slot():
    mask = pccpch.sch_symbol_mask(2)
    assert mask.sum() == 2 * SLOTS_PER_FRAME
    assert np.array_equal(np.flatnonzero(mask) % CPICH_SYMBOLS_PER_SLOT, np.zeros(30))


# ---------------------------------------------------------------------------
# Descrambling and despreading
# ---------------------------------------------------------------------------


def test_despread_separates_cpich_from_pccpch_exactly_in_the_noiseless_case():
    ant1, ant2, _ = build_frames(2, 103, sttd=False, cpich_gain=1.0, pccpch_gain=0.5,
                                 sch_gain=0.0)
    cpich, pc = pccpch.despread(ant1, 103, 2)
    # CPICH: constant (1+j) * 256 * gain on every symbol, SCH suppressed above.
    assert np.allclose(cpich, 256.0 * (1 + 1j), atol=1e-6)
    # P-CCPCH: zero exactly where the channel is blanked.
    blanked = pc[0::CPICH_SYMBOLS_PER_SLOT]
    assert np.allclose(blanked, 0.0, atol=1e-6)
    data = pc[pccpch.pccpch_symbol_indices(2)]
    assert np.all(np.abs(data) > 100.0)


def test_despread_with_the_wrong_scrambling_code_recovers_nothing():
    ant1, ant2, _ = build_frames(2, 103, sttd=False)
    _, pc = pccpch.despread(ant1, 104, 2)
    right = np.abs(pccpch.despread(ant1, 103, 2)[1][pccpch.pccpch_symbol_indices(2)])
    wrong = np.abs(pc[pccpch.pccpch_symbol_indices(2)])
    assert wrong.mean() < 0.15 * right.mean()


def test_despread_rejects_a_chip_count_that_is_not_whole_frames():
    with pytest.raises(ValueError, match="frames need"):
        pccpch.despread(np.zeros(CHIPS_PER_FRAME + 1, dtype=complex), 0, 1)


# ---------------------------------------------------------------------------
# Channel estimation
# ---------------------------------------------------------------------------


def test_channel_estimate_recovers_a_single_antenna_channel():
    h1 = 0.8 * np.exp(1j * 1.1)
    ant1, ant2, _ = build_frames(4, 103, sttd=False, sch_gain=0.0)
    cpich, _ = pccpch.despread(h1 * ant1, 103, 4)
    est = pccpch.estimate_channel(cpich, 4)
    assert np.allclose(est.a1, 256.0 * h1, rtol=1e-6)
    assert np.allclose(est.a2, 0.0, atol=1e-6)


def test_channel_estimate_separates_two_antennas_under_transmit_diversity():
    h1, h2 = 0.8 * np.exp(1j * 1.1), 0.6 * np.exp(-1j * 2.0)
    ant1, ant2, _ = build_frames(4, 103, sttd=True, sch_gain=0.0)
    cpich, _ = pccpch.despread(h1 * ant1 + h2 * ant2, 103, 4)
    est = pccpch.estimate_channel(cpich, 4)
    assert np.allclose(est.a1, 256.0 * h1, rtol=1e-5)
    assert np.allclose(est.a2, 256.0 * h2, rtol=1e-5)


def test_the_antenna2_power_estimate_is_debiased_on_pure_noise():
    """A least squares estimate of an absent quantity is not zero, it is noise
    of variance sigma^2/N. Without the correction every single-antenna cell
    would report a second antenna, which is precisely the false positive that
    would send Stage C down the STTD branch and destroy the signal."""
    rng = np.random.default_rng(7)
    n = 4 * CPICH_SYMBOLS_PER_FRAME
    noise = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    est = pccpch.estimate_channel(noise, 4)
    raw = float(np.mean(np.abs(est.a2) ** 2))
    assert raw > 0.0
    assert abs(est.antenna2_power) < 0.25 * raw


def test_channel_estimate_rejects_a_mismatched_symbol_count():
    with pytest.raises(ValueError, match="expected"):
        pccpch.estimate_channel(np.zeros(10, dtype=complex), 4)


def test_a_window_shorter_than_the_sign_period_is_refused_as_degenerate():
    """A window that never sees both antenna 2 signs cannot separate the two
    columns, and the failure is loud rather than a silent division."""
    ant1, _, _ = build_frames(2, 103, sttd=False, sch_gain=0.0)
    cpich, _ = pccpch.despread(ant1, 103, 2)
    with pytest.raises(ValueError, match="degenerate"):
        pccpch.estimate_channel(cpich, 2, window_symbols=1)


# ---------------------------------------------------------------------------
# TS 25.213 §5.1.1.1 -- constellation and bit order
# ---------------------------------------------------------------------------


def test_soft_bits_from_ideal_symbols_equal_bch_codecs_own_mapping():
    """The one test that ties Stage C's output to Stage A's input. The
    convention is imported, not restated (docs/WCDMA_DECODER.md §7.3), and
    this asserts that importing it was enough."""
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, PCCPCH_BITS_PER_FRAME).astype(np.uint8)
    symbols = qpsk(bits)
    assert np.array_equal(pccpch.soft_bits_from_symbols(symbols), bits_to_soft(bits))


def test_even_bits_are_the_i_branch_and_odd_bits_the_q_branch():
    z = np.array([1 + 2j, 3 + 4j])
    assert list(pccpch.soft_bits_from_symbols(z)) == [1.0, 2.0, 3.0, 4.0]


def test_soft_bits_preserve_leading_axes():
    z = np.zeros((5, PCCPCH_SYMBOLS_PER_FRAME), dtype=complex)
    assert pccpch.soft_bits_from_symbols(z).shape == (5, PCCPCH_BITS_PER_FRAME)


# ---------------------------------------------------------------------------
# The modulation index and its analytic null
# ---------------------------------------------------------------------------


def test_modulation_index_is_exactly_one_for_noiseless_qpsk():
    rng = np.random.default_rng(4)
    soft = bits_to_soft(rng.integers(0, 2, 4000).astype(np.uint8))
    assert pccpch.modulation_index(soft) == pytest.approx(1.0)


def test_modulation_index_is_two_over_pi_for_gaussian_soft_bits():
    """The null for signal-free symbols through a *known* channel: for a real
    Gaussian mean|x| = sigma sqrt(2/pi) and mean x^2 = sigma^2."""
    rng = np.random.default_rng(5)
    noise = rng.standard_normal(400_000)
    assert pccpch.modulation_index(noise) == pytest.approx(
        pccpch.GAUSSIAN_MODULATION_INDEX, abs=0.005
    )
    assert pccpch.GAUSSIAN_MODULATION_INDEX == pytest.approx(0.63662, abs=1e-5)


def test_modulation_index_is_one_half_when_the_channel_estimate_is_also_noise():
    """The null the negative controls are measured against. conj(a1) y with
    both factors independent circular complex Gaussians has real part
    Re(a1)Re(y) + Im(a1)Im(y) -- the sum of two independent products of real
    Gaussians, which is exactly Laplace. mean|x| = b, mean x^2 = 2b^2."""
    rng = np.random.default_rng(15)
    n = 500_000
    a = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    y = 3.7 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    z = np.conj(a) * y
    soft = np.concatenate([z.real, z.imag])
    assert pccpch.modulation_index(soft) == pytest.approx(
        pccpch.NOISE_MODULATION_INDEX, abs=0.005
    )
    laplace = rng.laplace(0.0, 2.5, n)
    assert pccpch.modulation_index(laplace) == pytest.approx(0.5, abs=0.005)
    assert pccpch.NOISE_MODULATION_INDEX == 0.5


def test_modulation_index_rises_monotonically_with_snr():
    rng = np.random.default_rng(6)
    bits = rng.integers(0, 2, 200_000).astype(np.uint8)
    clean = bits_to_soft(bits)
    values = []
    for snr_db in (-6, -3, 0, 3, 6, 12, 20):
        sigma = 10 ** (-snr_db / 20)
        values.append(pccpch.modulation_index(clean + sigma * rng.standard_normal(clean.size)))
    assert values == sorted(values)
    assert values[0] < 0.75 < values[-1]
    assert values[-1] == pytest.approx(1.0, abs=0.01)


def test_modulation_index_of_an_all_zero_input_is_zero_not_a_division_error():
    assert pccpch.modulation_index(np.zeros(10)) == 0.0


# ---------------------------------------------------------------------------
# TS 25.211 §5.3.1.1.1 / §5.3.3.3.1 -- STTD
# ---------------------------------------------------------------------------


def test_sttd_block_structure_matches_clause_5_3_3_3_1():
    """"The last two data bits in even numbered slots are STTD encoded
    together with the first two data bits in the following slot, except for
    slot #14 where the two last data bits are not STTD encoded." 18 bits per
    slot is not a multiple of 4, so the blocks tile the frame from bit 0."""
    assert STTD_BLOCKS_PER_FRAME * 4 + STTD_UNENCODED_TAIL_BITS == PCCPCH_BITS_PER_FRAME
    block_of = lambda bit: bit // 4
    for slot in range(0, SLOTS_PER_FRAME - 1, 2):
        last_two = slot * PCCPCH_BITS_PER_SLOT + PCCPCH_BITS_PER_SLOT - 2
        first_two_next = (slot + 1) * PCCPCH_BITS_PER_SLOT
        assert block_of(last_two) == block_of(first_two_next)
    tail = 14 * PCCPCH_BITS_PER_SLOT + PCCPCH_BITS_PER_SLOT - 2
    assert block_of(tail) == STTD_BLOCKS_PER_FRAME  # past the last full block


def test_figure_8s_antenna2_mapping_is_the_alamouti_pair():
    """Figure 8 gives antenna 2 as <NOT b2, b3, b0, NOT b1>. Under §5.1.1.1's
    mapper that is (-conj(S1), conj(S0)) -- checked here by running the bit
    form through the mapper rather than by asserting the complex form."""
    for b in range(16):
        bits = np.array([(b >> k) & 1 for k in range(4)], dtype=np.uint8)
        s0, s1 = qpsk(bits)
        ant2_bits = np.array([1 - bits[2], bits[3], bits[0], 1 - bits[1]], dtype=np.uint8)
        got = qpsk(ant2_bits)
        assert got[0] == pytest.approx(-np.conj(s1))
        assert got[1] == pytest.approx(np.conj(s0))


def test_sttd_combining_inverts_sttd_encoding_exactly():
    rng = np.random.default_rng(8)
    bits = rng.integers(0, 2, PCCPCH_BITS_PER_FRAME).astype(np.uint8)
    s = qpsk(bits)[None, :]
    h1, h2 = 0.8 * np.exp(1j * 1.1), 0.6 * np.exp(-1j * 2.0)
    received = h1 * s + h2 * sttd_encode(s)
    a1 = np.full(s.shape, h1)
    a2 = np.full(s.shape, h2)
    scale = abs(h1) ** 2 + abs(h2) ** 2
    z = pccpch._equalise_sttd(received, a1, a2, scale)
    assert np.allclose(z[:, :-1], s[:, :-1], atol=1e-9)
    # The tail symbol is the one §5.3.3.3.1 does not STTD encode: it goes out
    # of both antennas unchanged, so it arrives through a1 + a2 and its soft
    # bits are weighted by |a1+a2|^2 / (|a1|^2+|a2|^2). Here the two paths
    # nearly cancel and the weight is 0.04 -- which is correct, and is exactly
    # the reliability information a soft-decision Viterbi decoder wants.
    weight = abs(h1 + h2) ** 2 / scale
    assert z[0, -1] == pytest.approx(weight * s[0, -1], rel=1e-9)
    assert weight < 0.1


def test_the_unencoded_tail_symbol_is_sent_from_both_antennas_unchanged():
    """§5.3.3.3.1: slot #14's last two bits are "transmitted with equal power
    from both the antennas", so the tail symbol's channel is a1 + a2."""
    s = np.array([[1 + 1j] * PCCPCH_SYMBOLS_PER_FRAME])
    assert sttd_encode(s)[0, -1] == s[0, -1]


def test_ignoring_sttd_on_an_sttd_cell_destroys_the_signal():
    """The reason STTD is implemented here rather than merely noted. Equalising
    with antenna 1 alone recovers S0 - (h2/h1) conj(S1), which with two
    comparable paths is not a degraded signal but a destroyed one."""
    ant1, ant2, _ = build_frames(4, 103, sttd=True)
    x = to_samples(ant1, ant2, h1=0.8 * np.exp(1j * 1.1), h2=0.9 * np.exp(-1j * 2.0))
    right = pccpch.extract(x, SPS, FS, 0.0, 0, 4, 103, force_sttd=True)
    wrong = pccpch.extract(x, SPS, FS, 0.0, 0, 4, 103, force_sttd=False)
    assert right.modulation_index > 0.95
    assert wrong.modulation_index < 0.6
    assert all(decode_bch(b)[1] for b in right.tti[0])
    assert not any(decode_bch(b)[1] for b in wrong.tti[0])


def test_sttd_is_detected_from_the_antenna2_cpich_power():
    ant1, ant2, _ = build_frames(4, 103, sttd=True)
    on = pccpch.extract(to_samples(ant1, ant2, h1=0.8, h2=0.7), SPS, FS, 0.0, 0, 4, 103)
    assert on.sttd.sttd is True
    assert on.sttd.antenna2_ratio_db > pccpch.STTD_ANTENNA2_GATE_DB

    ant1, ant2, _ = build_frames(4, 103, sttd=False)
    off = pccpch.extract(to_samples(ant1, ant2, h1=0.8), SPS, FS, 0.0, 0, 4, 103)
    assert off.sttd.sttd is False
    assert off.sttd.antenna2_ratio_db < pccpch.STTD_ANTENNA2_GATE_DB


@pytest.mark.parametrize("sttd,expected_a", [(True, +1), (False, -1)])
def test_the_sch_modulation_symbol_a_is_read_correctly(sttd, expected_a):
    """TS 25.211 §5.3.3.5: a = +1 when P-CCPCH is STTD encoded, -1 when not."""
    ant1, ant2, _ = build_frames(4, 103, sttd=sttd)
    h2 = 0.7 if sttd else 0.0
    r = pccpch.extract(to_samples(ant1, ant2, h1=0.8, h2=h2), SPS, FS, 0.0, 0, 4, 103)
    assert r.sttd.sch_symbol_a == expected_a
    assert abs(r.sttd.sch_alignment) > 0.9
    assert r.sttd.agrees is True


def test_the_sch_reading_and_the_cpich_ratio_can_legitimately_disagree():
    """A transmitter that STTD-encodes into an antenna 2 the receiver cannot
    hear. The SCH reports what the *cell* does; the antenna 2 CPICH power
    reports what *arrives*. Only the second is actionable, which is why it is
    the primary detector -- and the disagreement is surfaced, not resolved."""
    ant1, ant2, _ = build_frames(4, 103, sttd=True)
    r = pccpch.extract(to_samples(ant1, ant2, h1=0.8, h2=0.0), SPS, FS, 0.0, 0, 4, 103)
    assert r.sttd.sch_symbol_a == +1
    assert r.sttd.sttd is False
    assert r.sttd.agrees is False
    # And equalising on what arrives is the right call: it still decodes.
    assert all(decode_bch(b)[1] for b in r.tti[0])


def test_an_ambiguous_antenna2_ratio_emits_both_sttd_hypotheses():
    ant1, ant2, _ = build_frames(4, 103, sttd=True)
    ratio = 10 ** ((pccpch.STTD_ANTENNA2_GATE_DB - 1.5) / 20)
    r = pccpch.extract(to_samples(ant1, ant2, h1=0.8, h2=0.8 * ratio), SPS, FS, 0.0, 0, 4, 103)
    assert r.sttd.sttd is None
    assert r.frames_soft_alternate is not None
    assert r.tti_alternate is not None
    assert r.tti_alternate[0].shape == r.tti[0].shape


def test_the_sch_reading_uses_only_even_slots_so_tstd_cannot_flip_it():
    """TS 25.211 §5.3.3.5.1: under TSTD the SCH alternates antennas per slot.
    TSTD is optional in UTRAN and unknowable in advance, so a reading that
    used all slots would be at the mercy of a channel it never measured."""
    ant1, ant2, _ = build_frames(4, 103, sttd=False)
    x = to_samples(ant1, ant2, h1=0.8)
    baseline = pccpch.extract(x, SPS, FS, 0.0, 0, 4, 103)
    # Rebuild with the odd slots' SCH sent through a wildly different channel.
    chips = pccpch.to_chips(x, SPS, 0, 4, 0)
    for k in range(1, 4 * SLOTS_PER_FRAME, 2):
        lo = k * CHIPS_PER_SLOT
        chips[lo : lo + 256] *= -1j
    est = pccpch.estimate_channel(*pccpch.despread(chips, 103, 4)[:1], 4)
    a, cos = pccpch.read_sch_modulation_symbol(chips, est, 4)
    assert a == baseline.sttd.sch_symbol_a
    assert abs(cos) > 0.9


def test_a_dead_sch_abstains_rather_than_signing_noise():
    ant1, ant2, _ = build_frames(4, 103, sttd=False, sch_gain=0.0)
    r = pccpch.extract(to_samples(ant1, ant2, h1=0.8), SPS, FS, 0.0, 0, 4, 103)
    assert r.sttd.sch_symbol_a is None
    assert r.sttd.agrees is None


# ---------------------------------------------------------------------------
# The 20 ms TTI boundary
# ---------------------------------------------------------------------------


def test_both_tti_hypotheses_are_emitted():
    soft = np.arange(7 * PCCPCH_BITS_PER_FRAME, dtype=float).reshape(7, -1)
    tti = pccpch.tti_hypotheses(soft)
    assert set(tti) == {0, 1}
    assert tti[0].shape == (3, BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME)
    assert tti[1].shape == (3, BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME)
    assert np.array_equal(tti[0][0], soft[0:2])
    assert np.array_equal(tti[1][0], soft[1:3])


def test_only_the_correct_tti_hypothesis_decodes():
    """A 10 ms frame boundary does not determine the TTI. Guessing one and
    proceeding would make a wrong guess indistinguishable from a dead cell,
    so both go to Stage D and the CRC adjudicates."""
    ant1, ant2, blocks = build_frames(8, 103, sttd=False)
    x = to_samples(ant1, ant2, h1=0.8 * np.exp(1j * 1.1))
    r = pccpch.extract(x, SPS, FS, 0.0, 0, 8, 103)
    assert [decode_bch(b)[1] for b in r.tti[0]] == [True] * 4
    assert not any(decode_bch(b)[1] for b in r.tti[1])
    assert np.array_equal(decode_bch(r.tti[0][0])[0], blocks[0])


def test_a_capture_starting_mid_tti_decodes_on_the_other_hypothesis():
    ant1, ant2, blocks = build_frames(8, 103, sttd=False)
    x = to_samples(ant1, ant2, h1=0.8)
    # Start one radio frame late: the same signal, the other parity.
    r = pccpch.extract(x, SPS, FS, 0.0, CHIPS_PER_FRAME * SPS, 7, 103)
    assert not any(decode_bch(b)[1] for b in r.tti[0])
    assert [decode_bch(b)[1] for b in r.tti[1]] == [True] * 3
    assert np.array_equal(decode_bch(r.tti[1][0])[0], blocks[1])


# ---------------------------------------------------------------------------
# Whole-chain loopback -- last, per §7.4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sttd", [False, True])
def test_synthetic_loopback_recovers_every_transport_block(sttd):
    ant1, ant2, blocks = build_frames(12, 238, sttd=sttd)
    h2 = 0.55 * np.exp(-1j * 2.3) if sttd else 0.0
    x = to_samples(ant1, ant2, h1=0.75 * np.exp(1j * 0.4), h2=h2)
    r = pccpch.extract(x, SPS, FS, 0.0, 0, 12, 238)
    assert r.sttd.sttd is sttd
    assert r.frames_soft.shape == (12, PCCPCH_BITS_PER_FRAME)
    for i, block in enumerate(r.tti[0]):
        recovered, ok = decode_bch(block)
        assert ok
        assert np.array_equal(recovered, blocks[i])


def test_the_loopback_survives_a_residual_carrier_frequency_offset():
    """The channel window is short enough to track what Stage A leaves behind.
    200 Hz at 2.1 GHz is 1e-7 fractional -- an order of magnitude worse than
    Stage A's measured residual (docs/WCDMA_DECODER.md §3)."""
    ant1, ant2, blocks = build_frames(8, 103, sttd=False)
    x = to_samples(ant1, ant2, h1=0.8)
    k = np.arange(x.size)
    x = (x * np.exp(2j * np.pi * 200.0 * k / FS)).astype(np.complex64)
    r = pccpch.extract(x, SPS, FS, 0.0, 0, 8, 103)
    assert [decode_bch(b)[1] for b in r.tti[0]] == [True] * 4


def test_the_loopback_survives_noise_at_a_working_snr():
    ant1, ant2, blocks = build_frames(8, 103, sttd=False)
    x = to_samples(ant1, ant2, h1=0.8, snr_db=0.0, rng=np.random.default_rng(11))
    r = pccpch.extract(x, SPS, FS, 0.0, 0, 8, 103)
    assert r.modulation_index > 0.8
    assert [decode_bch(b)[1] for b in r.tti[0]] == [True] * 4


def test_a_wrong_scrambling_code_produces_noise_and_not_a_transport_block():
    ant1, ant2, _ = build_frames(8, 103, sttd=False)
    x = to_samples(ant1, ant2, h1=0.8)
    r = pccpch.extract(x, SPS, FS, 0.0, 0, 8, 104)
    assert r.modulation_index < 0.75
    assert not any(decode_bch(b)[1] for b in r.tti[0])
    assert not any(decode_bch(b)[1] for b in r.tti[1])


def test_pure_noise_produces_soft_bits_at_the_analytic_null():
    rng = np.random.default_rng(12)
    n = 8 * CHIPS_PER_FRAME * SPS
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    r = pccpch.extract(x, SPS, FS, 0.0, 0, 8, 103)
    assert r.modulation_index == pytest.approx(pccpch.NOISE_MODULATION_INDEX, abs=0.03)
    assert not any(decode_bch(b)[1] for b in r.tti[0])
    assert not any(decode_bch(b)[1] for b in r.tti[1])


def test_the_blanked_symbols_are_noise_while_the_data_symbols_are_not():
    """The measurement that shows TS 25.211 §5.3.3.3's Tx OFF is real rather
    than assumed: the same equalisation applied to the blanked symbols must
    land at the noise null."""
    ant1, ant2, _ = build_frames(8, 103, sttd=False)
    x = to_samples(ant1, ant2, h1=0.8)
    r = pccpch.extract(x, SPS, FS, 0.0, 0, 8, 103)
    assert r.modulation_index > 0.95
    # A known channel times a signal-free symbol: Gaussian, so 2/pi, not 1/2.
    assert r.sch_blank_modulation_index < 0.75
    assert r.sch_blank_ratio_db < -10.0
