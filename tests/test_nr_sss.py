# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage B — the SSS sequence, TS 38.211 §7.4.2.3.1.

The decisive test in this file is `test_matches_srsran_reference`, which
checks all 1008 sequences element for element against a dump from
`external/srsRAN_4G`. Everything else is self-consistency, and
docs/NR_DECODER.md §3.1 is explicit about what self-consistency is and is not
worth here: a wrong LFSR seed shifts m0 or m1 by a constant and yields a
sequence set that is still 336-way distinct, still has the same
cross-correlation floor, and still supports a detector that locks stably onto
the wrong PCI. Only the oracle can catch that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.nr.sync_signals import (
    n_id_from_pci,
    pci_from_n_id,
    pss_subcarrier_offsets_from_ssb_centre,
    sss_delay_from_pss_s,
    sss_sequence,
    sss_sequence_bank,
    sss_shifts,
    sss_subcarrier_offsets_from_ssb_centre,
    sss_x0_sequence,
    sss_x1_sequence,
    ssb_candidate_first_symbols,
    symbol_period_s,
)
from cellscan.model.nr_constants import (
    CP_EXTRA_LONG_SYMBOLS_PER_HALF_SUBFRAME,
    N_ID_1_COUNT,
    N_ID_2_VALUES,
    NR_PCI_MAX,
    SSB_N_SYMBOLS,
    SSS_LENGTH,
    SSS_M0_BLOCK,
)

REFERENCE = Path(__file__).parent / "data" / "nr" / "sss_srsran_reference.txt"


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------


def test_matches_srsran_reference():
    """All 1008 sequences, element for element, against srsRAN_4G.

    This is the only test here that can catch a wrong initial condition, and
    it is the reason the reference file is committed. Row order is
    3*N_ID1 + N_ID2, i.e. the row index is the PCI.
    """
    reference = np.loadtxt(REFERENCE)
    assert reference.shape == (N_ID_1_COUNT * len(N_ID_2_VALUES), SSS_LENGTH)
    for n_id_1 in range(N_ID_1_COUNT):
        for n_id_2 in N_ID_2_VALUES:
            row = reference[pci_from_n_id(n_id_1, n_id_2)]
            np.testing.assert_array_equal(
                sss_sequence(n_id_1, n_id_2), row,
                err_msg=f"N_ID1={n_id_1} N_ID2={n_id_2}",
            )


def test_reference_is_not_degenerate():
    """The oracle dump is real data, not 1008 rows of the same thing.

    `srsran_sss_nr_put()` *multiplies* into the grid, so an oracle that
    pre-filled the grid with zeros would emit 1008 identical zero rows and
    `test_matches_srsran_reference` would then be asserting nothing. Guarding
    the guard.
    """
    reference = np.loadtxt(REFERENCE)
    assert set(np.unique(reference)) == {-1.0, 1.0}
    assert len({r.tobytes() for r in reference}) == N_ID_1_COUNT * len(N_ID_2_VALUES)


# ---------------------------------------------------------------------------
# The shift formulas
# ---------------------------------------------------------------------------


def test_shift_formulas():
    """m0 = 15*floor(N_ID1/112) + 5*N_ID2 and m1 = N_ID1 mod 112."""
    assert sss_shifts(0, 0) == (0, 0)
    assert sss_shifts(0, 2) == (10, 0)
    assert sss_shifts(111, 1) == (5, 111)
    assert sss_shifts(112, 0) == (15, 0)
    assert sss_shifts(335, 2) == (40, 111)


def test_m0_never_needs_the_modulo():
    """The spec's `mod 127` on m0 is a no-op, and this is why it is safe.

    Largest m0 is 15*2 + 5*2 = 40. If a future edit made it wrap, this fails
    rather than silently changing 336 sequences.
    """
    assert max(
        sss_shifts(n1, n2)[0] for n1 in range(N_ID_1_COUNT) for n2 in N_ID_2_VALUES
    ) == 40


def test_m0_m1_is_a_bijection_onto_n_id_1():
    """(m0, m1) determines N_ID^(1) uniquely for a fixed N_ID^(2)."""
    for n_id_2 in N_ID_2_VALUES:
        pairs = {sss_shifts(n1, n_id_2) for n1 in range(N_ID_1_COUNT)}
        assert len(pairs) == N_ID_1_COUNT
        # Three m0 blocks of 112 m1 values each.
        assert len({m0 for m0, _ in pairs}) == N_ID_1_COUNT // SSS_M0_BLOCK
        assert len({m1 for _, m1 in pairs}) == SSS_M0_BLOCK


# ---------------------------------------------------------------------------
# The two m-sequences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_fn", [sss_x0_sequence, sss_x1_sequence])
def test_m_sequences_are_maximal_length(seq_fn):
    """127 distinct non-zero states — the defining property of an m-sequence.

    A wrong tap set usually gives a shorter period, so this has teeth against
    a mistyped polynomial (it has none at all against a wrong seed).
    """
    x = seq_fn()
    assert len(x) == SSS_LENGTH
    states = {tuple(x[i : i + 7]) for i in range(SSS_LENGTH)}
    assert len(states) == SSS_LENGTH
    assert (0,) * 7 not in states
    # A maximal-length binary sequence has 2^6 ones and 2^6 - 1 zeros.
    assert int(x.sum()) == 64


def test_x0_and_x1_are_a_preferred_pair():
    """x1 is x0 decimated by 57, which is what makes the SSS a Gold code.

    Not the same sequence at any cyclic shift — that is what would happen if
    both tap tuples were transcribed from the same clause line — and not
    reciprocals either, which is the relation this test originally asserted
    and which is false (the reciprocal of x^7 + x^4 + 1 is x^7 + x^3 + 1).

    The true relation is the *preferred pair* decimation d = 2^6 - 2^3 + 1 =
    57 for n = 7. Decimations in the same cyclotomic class (57 -> 114 -> 101
    -> 75 -> 23 -> ... doubling mod 127) give the same sequence up to a
    shift, so the search accepts any of them and reports d = 23. This is the
    structural reason the cross-correlation floor below is exactly 17.
    """
    x0, x1 = sss_x0_sequence(), sss_x1_sequence()
    assert not any(np.array_equal(x1, np.roll(x0, k)) for k in range(SSS_LENGTH))

    n = np.arange(SSS_LENGTH)
    found = [
        d
        for d in range(1, SSS_LENGTH)
        if np.gcd(d, SSS_LENGTH) == 1
        and any(
            np.array_equal(x1, np.roll(x0[(d * n) % SSS_LENGTH], k))
            for k in range(SSS_LENGTH)
        )
    ]
    # The whole cyclotomic class of 57 under doubling mod 127.
    expected = {(57 * 2**k) % SSS_LENGTH for k in range(7)}
    assert set(found) == expected
    assert 23 in expected


# ---------------------------------------------------------------------------
# The sequence set, as a set
# ---------------------------------------------------------------------------


def test_all_336_sequences_are_distinct():
    """Task 1's first assertion, for every N_ID^(2)."""
    for n_id_2 in N_ID_2_VALUES:
        bank = sss_sequence_bank(n_id_2)
        assert bank.shape == (N_ID_1_COUNT, SSS_LENGTH)
        assert len({row.tobytes() for row in bank}) == N_ID_1_COUNT


def test_all_1008_sequences_are_distinct():
    """And across N_ID^(2) too — 1008 PCIs, 1008 distinct sequences."""
    rows = {
        sss_sequence(n1, n2).tobytes()
        for n1 in range(N_ID_1_COUNT)
        for n2 in N_ID_2_VALUES
    }
    assert len(rows) == N_ID_1_COUNT * len(N_ID_2_VALUES)


def test_cross_correlation_floor_is_the_gold_bound():
    """Task 1's second assertion, and it lands exactly where it should.

    The SSS is a product of two m-sequences at independent shifts, i.e. a
    Gold-code construction of degree n = 7. For a *preferred pair* the
    periodic cross-correlation of a Gold family takes only the three values
    {-1, -1 - 2^((n+1)/2), -1 + 2^((n+1)/2)} = {-1, -17, 15}, so the floor is
    2^((n+1)/2) + 1 = **17** out of 127, or -17.5 dB.

    This is a genuine prediction rather than a measurement written down after
    the fact: it says x^7 + x^4 + 1 and x^7 + x + 1 form a preferred pair,
    which is a property of the *tap sets* and would break under a mistyped
    polynomial. The value 17 is asserted exactly, not as an upper bound.
    """
    n = 7
    bound = 2 ** ((n + 1) // 2) + 1
    assert bound == 17
    for n_id_2 in N_ID_2_VALUES:
        bank = sss_sequence_bank(n_id_2)
        gram = bank @ bank.T
        np.testing.assert_array_equal(np.diag(gram), SSS_LENGTH)
        off = gram[~np.eye(N_ID_1_COUNT, dtype=bool)]
        assert np.abs(off).max() == bound
        # The three-valued property itself: nothing outside {-1, -17, 15}.
        assert set(np.unique(off)) <= {-1.0, -17.0, 15.0}


def test_pss_and_sss_share_subcarriers():
    """Table 7.4.3.1-1 puts both on 56..182. The detector divides one by the
    other, so if this ever stops holding the channel estimate is misaligned."""
    np.testing.assert_array_equal(
        sss_subcarrier_offsets_from_ssb_centre(),
        pss_subcarrier_offsets_from_ssb_centre(),
    )


# ---------------------------------------------------------------------------
# PCI arithmetic — the range that is not LTE's
# ---------------------------------------------------------------------------


def test_pci_round_trips_over_the_whole_range():
    assert pci_from_n_id(0, 0) == 0
    assert pci_from_n_id(335, 2) == NR_PCI_MAX == 1007
    for pci in range(NR_PCI_MAX + 1):
        assert pci_from_n_id(*n_id_from_pci(pci)) == pci


def test_pci_rejects_out_of_range():
    with pytest.raises(ValueError, match="0..1007"):
        n_id_from_pci(1008)
    with pytest.raises(ValueError, match="0..1007"):
        n_id_from_pci(-1)
    with pytest.raises(ValueError, match=r"0\.\.335"):
        pci_from_n_id(336, 0)


def test_nr_pci_exceeds_the_lte_range():
    """504 through 1007 are legal NR PCIs and illegal LTE ones. This is the
    whole content of docs/NR_DECODER.md §3.4."""
    assert pci_from_n_id(168, 0) == 504
    assert NR_PCI_MAX > 503


# ---------------------------------------------------------------------------
# Symbol timing
# ---------------------------------------------------------------------------


def test_symbol_period_matches_the_subframe_arithmetic():
    """14*2^mu normal symbols plus two long prefixes fill 1 ms exactly.

    TS 38.211 §5.3.1. This checks 144/2048 against the only independent
    constraint available without a spec on disk: a subframe is 1 ms.
    """
    for scs_khz, mu in ((15, 0), (30, 1)):
        scs_hz = scs_khz * 1000.0
        n_symbols = 14 * 2**mu
        # The extra 16*kappa, expressed against this SCS's useful symbol.
        extra_s = 16 * 64 / (480000 * 4096)
        total = n_symbols * symbol_period_s(scs_hz) + 2 * extra_s
        assert total == pytest.approx(1e-3, rel=1e-12)


def test_sss_is_two_symbols_after_the_pss():
    for scs_khz, expected_us in ((15, 142.7083333), (30, 71.3541667)):
        assert sss_delay_from_pss_s(scs_khz * 1000.0) == pytest.approx(
            expected_us * 1e-6, rel=1e-6
        )


def test_no_ssb_symbol_carries_the_long_cyclic_prefix():
    """Why `symbol_period_s` may ignore the 16*kappa term.

    The long prefix goes on l = 0 and l = 7*2^mu of each half-subframe. No
    FR1 candidate SSB position places any of the block's four symbols on
    either, so all four symbols of every SSB are normal-CP and the PSS-to-SSS
    spacing is a clean two symbol periods. Asserted rather than assumed.
    """
    long_l = set(CP_EXTRA_LONG_SYMBOLS_PER_HALF_SUBFRAME)
    for case, mu in (("A", 0), ("B", 1), ("C", 1)):
        long_symbols = {0, 7 * 2**mu}
        assert long_symbols == {l * 2**mu for l in long_l}
        for centre in (2.6e9, 3.5e9):
            for first in ssb_candidate_first_symbols(case, centre):
                block = set(range(first, first + SSB_N_SYMBOLS))
                # Half-subframe is 7*2^mu symbols; reduce into it.
                in_half = {s % (7 * 2**mu) for s in block}
                assert 0 not in in_half, (case, centre, first)
