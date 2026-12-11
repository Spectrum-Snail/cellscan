# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for downlink scrambling code generation, 3GPP TS 25.213 V19.0.0 §5.2.2.

**The oracle problem, a third time.** `tests/test_wcdma_sync_codes.py` could
lean on Annex A.1's two alternative PSC generators, and
`tests/test_wcdma_ssc.py` on exact orthogonality plus the spec's own stated
cyclic-shift invariant on Table 4. Neither is available here: there is no
alternative construction for the Gold codes and no stated invariant to check
a transcription against.

What is available is that **x and y are required to be m-sequences**, and an
m-sequence is an extremely rigid object. A degree-18 primitive polynomial
gives a sequence with period exactly 2^18 - 1, perfect balance, and -- the
sharp one -- an autocorrelation of exactly -1 at *every* non-zero shift, all
262142 of them. A single mistyped tap gives a reducible or non-primitive
polynomial, and every one of those properties collapses at once. These are
exact integer identities with nothing to tune.

The fourth oracle is the signal, and it is the strongest of all: a wrong
generator despreads nothing, so the live fixtures in
`tests/test_wcdma_cpich.py` -- three carriers, nine captures, the same
scrambling codes every time, and each one landing inside the code group
Stage B derived independently from a completely different channel -- are
end-to-end evidence that this module is right.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma.scrambling import (
    codes_in_group,
    gold_sequence,
    group_of_code,
    primary_scrambling_code,
    scrambling_code,
    x_sequence,
    y_sequence,
)
from cellscan.model.wcdma_constants import (
    CHIPS_PER_FRAME,
    N_CODE_GROUPS,
    N_PRIMARY_SCRAMBLING_CODES,
    PRIMARY_SCRAMBLING_CODE_STRIDE,
    PRIMARY_SCRAMBLING_CODES_PER_GROUP,
    SCRAMBLING_CODE_DEGREE,
    SCRAMBLING_CODE_PERIOD,
    SCRAMBLING_Q_BRANCH_OFFSET,
)

N = SCRAMBLING_CODE_PERIOD


# ---------------------------------------------------------------------------
# The two m-sequences
# ---------------------------------------------------------------------------


def test_the_period_is_two_to_the_eighteen_minus_one():
    assert N == 262_143
    assert x_sequence().size == N
    assert y_sequence().size == N


@pytest.mark.parametrize("name", ["x", "y"])
def test_initial_conditions_are_the_specs(name):
    """§5.2.2: "x is constructed with x(0)=1, x(1)=x(2)=...=x(16)=x(17)=0"
    and "y(0)=y(1)=...=y(16)=y(17)=1"."""
    if name == "x":
        head = x_sequence()[:SCRAMBLING_CODE_DEGREE]
        assert head[0] == 1
        assert np.all(head[1:] == 0)
    else:
        assert np.all(y_sequence()[:SCRAMBLING_CODE_DEGREE] == 1)


@pytest.mark.parametrize(
    "name,taps", [("x", (7, 0)), ("y", (10, 7, 5, 0))]
)
def test_the_recursion_holds_at_every_interior_index(name, taps):
    """`x(i+18) = x(i+7) + x(i)` and
    `y(i+18) = y(i+10)+y(i+7)+y(i+5)+y(i)`, both modulo 2, written out here
    independently of the module's tap constants."""
    seq = x_sequence() if name == "x" else y_sequence()
    idx = np.arange(N - SCRAMBLING_CODE_DEGREE)
    acc = np.zeros(idx.size, dtype=np.uint8)
    for tap in taps:
        acc ^= seq[idx + tap]
    assert np.array_equal(acc, seq[idx + SCRAMBLING_CODE_DEGREE])


@pytest.mark.parametrize("name", ["x", "y"])
def test_each_sequence_is_balanced(name):
    """An m-sequence of degree n has 2^(n-1) ones and 2^(n-1) - 1 zeros."""
    seq = x_sequence() if name == "x" else y_sequence()
    assert int(seq.sum()) == 2 ** (SCRAMBLING_CODE_DEGREE - 1)
    assert int((seq == 0).sum()) == 2 ** (SCRAMBLING_CODE_DEGREE - 1) - 1


@pytest.mark.parametrize("name", ["x", "y"])
def test_no_proper_divisor_of_the_period_is_a_period(name):
    """Primitivity, checked directly. A non-primitive polynomial would give a
    sequence repeating at some proper divisor of 2^18 - 1
    (262143 = 3^3 x 7 x 19 x 73), and this rules every one of them out."""
    seq = x_sequence() if name == "x" else y_sequence()
    divisors = [d for d in range(1, N) if N % d == 0]
    assert divisors, "expected 262143 to be composite"
    for d in divisors:
        assert not np.array_equal(np.roll(seq, -d), seq), (
            f"{name} repeats with period {d}, so its polynomial is not primitive"
        )


@pytest.mark.parametrize("name", ["x", "y"])
@pytest.mark.parametrize("shift", [1, 2, 7, 18, 1000, 131_072, 262_142])
def test_autocorrelation_is_minus_one_at_every_non_zero_shift(name, shift):
    """The two-level autocorrelation that defines an m-sequence, and the
    sharpest check in this file.

    In +/-1 form, an m-sequence correlated against any non-zero cyclic shift
    of itself sums to exactly -1, every time, for all 262142 shifts. Nothing
    but a genuine m-sequence does this: a single wrong tap destroys it
    completely, and it is an exact integer so there is no tolerance to argue
    about.
    """
    seq = x_sequence() if name == "x" else y_sequence()
    signed = 1.0 - 2.0 * seq.astype(np.float64)
    assert int(round(float(np.dot(signed, np.roll(signed, -shift))))) == -1


def test_autocorrelation_at_zero_shift_is_the_full_length():
    signed = 1.0 - 2.0 * x_sequence().astype(np.float64)
    assert int(round(float(np.dot(signed, signed)))) == N


# ---------------------------------------------------------------------------
# Gold codes and the complex scrambling code
# ---------------------------------------------------------------------------


def test_gold_sequence_is_x_shifted_xor_y():
    """zn(i) = x((i+n) mod (2^18 - 1)) + y(i) mod 2, written out directly."""
    x, y = x_sequence(), y_sequence()
    for n in (0, 1, 16, 4096, 262_141):
        expected = np.array(
            [x[(i + n) % N] ^ y[i] for i in range(500)], dtype=np.uint8
        )
        assert np.array_equal(gold_sequence(n)[:500], expected)


def test_gold_sequence_zero_is_x_xor_y():
    assert np.array_equal(gold_sequence(0), x_sequence() ^ y_sequence())


def test_scrambling_code_chips_are_plus_or_minus_one_on_both_branches():
    """Sdl,n(i) = Zn(i) + j Zn(...), and Zn is +/-1, so every chip has
    squared magnitude 2. `cpich.py` divides by 2 on descrambling because of
    exactly this."""
    code = scrambling_code(16 * 37)
    assert code.size == CHIPS_PER_FRAME
    assert set(np.unique(code.real)) == {-1.0, 1.0}
    assert set(np.unique(code.imag)) == {-1.0, 1.0}
    assert np.allclose(np.abs(code) ** 2, 2.0)


def test_the_quadrature_branch_is_the_in_phase_branch_shifted_by_131072():
    """"Sdl,n(i) = Zn(i) + j Zn((i+131072) modulo (2^18-1))". 131072 is quoted
    from the spec rather than derived as 2^17."""
    assert SCRAMBLING_Q_BRANCH_OFFSET == 131_072
    n = 16 * 5
    z = gold_sequence(n)
    code = scrambling_code(n, 1000)
    expected = 1.0 - 2.0 * np.array(
        [z[(i + SCRAMBLING_Q_BRANCH_OFFSET) % N] for i in range(1000)],
        dtype=np.float64,
    )
    assert np.array_equal(code.imag, expected)


def test_the_real_valued_transform_maps_zero_to_plus_one():
    """Zn(i) = +1 if zn(i) = 0, -1 if zn(i) = 1 -- read from the equation
    image in the source document (word/media/image29.wmf), not recalled. The
    opposite convention would negate every code, which would be invisible in
    a power measurement and so would never be caught downstream."""
    n = 16 * 11
    z = gold_sequence(n)[:2000]
    real = scrambling_code(n, 2000).real
    assert np.all(real[z == 0] == 1.0)
    assert np.all(real[z == 1] == -1.0)


def test_a_scrambling_code_is_one_radio_frame_long_by_default():
    """"The scrambling codes are repeated for every 10 ms radio frame", and
    the spec defines Sdl,n only for i = 0..38399."""
    assert scrambling_code(0).size == CHIPS_PER_FRAME == 38_400


def test_lengths_beyond_one_frame_are_refused():
    with pytest.raises(ValueError, match="length must be"):
        scrambling_code(0, CHIPS_PER_FRAME + 1)


# ---------------------------------------------------------------------------
# The 512 primary scrambling codes
# ---------------------------------------------------------------------------


def test_primary_scrambling_code_index_is_multiplied_by_sixteen():
    """§5.2.2: "The primary scrambling codes consist of scrambling codes
    n=16*i where i=0...511." The factor of 16 lives in one function so that
    no caller can pass a raw n where a primary index is meant."""
    assert PRIMARY_SCRAMBLING_CODE_STRIDE == 16
    for index in (0, 1, 139, 511):
        assert np.array_equal(
            primary_scrambling_code(index, 4096), scrambling_code(16 * index, 4096)
        )


def test_the_512_primary_codes_are_all_distinct():
    codes = [primary_scrambling_code(i, 2048).tobytes() for i in range(512)]
    assert len(set(codes)) == N_PRIMARY_SCRAMBLING_CODES


def test_the_primary_codes_are_mutually_near_orthogonal():
    """Not exactly orthogonal -- Gold codes are not -- but far enough that
    descrambling with a wrong code applies no processing gain, which is the
    entire basis of Stage C's detector."""
    codes = np.stack([primary_scrambling_code(i, 4096) for i in range(0, 512, 8)])
    gram = codes @ codes.conj().T / (2 * 4096)
    off_diagonal = np.abs(gram - np.diag(np.diag(gram)))
    assert np.allclose(gram.real.diagonal(), 1.0)
    assert off_diagonal.max() < 0.15


def test_out_of_range_primary_indices_are_refused():
    for bad in (-1, N_PRIMARY_SCRAMBLING_CODES):
        with pytest.raises(ValueError, match="primary scrambling code index"):
            primary_scrambling_code(bad)


# ---------------------------------------------------------------------------
# Code groups -- the join between Stage B and Stage C
# ---------------------------------------------------------------------------


def test_a_code_group_holds_eight_consecutive_primary_indices():
    """§5.2.2: "The j:th scrambling code group consists of primary scrambling
    codes 16*8*j+16*k, where j=0..63 and k=0..7", i.e. primary indices
    8j..8j+7. This is exactly what Stage B buys: 8 candidates, not 512."""
    assert codes_in_group(0) == list(range(0, 8))
    assert codes_in_group(17) == list(range(136, 144))
    assert codes_in_group(63) == list(range(504, 512))
    for group in range(N_CODE_GROUPS):
        assert len(codes_in_group(group)) == PRIMARY_SCRAMBLING_CODES_PER_GROUP


def test_the_groups_partition_all_512_codes():
    seen: list[int] = []
    for group in range(N_CODE_GROUPS):
        seen.extend(codes_in_group(group))
    assert sorted(seen) == list(range(N_PRIMARY_SCRAMBLING_CODES))


def test_group_of_code_inverts_codes_in_group():
    """The direction Stage C checks itself in: a CPICH winner found by
    searching all 512 codes must land in the group the secondary SCH named."""
    for group in range(N_CODE_GROUPS):
        for index in codes_in_group(group):
            assert group_of_code(index) == group


def test_the_live_scrambling_codes_fall_in_the_live_code_groups():
    """The Stage B / Stage C join on this session's actual results, pinned so
    that a change to either convention breaks visibly.

    Stage B read these code groups off the secondary SCH; Stage C found these
    scrambling codes on CPICH by searching all 512. Nothing links the two but
    the arithmetic of §5.2.2.
    """
    for code, group in ((139, 17), (14, 1), (238, 29), (103, 12), (284, 35),
                        (458, 57), (410, 51)):
        assert group_of_code(code) == group
        assert code in codes_in_group(group)


def test_out_of_range_groups_are_refused():
    for bad in (-1, N_CODE_GROUPS):
        with pytest.raises(ValueError, match="code group must be"):
            codes_in_group(bad)
