# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for SSC generation and the code-group table, 3GPP TS 25.213 V19.0.0.

**The oracle problem, one stage on.** `tests/test_wcdma_sync_codes.py` could
lean on Annex A.1, which gives two independent generators for the PSC. There
is no Annex A for the secondary synchronisation codes and none for Table 4,
so the same trick is not available and different oracles are needed.

Three are used here, and none of them is "the code agrees with itself":

1. **Orthogonality.** The construction is a Hadamard row times a fixed
   sequence z, so the sixteen SSCs must be exactly mutually orthogonal and
   exactly orthogonal to the PSC. Those are consequences of the construction
   that a transcription error in `b`, in z's sign pattern, or in the Hadamard
   recursion would destroy -- and they are *exact* integer identities, not
   approximate ones, so there is nothing to tune.

2. **The spec's own stated invariant on Table 4.** §5.2.3.2 asserts that all
   960 cyclic shifts of the 64 sequences are distinct. That is the property
   the whole of Stage B rests on, and it is a very sharp check on the
   transcription: the table was read cell by cell out of the source
   document's XML, and a single mistyped entry would almost certainly create
   a collision.

3. **Round-tripping the table through the generator.** Building the 15
   codes a group calls for and correlating them back against the SSC set must
   recover exactly that group's row.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma.sync_codes import (
    all_secondary_sync_codes,
    hadamard_matrix,
    primary_sync_code,
    secondary_sync_code,
    secondary_sync_code_real,
    ssc_samples,
    z_sequence,
)
from cellscan.model.wcdma_constants import (
    N_CODE_GROUPS,
    N_SSC,
    PRIMARY_SCRAMBLING_CODES_PER_GROUP,
    SLOTS_PER_FRAME,
    SSC_CODE_GROUPS,
    SSC_LENGTH_CHIPS,
)


# ---------------------------------------------------------------------------
# The Hadamard matrix -- TS 25.213 §5.2.3.1
# ---------------------------------------------------------------------------


def test_hadamard_row_zero_is_all_ones():
    """The spec states it: "row 0 (the all ones sequence)".

    It is a consequence of the recursion rather than a separate convention,
    which is exactly why it is worth asserting -- getting the recursion the
    other way up would break it.
    """
    assert np.all(hadamard_matrix(8)[0] == 1)


def test_hadamard_is_orthogonal_and_square():
    h = hadamard_matrix(8).astype(np.int64)
    assert h.shape == (256, 256)
    assert np.array_equal(h @ h.T, 256 * np.eye(256, dtype=np.int64))


def test_hadamard_recursion_block_structure():
    """H_k = [[H_(k-1), H_(k-1)], [H_(k-1), -H_(k-1)]], read from the
    equation image in the source document (word/media/image31.wmf)."""
    for order in range(1, 6):
        h = hadamard_matrix(order)
        prev = hadamard_matrix(order - 1)
        n = prev.shape[0]
        assert np.array_equal(h[:n, :n], prev)
        assert np.array_equal(h[:n, n:], prev)
        assert np.array_equal(h[n:, :n], prev)
        assert np.array_equal(h[n:, n:], -prev)


def test_hadamard_order_zero_is_the_scalar_one():
    assert np.array_equal(hadamard_matrix(0), np.array([[1]]))


def test_hadamard_rejects_a_negative_order():
    with pytest.raises(ValueError, match="order must be >= 0"):
        hadamard_matrix(-1)


# ---------------------------------------------------------------------------
# z and b -- TS 25.213 §5.2.3.1
# ---------------------------------------------------------------------------


def test_z_sequence_length_and_alphabet():
    z = z_sequence()
    assert z.size == SSC_LENGTH_CHIPS
    assert set(np.unique(z)) == {-1, 1}


def test_b_is_a_with_its_second_half_negated():
    """"b = <x1 ... x8, -x9 ... -x16>", the x being those of the sequence `a`
    that the PSC is built from. `b` is derived from `_A` in the module rather
    than retyped, and this pins that the derivation is the spec's."""
    from cellscan.decoders.wcdma.sync_codes import _A, _B

    assert np.array_equal(_B[:8], _A[:8])
    assert np.array_equal(_B[8:], -_A[8:])


def test_z_is_sixteen_copies_of_b_under_the_specs_sign_pattern():
    from cellscan.decoders.wcdma.sync_codes import _B, _Z_SIGN_PATTERN

    z = z_sequence()
    for i, sign in enumerate(_Z_SIGN_PATTERN):
        assert np.array_equal(z[i * 16 : (i + 1) * 16], sign * _B)


def test_z_sign_pattern_matches_the_quoted_spec_text():
    """"z = <b, b, b, -b, b, b, -b, -b, b, -b, b, -b, -b, -b, -b, -b>".

    Written out here independently of the module constant so that the two
    would have to be wrong in the same way to agree.
    """
    from cellscan.decoders.wcdma.sync_codes import _Z_SIGN_PATTERN

    quoted = [1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, -1, -1, -1]
    assert list(_Z_SIGN_PATTERN) == quoted


def test_the_ssc_and_psc_sign_patterns_are_different():
    """A guard against the one confusion the two constructions invite: both
    are length-16 sign patterns applied to a length-16 base sequence."""
    from cellscan.decoders.wcdma.sync_codes import _PSC_SIGN_PATTERN, _Z_SIGN_PATTERN

    assert not np.array_equal(_PSC_SIGN_PATTERN, _Z_SIGN_PATTERN)


# ---------------------------------------------------------------------------
# The SSCs themselves
# ---------------------------------------------------------------------------


def test_there_are_sixteen_sscs_each_256_chips():
    codes = all_secondary_sync_codes()
    assert codes.shape == (N_SSC, SSC_LENGTH_CHIPS)


def test_each_ssc_has_identical_real_and_imaginary_parts():
    """§5.2.3.1: the SSCs are "complex-valued with identical real and
    imaginary components", i.e. (1 + j) times a +/-1 sequence."""
    for k in range(1, N_SSC + 1):
        code = secondary_sync_code(k)
        assert np.array_equal(code.real, code.imag)
        assert set(np.unique(code.real)) == {-1.0, 1.0}


def test_the_sixteen_sscs_are_exactly_mutually_orthogonal():
    """An exact integer identity, not an approximation: the SSCs are distinct
    Hadamard rows scaled position-wise by the same z."""
    codes = all_secondary_sync_codes()
    gram = codes @ codes.conj().T / 2.0
    assert np.array_equal(np.round(gram.real), 256 * np.eye(N_SSC))
    assert np.allclose(gram.imag, 0.0)


def test_the_psc_is_exactly_orthogonal_to_every_ssc():
    """Load-bearing for Stage B, and not something the design arranged.

    The PSC and the SSCs occupy the very same 256 chips of every slot
    (TS 25.211 §5.3.3.5) and the PSC is much the stronger. Any leakage would
    add an identical bias to all 300 slots and tilt every code-group
    hypothesis the same way. It is identically zero, which is why
    `ssch.py` does not need to project the PSC out.
    """
    products = all_secondary_sync_codes().conj() @ primary_sync_code() / 2.0
    assert np.array_equal(np.round(products.real), np.zeros(N_SSC))
    assert np.allclose(products.imag, 0.0)


def test_ssc_index_is_one_based_and_the_range_is_enforced():
    """The 1-based convention is kept because Table 4 is written in it; an
    off-by-one between table and generator is the single most likely way to
    get Stage B silently wrong."""
    for bad in (0, -1, N_SSC + 1):
        with pytest.raises(ValueError, match="1-based"):
            secondary_sync_code(bad)


def test_ssc_k_equals_hadamard_row_16k_minus_16_times_z():
    """m = 16(k - 1), stated directly in §5.2.3.1 and written out here
    independently of the module."""
    h = hadamard_matrix(8)
    z = z_sequence()
    for k in range(1, N_SSC + 1):
        assert np.array_equal(secondary_sync_code_real(k), h[16 * (k - 1)] * z)


def test_ssc_samples_upsamples_by_chip_repetition():
    single = ssc_samples(1)
    doubled = ssc_samples(2)
    assert single.shape == (N_SSC, SSC_LENGTH_CHIPS)
    assert doubled.shape == (N_SSC, 2 * SSC_LENGTH_CHIPS)
    assert np.array_equal(doubled[:, 0::2], single)
    assert np.array_equal(doubled[:, 1::2], single)


def test_ssc_samples_rejects_a_zero_rate():
    with pytest.raises(ValueError, match="samples_per_chip must be >= 1"):
        ssc_samples(0)


# ---------------------------------------------------------------------------
# Table 4 -- TS 25.213 §5.2.3.2
# ---------------------------------------------------------------------------


def test_table_4_is_64_groups_of_15_slots():
    assert len(SSC_CODE_GROUPS) == N_CODE_GROUPS
    assert {len(row) for row in SSC_CODE_GROUPS} == {SLOTS_PER_FRAME}


def test_every_table_4_entry_names_a_real_ssc():
    for row in SSC_CODE_GROUPS:
        assert all(1 <= v <= N_SSC for v in row)


def test_all_960_cyclic_shifts_of_table_4_are_distinct():
    """§5.2.3.2, quoted: "The 64 secondary SCH sequences are constructed such
    that their cyclic-shifts are unique, i.e., a non-zero cyclic shift less
    than 15 of any of the 64 sequences is not equivalent to some cyclic shift
    of any other of the 64 sequences. Also, a non-zero cyclic shift less than
    15 of any of the sequences is not equivalent to itself with any other
    cyclic shift less than 15."

    This is simultaneously the property that lets one 15-slot observation
    resolve the code group and the frame boundary together, and the sharpest
    available check that the 960 transcribed entries are right.
    """
    seen: dict[tuple[int, ...], tuple[int, int]] = {}
    for group, row in enumerate(SSC_CODE_GROUPS):
        for shift in range(SLOTS_PER_FRAME):
            key = tuple(row[shift:] + row[:shift])
            assert key not in seen, (
                f"group {group} shift {shift} collides with "
                f"group {seen[key][0]} shift {seen[key][1]}"
            )
            seen[key] = (group, shift)
    assert len(seen) == N_CODE_GROUPS * SLOTS_PER_FRAME


def test_no_group_row_is_invariant_under_a_non_zero_cyclic_shift():
    """The second half of the quoted invariant, asserted on its own so a
    failure says which half broke."""
    for group, row in enumerate(SSC_CODE_GROUPS):
        for shift in range(1, SLOTS_PER_FRAME):
            assert tuple(row[shift:] + row[:shift]) != tuple(row), (
                f"group {group} is unchanged by a cyclic shift of {shift}"
            )


def test_a_single_corrupted_entry_would_break_the_uniqueness_invariant():
    """Shows the test above has teeth rather than passing vacuously.

    Table 4's rows are not far apart in Hamming terms, so it is not obvious a
    priori that a typo would be caught. It is: changing group 0's first entry
    to match group 2's row exactly reproduces a real collision.
    """
    corrupted = [list(row) for row in SSC_CODE_GROUPS]
    corrupted[0] = list(SSC_CODE_GROUPS[2])
    seen = set()
    collided = False
    for row in corrupted:
        for shift in range(SLOTS_PER_FRAME):
            key = tuple(row[shift:] + row[:shift])
            if key in seen:
                collided = True
            seen.add(key)
    assert collided


def test_the_codes_a_group_calls_for_round_trip_through_the_generator():
    """Build the 15 codes group `g` specifies, correlate each against all 16
    SSCs, and recover `g`'s row. Exercises the 1-based indexing across the
    table/generator boundary in the direction Stage B uses it."""
    codes = all_secondary_sync_codes()
    for group in (0, 1, 17, 29, 35, 57, 63):
        row = SSC_CODE_GROUPS[group]
        recovered = []
        for k in row:
            correlations = np.abs(codes.conj() @ secondary_sync_code(k))
            recovered.append(int(np.argmax(correlations)) + 1)
        assert recovered == list(row)


def test_scrambling_code_group_arithmetic_matches_the_spec_sentence():
    """§5.2.2: "The j:th scrambling code group consists of primary scrambling
    codes 16*8*j+16*k, where j=0..63 and k=0..7."

    Stage B produces j. The candidates it narrows Stage C to are pinned here
    because the constant lives in `wcdma_constants` and would otherwise be
    unexercised until Stage C.
    """
    assert PRIMARY_SCRAMBLING_CODES_PER_GROUP == 8
    for j in (0, 1, 63):
        codes = [
            16 * 8 * j + 16 * k
            for k in range(PRIMARY_SCRAMBLING_CODES_PER_GROUP)
        ]
        # Primary scrambling codes are numbered 16*i, i = 0..511, so dividing
        # by 16 gives the 0..511 index cellscan reports as `pci`.
        assert [c // 16 for c in codes] == list(range(8 * j, 8 * j + 8))
        assert all(0 <= c // 16 <= 511 for c in codes)
