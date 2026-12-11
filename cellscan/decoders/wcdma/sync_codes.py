# SPDX-License-Identifier: AGPL-3.0-or-later
"""WCDMA synchronisation code generation, from 3GPP TS 25.213 V19.0.0 §5.2.3.1.

Everything here is a pure function of no input but the specification, so it
is fully testable without hardware (CLAUDE.md §5) and the tests can use the
spec's own alternative constructions as oracles rather than this module's
own output.

**Why three implementations of one sequence.** TS 25.213 defines the primary
synchronisation code normatively in §5.2.3.1 and then gives two informative
alternative generators in Annex A. A test that merely asserted "length 256,
values in {-1, +1}" would pass against a completely wrong sequence, and there
is no reference implementation to check against (docs/ROADMAP.md M12: no
maintained open-source WCDMA receiver exists). The Annex A constructions are
independent enough -- different recursions, different intermediate objects --
that agreement between all three is real evidence the transcription is right.
`primary_sync_code()` is the one callers should use; the other two exist to
be compared against it in tests/test_wcdma_sync_codes.py.

The SSC generation in the second half of §5.2.3.1 is Stage B and is below.
It has no Annex A alternative construction to be checked against, so the
oracles used for it are different in kind and are described where the
functions are defined and in tests/test_wcdma_ssc.py.
"""

from __future__ import annotations

import numpy as np

from cellscan.model.wcdma_constants import (
    N_SSC,
    PSC_LENGTH_CHIPS,
    SSC_LENGTH_CHIPS,
)

# TS 25.213 V19.0.0 §5.2.3.1, quoted verbatim:
#   "a = <x1, x2, x3, ..., x16> = <1, 1, 1, 1, 1, 1, -1, -1, 1, -1, 1, -1,
#    1, -1, -1, 1>"
_A = np.array(
    [1, 1, 1, 1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1],
    dtype=np.int8,
)

# TS 25.213 V19.0.0 §5.2.3.1, the sign pattern applied to `a`, quoted from:
#   "Cpsc = (1 + j) x <a, a, a, -a, -a, a, -a, -a, a, a, a, -a, a, -a, a, a>"
# "where the leftmost chip in the sequence corresponds to the chip
# transmitted first in time" -- so index 0 of the returned array is the
# first chip on air, which is what the correlator assumes.
_PSC_SIGN_PATTERN = np.array(
    [1, 1, 1, -1, -1, 1, -1, -1, 1, 1, 1, -1, 1, -1, 1, 1],
    dtype=np.int8,
)


def primary_sync_code_real() -> np.ndarray:
    """The PSC in real-valued (+/-1) representation, 256 chips.

    This is the `y` that TS 25.213 Annex A refers to as "the generalised
    hierarchical Golay sequences for the PSC described in 5.2.3.1 ...
    (in real valued representation)". The complex PSC is (1 + j) times this.
    """
    return np.concatenate([s * _A for s in _PSC_SIGN_PATTERN]).astype(np.int8)


def primary_sync_code() -> np.ndarray:
    """The complex primary synchronisation code Cpsc, 256 chips.

    TS 25.213 §5.2.3.1: "complex-valued sequence with identical real and
    imaginary components", i.e. Cpsc = (1 + j) * y. Identical in every UMTS
    FDD cell -- there are no cell-specific parameters, which is exactly why
    it is usable as an existence test (docs/ROADMAP.md M12 Stage A).
    """
    y = primary_sync_code_real().astype(np.complex128)
    return (1.0 + 1.0j) * y


def _golay_complementary(delays: list[int], weights: list[int]) -> np.ndarray:
    """Golay complementary sequence from TS 25.213 Annex A.1's recursion.

        a0(k) = delta(k) and b0(k) = delta(k);
        an(k) = a(n-1)(k) + W(n) * b(n-1)(k - D(n));
        bn(k) = a(n-1)(k) - W(n) * b(n-1)(k - D(n));
        k = 0 ... 2**N - 1;  n = 1 ... N

    The wanted sequence is `an` at n = N. Terms with k - D(n) < 0 are zero,
    the sequences being defined only for non-negative k.
    """
    if len(delays) != len(weights):
        raise ValueError("delay and weight matrices must be the same length")
    n_stages = len(delays)
    length = 2**n_stages

    a_prev = np.zeros(length, dtype=np.int64)
    b_prev = np.zeros(length, dtype=np.int64)
    a_prev[0] = 1  # delta(k)
    b_prev[0] = 1

    for delay, weight in zip(delays, weights):
        shifted = np.zeros(length, dtype=np.int64)
        if delay < length:
            shifted[delay:] = b_prev[: length - delay]
        a_prev, b_prev = a_prev + weight * shifted, a_prev - weight * shifted

    return a_prev


def primary_sync_code_annex_a_method_1() -> np.ndarray:
    """PSC via TS 25.213 Annex A.1 Method 1 -- the hierarchical construction.

        y(i) = x2(i mod n2) * x1(i div n2),  i = 0 ... (n1*n2) - 1

    with n1 = n2 = 16, x1 the length-16 Golay complementary sequence from
    delay matrix D(1) = [8, 4, 1, 2] and weight matrix W(1) = [1, -1, 1, 1],
    and x2 itself a generalised hierarchical sequence

        x2(i) = x4(i mod s + s*(i div (s*n3))) * x3((i div s) mod n3)

    with s = 2 and x3 = x4 the length-4 Golay complementary sequence from
    D(3) = D(4) = [1, 2], W(3) = W(4) = [1, 1].
    """
    x1 = _golay_complementary([8, 4, 1, 2], [1, -1, 1, 1])  # length 16
    x3 = _golay_complementary([1, 2], [1, 1])  # length 4
    x4 = x3  # "x3 and x4 are defined to be identical"

    s = 2
    n3 = n4 = x3.size
    x2 = np.array(
        [
            x4[(i % s) + s * (i // (s * n3))] * x3[(i // s) % n3]
            for i in range(n3 * n4)
        ],
        dtype=np.int64,
    )

    n1 = x1.size
    n2 = x2.size
    return np.array(
        [x2[i % n2] * x1[i // n2] for i in range(n1 * n2)], dtype=np.int8
    )


def primary_sync_code_annex_a_method_2() -> np.ndarray:
    """PSC via TS 25.213 Annex A.1 Method 2 -- a *pruned* Golay sequence.

    Same recursion as `_golay_complementary`, with N(0) = 8,
    D = [128, 64, 16, 32, 8, 1, 4, 2], W = [1, -1, 1, 1, 1, 1, 1, 1], plus
    the spec's step (d): "For n = 4, 6, set b4(k) = a4(k), b6(k) = a6(k)"
    -- the pruning, applied after those stages are computed. That extra step
    is why this cannot reuse `_golay_complementary` directly.
    """
    delays = [128, 64, 16, 32, 8, 1, 4, 2]
    weights = [1, -1, 1, 1, 1, 1, 1, 1]
    n_stages = len(delays)
    length = 2**n_stages  # 256

    a_prev = np.zeros(length, dtype=np.int64)
    b_prev = np.zeros(length, dtype=np.int64)
    a_prev[0] = 1
    b_prev[0] = 1

    for stage, (delay, weight) in enumerate(zip(delays, weights), start=1):
        shifted = np.zeros(length, dtype=np.int64)
        if delay < length:
            shifted[delay:] = b_prev[: length - delay]
        a_n = a_prev + weight * shifted
        b_n = a_prev - weight * shifted
        if stage in (4, 6):  # step (d)
            b_n = a_n.copy()
        a_prev, b_prev = a_n, b_n

    return a_prev.astype(np.int8)


def psc_samples(samples_per_chip: int) -> np.ndarray:
    """The complex PSC upsampled by chip repetition to `samples_per_chip`.

    A rectangular hold, not a root-raised-cosine pulse shape. The spike
    correlator uses this deliberately: matched filtering against the true
    RRC pulse (TS 25.101 §6.8.1) would gain a little SNR, but it adds a
    second thing that can be wrong to a test whose whole purpose is to
    answer "is there a carrier here at all". Stage C can revisit it.
    """
    if samples_per_chip < 1:
        raise ValueError(f"samples_per_chip must be >= 1, got {samples_per_chip}")
    psc = primary_sync_code()
    if samples_per_chip == 1:
        return psc
    return np.repeat(psc, samples_per_chip)


# ---------------------------------------------------------------------------
# Secondary synchronisation codes -- TS 25.213 V19.0.0 §5.2.3.1, second half
# ---------------------------------------------------------------------------

# "b = <x1, x2, x3, x4, x5, x6, x7, x8, -x9, -x10, -x11, -x12, -x13, -x14,
#  -x15, -x16> and x1, x2, ..., x15, x16, are same as in the definition of the
# sequence a above." So `b` is `a` with its second half negated -- derived
# from _A rather than retyped, so the two cannot drift apart.
_B = np.concatenate([_A[:8], -_A[8:]]).astype(np.int8)

# "z = <b, b, b, -b, b, b, -b, -b, b, -b, b, -b, -b, -b, -b, -b>", quoted
# verbatim from §5.2.3.1. Note this is a *different* sign pattern from the
# PSC's, and the two are easy to confuse -- they are both length-16 sign
# patterns over a length-16 base sequence, applied in the same way.
_Z_SIGN_PATTERN = np.array(
    [1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, -1, -1, -1],
    dtype=np.int8,
)


def z_sequence() -> np.ndarray:
    """The length-256 real sequence z of TS 25.213 §5.2.3.1."""
    return np.concatenate([s * _B for s in _Z_SIGN_PATTERN]).astype(np.int8)


def hadamard_matrix(order: int) -> np.ndarray:
    """H_k of TS 25.213 §5.2.3.1, as a 2**order square matrix of +/-1.

    The spec gives the recursion as an equation image rather than as text; it
    was read out of the rendered equation in the source document
    (25213-j00.docx, word/media/image31.wmf) and is:

        H0 = (1)
        Hk = [[H(k-1),  H(k-1)],
              [H(k-1), -H(k-1)]],   k >= 1

    "The rows are numbered from the top starting with row 0 (the all ones
    sequence)" -- which is a checkable consequence of the recursion rather
    than an extra convention, and `tests/test_wcdma_ssc.py` checks it.

    Deliberately not `scipy.linalg.hadamard`. That function happens to use
    the same Sylvester construction, so it would agree, but the point of
    writing it out is that the row *ordering* is what selects an SSC and the
    ordering is a spec statement, not an implementation detail of SciPy.
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    h = np.array([[1]], dtype=np.int8)
    for _ in range(order):
        h = np.block([[h, h], [h, -h]]).astype(np.int8)
    return h


def secondary_sync_code_real(k: int) -> np.ndarray:
    """SSC number `k` (1-based, as the spec numbers them) in +/-1 form, 256 chips.

    TS 25.213 §5.2.3.1:

        Cssc,k = (1 + j) x <hm(0) x z(0), hm(1) x z(1), ..., hm(255) x z(255)>
        where m = 16(k - 1)

    and "the leftmost chip in the sequence corresponds to the chip
    transmitted first in time", so index 0 is again first on air.

    The 1-based `k` is kept rather than normalised to 0-based because
    §5.2.3.2's Table 4 is written in terms of it -- an entry of "7" means
    Cssc,7 -- and silently shifting the convention between the table and the
    generator is the single most likely way to get Stage B subtly wrong.
    """
    if not 1 <= k <= N_SSC:
        raise ValueError(f"SSC index k must be 1..{N_SSC} (1-based), got {k}")
    m = 16 * (k - 1)
    h = hadamard_matrix(8)[m]
    return (h * z_sequence()).astype(np.int8)


def secondary_sync_code(k: int) -> np.ndarray:
    """The complex SSC Cssc,k, 256 chips. (1 + j) times the real form."""
    return (1.0 + 1.0j) * secondary_sync_code_real(k).astype(np.complex128)


def all_secondary_sync_codes() -> np.ndarray:
    """All 16 complex SSCs as a (16, 256) array, row k-1 being Cssc,k."""
    return np.stack([secondary_sync_code(k) for k in range(1, N_SSC + 1)])


def ssc_samples(samples_per_chip: int) -> np.ndarray:
    """All 16 SSCs upsampled by chip repetition, as (16, 256*sps).

    Same rectangular hold as `psc_samples`, and for the same reason.
    """
    if samples_per_chip < 1:
        raise ValueError(f"samples_per_chip must be >= 1, got {samples_per_chip}")
    codes = all_secondary_sync_codes()
    if samples_per_chip == 1:
        return codes
    return np.repeat(codes, samples_per_chip, axis=1)


assert primary_sync_code_real().size == PSC_LENGTH_CHIPS
assert z_sequence().size == SSC_LENGTH_CHIPS
