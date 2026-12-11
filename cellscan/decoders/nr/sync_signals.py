# SPDX-License-Identifier: AGPL-3.0-or-later
"""NR PSS and SSS generation, from 3GPP TS 38.211 §7.4.2 and §7.4.3.1.

Like `cellscan/decoders/wcdma/sync_codes.py`, everything here is a pure
function of the specification and nothing else, so it is fully testable with
no hardware attached.

**Why more than one implementation of one sequence.** The PSS is a length-127
m-sequence, and *every* non-zero initial state of a primitive LFSR produces a
cyclic shift of the same m-sequence. That means the properties a naive test
would check — length 127, values in {-1, +1}, sharp autocorrelation, three
mutually near-orthogonal shifts — hold **just as well for a wrong initial
state** as for the right one. Those tests cannot fail. They would pass against
a PSS whose absolute phase is wrong, which is precisely the error that makes a
detector correlate a real transmission against garbage.

So the sequence is generated three ways that fail differently:

1. `pss_sequence()` — the spec's own index form, d(n) = 1 - 2x(m) with
   m = (n + 43 N_ID2) mod 127, over a Fibonacci LFSR run from the stated
   initial condition.
2. `pss_sequence_by_cyclic_shift()` — generate the N_ID2 = 0 sequence once
   and rotate it. This is the form `srsran_pss_nr_put()` uses, and it checks
   that the index arithmetic in (1) shifts in the direction the spec means.
3. `_m_sequence_by_galois_lfsr()` — a Galois-configuration LFSR over the
   *reciprocal* polynomial. Standard LFSR duality: the Galois form of
   x^7 + x^3 + 1 generates the same m-sequence as the Fibonacci form of
   x^7 + x^4 + 1, at an unrelated phase. It cannot confirm the initial
   condition, and does not claim to; what it confirms is the tap set, and it
   does so sharply — with the taps wrong the output is not a cyclic shift of
   (1) at *any* of the 127 offsets, which was verified by trying the
   non-reciprocal mask and getting exactly that.

The absolute phase — the one thing no self-consistency test can establish —
is checked in `tests/test_nr_sync_signals.py` against a reference dumped from
`external/srsRAN_4G`'s independent transcription of the same clause, and
against the published first values of the sequence. See docs/NR_DECODER.md
§2.1.

The SSS was added in M11 Stage B and lives in the second half of this
module; its own header comment explains why it needs the same discipline
again and rather more of it. PBCH, its DMRS and MIB decoding are Stage C and
later, and are deliberately absent (CLAUDE.md §2: no scaffolding for
unauthorized work).
"""

from __future__ import annotations

import numpy as np

from cellscan.model.nr_constants import (
    CP_NORMAL_OVER_USEFUL,
    N_ID_1_COUNT,
    NR_PCI_MAX,
    SSS_FIRST_SUBCARRIER,
    SSS_LENGTH,
    SSS_LFSR_INIT_X0_FIRST,
    SSS_LFSR_INIT_X1_FIRST,
    SSS_M0_BLOCK,
    SSS_M0_STEP_N_ID_1,
    SSS_M0_STEP_N_ID_2,
    SSS_SYMBOL_INDEX,
    SSS_X0_LFSR_TAPS,
    SSS_X1_LFSR_TAPS,
    N_ID_2_VALUES,
    PSS_CYCLIC_SHIFT_STEP,
    PSS_FIRST_SUBCARRIER,
    PSS_LENGTH,
    PSS_LFSR_INIT_X0_FIRST,
    PSS_LFSR_ORDER,
    PSS_LFSR_TAPS,
    PSS_SYMBOL_INDEX,
    SSB_CASE_A,
    SSB_CASE_B,
    SSB_CASE_C,
    SSB_N_SUBCARRIERS,
)


def _validate_n_id_2(n_id_2: int) -> None:
    if n_id_2 not in N_ID_2_VALUES:
        raise ValueError(
            f"N_ID^(2) must be one of {N_ID_2_VALUES}, got {n_id_2!r} "
            "(TS 38.211 §7.4.2.2.1)"
        )


def pss_m_sequence() -> np.ndarray:
    """The length-127 binary m-sequence x(0..126) of TS 38.211 §7.4.2.2.1.

    Spec text, quoted:

        x(i + 7) = (x(i + 4) + x(i)) mod 2
        [x(6) x(5) x(4) x(3) x(2) x(1) x(0)] = [1 1 1 0 1 1 0]

    `PSS_LFSR_INIT_X0_FIRST` holds that initial condition already reversed
    into ascending index order, which is where a transcription error would
    otherwise hide.
    """
    x = np.zeros(PSS_LENGTH, dtype=np.int8)
    x[:PSS_LFSR_ORDER] = PSS_LFSR_INIT_X0_FIRST
    for i in range(PSS_LENGTH - PSS_LFSR_ORDER):
        x[i + PSS_LFSR_ORDER] = (x[i + PSS_LFSR_TAPS[1]] + x[i + PSS_LFSR_TAPS[0]]) % 2
    return x


def pss_sequence(n_id_2: int) -> np.ndarray:
    """d_PSS(0..126) for one N_ID^(2), as +/-1 floats.

    TS 38.211 §7.4.2.2.1:

        d_PSS(n) = 1 - 2 x(m)
        m = (n + 43 N_ID^(2)) mod 127,   0 <= n < 127
    """
    _validate_n_id_2(n_id_2)
    x = pss_m_sequence()
    n = np.arange(PSS_LENGTH)
    m = (n + PSS_CYCLIC_SHIFT_STEP * n_id_2) % PSS_LENGTH
    return (1.0 - 2.0 * x[m]).astype(np.float64)


def pss_sequence_by_cyclic_shift(n_id_2: int) -> np.ndarray:
    """The same sequence, built by rotating the N_ID^(2) = 0 sequence.

    Alternative construction (2) in the module docstring. `np.roll` with a
    negative shift moves element `k` to index `k - shift`, which is the same
    direction as indexing `x[(n + shift) % 127]`; asserting the two agree is
    what catches a sign error in either.
    """
    _validate_n_id_2(n_id_2)
    base = pss_sequence(0)
    return np.roll(base, -PSS_CYCLIC_SHIFT_STEP * n_id_2)


def _m_sequence_by_galois_lfsr() -> np.ndarray:
    """The same m-sequence at an unrelated phase, from a Galois LFSR.

    Alternative construction (3); see the module docstring. The feedback is
    distributed across the register rather than summed at its input, so this
    shares no arithmetic with `pss_m_sequence()` at all.

    The mask is the **reciprocal** polynomial x^7 + x^3 + 1, not
    x^7 + x^4 + 1. That is LFSR duality, not a typo: a Galois register
    clocked by the reciprocal of a Fibonacci register's polynomial walks the
    same m-sequence. Using the non-reciprocal mask instead produces a
    sequence that matches `pss_m_sequence()` at none of the 127 cyclic
    offsets, which is what makes this a test with teeth.
    """
    reciprocal_tap = PSS_LFSR_ORDER - PSS_LFSR_TAPS[1]  # 7 - 4 = 3
    mask = (1 << (PSS_LFSR_ORDER - 1)) | (1 << (reciprocal_tap - 1))
    state = 1
    out = np.zeros(PSS_LENGTH, dtype=np.int8)
    for i in range(PSS_LENGTH):
        out[i] = state & 1
        feedback = state & 1
        state >>= 1
        if feedback:
            state ^= mask
    return out


def pss_subcarrier_indices() -> np.ndarray:
    """Which of the SSB's 240 subcarriers the PSS occupies.

    TS 38.211 Table 7.4.3.1-1: symbol 0, subcarriers 56..182.
    """
    idx = np.arange(PSS_FIRST_SUBCARRIER, PSS_FIRST_SUBCARRIER + PSS_LENGTH)
    assert idx[-1] < SSB_N_SUBCARRIERS
    return idx


def pss_subcarrier_offsets_from_ssb_centre() -> np.ndarray:
    """PSS subcarrier positions as offsets from SS_REF, in subcarriers.

    SS_REF (the GSCN frequency, TS 38.101-1 §5.4.3.1) is the SS/PBCH block's
    centre frequency. With 240 subcarriers there is no exact centre
    subcarrier, and the spec does not spell out which side of the 119/120
    boundary "centre" means. The convention used here — **SS_REF is
    subcarrier 120** — is srsRAN's, read off
    `external/srsRAN_4G/lib/src/phy/sync/ssb.c`, where the block is written
    into the FFT starting at bin `f_offset - 240/2` with
    `f_offset = round((ssb_freq_hz - centre_hz) / scs)`.

    TODO(spec): the residual ambiguity is half a subcarrier, i.e. 7.5 kHz at
    15 kHz SCS and 15 kHz at 30 kHz. It is deliberately *not* resolved by
    guessing: the Stage A detector searches frequency offset on a grid finer
    than this and reports the winner, so a wrong choice here shows up as a
    systematic apparent CFO rather than as a lost detection. See
    docs/NR_DECODER.md §2.6.

    The returned offsets therefore run from -64 to +62.
    """
    return (pss_subcarrier_indices() - SSB_N_SUBCARRIERS // 2).astype(np.float64)


def ssb_candidate_first_symbols(case: str, centre_freq_hz: float) -> tuple[int, ...]:
    """First OFDM symbol of each candidate SS/PBCH block in a half-frame.

    TS 38.211 §7.4.3.1, Table 7.4.3.1-1, Cases A/B/C (the FR1 cases). Symbol
    indexes are counted from the start of the half-frame at the SSB's own
    subcarrier spacing.

    The `n` ranges are frequency-dependent, and that dependence is the whole
    reason this takes a frequency: Case A below 3 GHz has 4 candidates and
    above 3 GHz has 8, so a detector that assumed one would look in the wrong
    half of the half-frame on the other.

    Case C's unpaired-spectrum variant (the 2.3 GHz threshold rather than
    3 GHz) is deliberately *not* implemented, and the more generous 3 GHz
    threshold is used for both duplex modes: this returns a superset of the
    legal candidate positions, which for a detector that only asks "did the
    arrival land on a legal candidate?" is the safe direction to err. The
    consequence is recorded in docs/NR_DECODER.md §2.6.
    """
    spec = {"A": SSB_CASE_A, "B": SSB_CASE_B, "C": SSB_CASE_C}.get(case.upper())
    if spec is None:
        raise ValueError(
            f"SSB case must be A, B or C (TS 38.211 Table 7.4.3.1-1, FR1); "
            f"got {case!r}. Cases D and E are FR2 and out of hardware reach."
        )
    above_3ghz = centre_freq_hz > 3e9
    if spec is SSB_CASE_B:
        n_values = (0, 1) if above_3ghz else (0,)
    else:
        n_values = (0, 1, 2, 3) if above_3ghz else (0, 1)
    return tuple(
        sorted(base + spec["stride"] * n for n in n_values for base in spec["base"])
    )


# ---------------------------------------------------------------------------
# SSS — TS 38.211 §7.4.2.3.1  (M11 Stage B)
# ---------------------------------------------------------------------------
#
# The SSS is the product of two length-127 m-sequences at independently
# chosen cyclic shifts. It is a Gold-code construction, and the difference
# from the PSS matters for how it can be tested.
#
# The PSS needed three constructions (above) because *every* non-zero seed of
# a primitive LFSR gives a cyclic shift of the same m-sequence, so no
# self-consistency test can pin the absolute phase. The SSS inherits that
# problem twice over — a wrong seed on x0 or x1 shifts m0 or m1 by a constant
# and produces a perfectly well-behaved sequence set that simply belongs to
# the wrong N_ID^(1) values. All 336 would still be distinct; the
# cross-correlation floor would be unchanged; a detector would still lock and
# would still report a stable, reproducible, **wrong** PCI.
#
# So the same discipline applies: the phase is settled against
# `external/srsRAN_4G`'s independent transcription in
# `tests/test_nr_sss.py`, not against this module's own arithmetic. What the
# self-consistency tests here are worth is stated in docs/NR_DECODER.md §3.1.


def _m_sequence(taps: tuple[int, int], init_x0_first: tuple[int, ...]) -> np.ndarray:
    """A length-127 binary m-sequence from a Fibonacci LFSR.

    `taps` are positions counted from the oldest state, matching the spec's
    own recursion form x(i + 7) = (x(i + taps[1]) + x(i + taps[0])) mod 2.
    `init_x0_first` is the initial condition in ascending index order.
    """
    x = np.zeros(SSS_LENGTH, dtype=np.int8)
    x[:PSS_LFSR_ORDER] = init_x0_first
    for i in range(SSS_LENGTH - PSS_LFSR_ORDER):
        x[i + PSS_LFSR_ORDER] = (x[i + taps[1]] + x[i + taps[0]]) % 2
    return x


def sss_x0_sequence() -> np.ndarray:
    """x0(0..126): the m-sequence of x^7 + x^4 + 1 seeded [0 0 0 0 0 0 1]."""
    return _m_sequence(SSS_X0_LFSR_TAPS, SSS_LFSR_INIT_X0_FIRST)


def sss_x1_sequence() -> np.ndarray:
    """x1(0..126): the m-sequence of x^7 + x + 1 seeded [0 0 0 0 0 0 1]."""
    return _m_sequence(SSS_X1_LFSR_TAPS, SSS_LFSR_INIT_X1_FIRST)


def _validate_n_id_1(n_id_1: int) -> None:
    if not 0 <= n_id_1 < N_ID_1_COUNT:
        raise ValueError(
            f"N_ID^(1) must be in 0..{N_ID_1_COUNT - 1}, got {n_id_1!r} "
            "(TS 38.211 §7.4.2.1)"
        )


def sss_shifts(n_id_1: int, n_id_2: int) -> tuple[int, int]:
    """(m0, m1) for one cell identity, TS 38.211 §7.4.2.3.1.

        m0 = 15 * floor(N_ID^(1) / 112) + 5 * N_ID^(2)
        m1 = N_ID^(1) mod 112

    The spec writes m0 modulo 127. That modulo is a no-op — the largest m0 is
    15*2 + 5*2 = 40 — and it is applied here anyway so the transcription
    matches the clause rather than a simplification of it.
    """
    _validate_n_id_1(n_id_1)
    _validate_n_id_2(n_id_2)
    m0 = (
        SSS_M0_STEP_N_ID_1 * (n_id_1 // SSS_M0_BLOCK)
        + SSS_M0_STEP_N_ID_2 * n_id_2
    ) % SSS_LENGTH
    m1 = n_id_1 % SSS_M0_BLOCK
    return m0, m1


def sss_sequence(n_id_1: int, n_id_2: int) -> np.ndarray:
    """d_SSS(0..126) for one cell identity, as +/-1 floats.

    TS 38.211 §7.4.2.3.1:

        d_SSS(n) = [1 - 2 x0((n + m0) mod 127)] * [1 - 2 x1((n + m1) mod 127)]
    """
    m0, m1 = sss_shifts(n_id_1, n_id_2)
    n = np.arange(SSS_LENGTH)
    x0 = sss_x0_sequence()
    x1 = sss_x1_sequence()
    d0 = 1.0 - 2.0 * x0[(n + m0) % SSS_LENGTH]
    d1 = 1.0 - 2.0 * x1[(n + m1) % SSS_LENGTH]
    return (d0 * d1).astype(np.float64)


def sss_sequence_bank(n_id_2: int) -> np.ndarray:
    """All 336 SSS sequences for one N_ID^(2), as a (336, 127) array.

    Stage A fixes N_ID^(2), so the Stage B search is 336 hypotheses rather
    than 1008 (docs/NR_DECODER.md §3.2). Row `k` is `sss_sequence(k, n_id_2)`
    and the row index *is* N_ID^(1), which is what lets the detector take an
    argmax over rows and read the answer off directly.
    """
    _validate_n_id_2(n_id_2)
    return np.stack([sss_sequence(k, n_id_2) for k in range(N_ID_1_COUNT)])


def pci_from_n_id(n_id_1: int, n_id_2: int) -> int:
    """N_ID^cell = 3 * N_ID^(1) + N_ID^(2), TS 38.211 §7.4.2.1. Range 0..1007."""
    _validate_n_id_1(n_id_1)
    _validate_n_id_2(n_id_2)
    return len(N_ID_2_VALUES) * n_id_1 + n_id_2


def n_id_from_pci(pci: int) -> tuple[int, int]:
    """The inverse of `pci_from_n_id`: (N_ID^(1), N_ID^(2))."""
    if not 0 <= pci <= NR_PCI_MAX:
        raise ValueError(
            f"NR PCI must be in 0..{NR_PCI_MAX}, got {pci!r} (TS 38.211 §7.4.2.1)"
        )
    return divmod(pci, len(N_ID_2_VALUES))


def sss_subcarrier_indices() -> np.ndarray:
    """Which of the SSB's 240 subcarriers the SSS occupies.

    TS 38.211 Table 7.4.3.1-1: symbol 2, subcarriers 56..182 — the same
    subcarriers as the PSS in symbol 0.
    """
    idx = np.arange(SSS_FIRST_SUBCARRIER, SSS_FIRST_SUBCARRIER + SSS_LENGTH)
    assert idx[-1] < SSB_N_SUBCARRIERS
    return idx


def sss_subcarrier_offsets_from_ssb_centre() -> np.ndarray:
    """SSS subcarrier positions as offsets from SS_REF, in subcarriers.

    Identical to `pss_subcarrier_offsets_from_ssb_centre()` by construction,
    since the two signals share subcarriers 56..182 — and it must stay
    identical, because the Stage B detector divides one by the other.
    """
    return (sss_subcarrier_indices() - SSB_N_SUBCARRIERS // 2).astype(np.float64)


def symbol_period_s(scs_hz: float) -> float:
    """One normal-CP OFDM symbol, useful part plus prefix, TS 38.211 §5.3.1.

        N_u  = 2048 * kappa * 2^-mu ,   N_CP = 144 * kappa * 2^-mu

    Both carry the same 2^-mu, so the total is (1 + 144/2048) / SCS exactly,
    with no dependence on numerology beyond the SCS itself.

    The extra 16*kappa that l = 0 and l = 7*2^mu carry is deliberately not
    applied: no FR1 SSB candidate position places any of the block's four
    symbols on those two, which `tests/test_nr_sss.py` asserts against
    `ssb_candidate_first_symbols` rather than taking on trust.
    """
    return (1.0 + CP_NORMAL_OVER_USEFUL) / scs_hz


def sss_delay_from_pss_s(scs_hz: float) -> float:
    """Time from the start of the PSS symbol body to the start of the SSS's.

    PSS is symbol 0 of the block and SSS is symbol 2 (TS 38.211
    Table 7.4.3.1-1), so this is exactly two symbol periods. Body-to-body,
    not prefix-to-prefix: the two are the same distance apart either way,
    since every symbol in between carries the same normal prefix.
    """
    return (SSS_SYMBOL_INDEX - PSS_SYMBOL_INDEX) * symbol_period_s(scs_hz)
