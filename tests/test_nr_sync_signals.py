# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage A — NR PSS generation, TS 38.211 §7.4.2.2.1 and §7.4.3.1.

The oracle problem that `docs/WCDMA_DECODER.md` §7.4 names four times does
**not** apply here, and that is worth stating plainly: `external/srsRAN_4G`
contains an independent transcription of the same clause
(`lib/src/phy/sync/pss_nr.c`), so Stage A has a real reference implementation
to check against. `tests/data/nr/pss_srsran_reference.txt` is its output,
dumped by the six-line C program stored beside it, and
`test_matches_srsran_reference_implementation` is the decisive test in this
file. Everything else is a property test that would also pass against a
subtly wrong sequence — see the module docstring of
`cellscan/decoders/nr/sync_signals.py` for why that is not a coincidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.nr.sync_signals import (
    _m_sequence_by_galois_lfsr,
    pss_m_sequence,
    pss_sequence,
    pss_sequence_by_cyclic_shift,
    pss_subcarrier_indices,
    pss_subcarrier_offsets_from_ssb_centre,
    ssb_candidate_first_symbols,
)
from cellscan.model.nr_constants import (
    N_ID_2_VALUES,
    PSS_CYCLIC_SHIFT_STEP,
    PSS_LENGTH,
)

_REFERENCE = Path(__file__).parent / "data" / "nr" / "pss_srsran_reference.txt"


def test_matches_srsran_reference_implementation() -> None:
    """The one test here that can fail on a wrong initial condition.

    srsRAN's `pss_nr_pregen()` transcribes TS 38.211 §7.4.2.2.1 independently
    of this project, and `srsran_pss_nr_put()` applies the 43*N_ID2 shift by
    copying the sequence in two pieces rather than by index arithmetic. Both
    the sequence and the direction of the shift are therefore checked.
    """
    reference = np.loadtxt(_REFERENCE)
    assert reference.shape == (len(N_ID_2_VALUES), PSS_LENGTH)
    for n_id_2 in N_ID_2_VALUES:
        np.testing.assert_array_equal(pss_sequence(n_id_2), reference[n_id_2])


def test_the_two_constructions_agree() -> None:
    """Spec index form against the roll form srsRAN uses (construction 2)."""
    for n_id_2 in N_ID_2_VALUES:
        np.testing.assert_array_equal(
            pss_sequence(n_id_2), pss_sequence_by_cyclic_shift(n_id_2)
        )


def test_galois_lfsr_confirms_the_generator_polynomial() -> None:
    """Construction 3: same m-sequence, unrelated phase, unrelated arithmetic.

    Also asserts the negative: the *non*-reciprocal tap mask matches at none
    of the 127 offsets, so this test would fail if the polynomial were wrong.
    """
    fibonacci = pss_m_sequence()
    galois = _m_sequence_by_galois_lfsr()
    matches = [k for k in range(PSS_LENGTH) if np.array_equal(np.roll(galois, k), fibonacci)]
    assert len(matches) == 1, f"expected exactly one cyclic alignment, got {matches}"

    wrong = np.zeros(PSS_LENGTH, dtype=np.int8)
    state = 1
    for i in range(PSS_LENGTH):
        wrong[i] = state & 1
        feedback = state & 1
        state >>= 1
        if feedback:
            state ^= (1 << 6) | (1 << 3)  # x^7 + x^4 + 1, i.e. not the reciprocal
    assert not any(np.array_equal(np.roll(wrong, k), fibonacci) for k in range(PSS_LENGTH))


def test_m_sequence_obeys_the_spec_recursion() -> None:
    x = pss_m_sequence()
    assert x.shape == (PSS_LENGTH,)
    # TS 38.211 §7.4.2.2.1: [x(6)...x(0)] = [1 1 1 0 1 1 0].
    assert list(x[:7]) == [0, 1, 1, 0, 1, 1, 1]
    for i in range(PSS_LENGTH - 7):
        assert x[i + 7] == (x[i + 4] + x[i]) % 2


def test_period_is_exactly_127() -> None:
    """A primitive polynomial gives period 2^7 - 1; a reducible one does not."""
    x = pss_m_sequence()
    for period in range(1, PSS_LENGTH):
        if PSS_LENGTH % period == 0:
            assert not np.array_equal(x, np.tile(x[:period], PSS_LENGTH // period))


def test_autocorrelation_is_ideal() -> None:
    """Periodic autocorrelation of a length-127 m-sequence is (127, -1, ..., -1).

    The 42.1 dB main-to-sidelobe ratio this implies is far better than the
    12.04 dB of the WCDMA PSC (docs/WCDMA_DECODER.md §1.2), which is why the
    NR detector needs no guard band around the peak when it estimates a floor.
    """
    d = pss_sequence(0)
    correlation = np.array([float(np.dot(d, np.roll(d, lag))) for lag in range(PSS_LENGTH)])
    assert correlation[0] == PSS_LENGTH
    np.testing.assert_array_equal(correlation[1:], np.full(PSS_LENGTH - 1, -1.0))


def test_the_three_sequences_are_mutually_near_orthogonal() -> None:
    """Cross-correlation is exactly -1: the three are cyclic shifts of one
    m-sequence, so their inner product *is* an autocorrelation sidelobe."""
    for a in N_ID_2_VALUES:
        for b in N_ID_2_VALUES:
            inner = float(np.dot(pss_sequence(a), pss_sequence(b)))
            assert inner == (PSS_LENGTH if a == b else -1.0)


def test_values_are_bpsk() -> None:
    for n_id_2 in N_ID_2_VALUES:
        assert set(np.unique(pss_sequence(n_id_2))) == {-1.0, 1.0}


def test_shift_step_is_43() -> None:
    """43 = ceil(127/3), the largest equal spacing three shifts can have."""
    assert PSS_CYCLIC_SHIFT_STEP == -(-PSS_LENGTH // 3)


@pytest.mark.parametrize("n_id_2", [-1, 3, 3.0, "0"])
def test_invalid_n_id_2_raises(n_id_2: object) -> None:
    with pytest.raises(ValueError, match=r"N_ID\^\(2\)"):
        pss_sequence(n_id_2)  # type: ignore[arg-type]


def test_resource_mapping() -> None:
    """TS 38.211 Table 7.4.3.1-1: symbol 0, subcarriers 56..182 of 240."""
    idx = pss_subcarrier_indices()
    assert idx[0] == 56 and idx[-1] == 182 and len(idx) == PSS_LENGTH
    offsets = pss_subcarrier_offsets_from_ssb_centre()
    assert offsets[0] == -64.0 and offsets[-1] == 62.0


@pytest.mark.parametrize(
    ("case", "freq_hz", "expected"),
    [
        # Case A, <= 3 GHz: {2, 8} + 14n, n = 0, 1 -> L_max = 4.
        ("A", 1_845_000_000, (2, 8, 16, 22)),
        # Case A, > 3 GHz: n = 0..3 -> L_max = 8.
        ("A", 3_500_000_000, (2, 8, 16, 22, 30, 36, 44, 50)),
        # Case B, <= 3 GHz: {4, 8, 16, 20}, n = 0 only -> L_max = 4.
        ("B", 2_600_000_000, (4, 8, 16, 20)),
        ("B", 3_500_000_000, (4, 8, 16, 20, 32, 36, 44, 48)),
        # Case C, <= 3 GHz: {2, 8} + 14n, n = 0, 1 -> L_max = 4.
        ("C", 2_600_000_000, (2, 8, 16, 22)),
        ("C", 3_500_000_000, (2, 8, 16, 22, 30, 36, 44, 50)),
    ],
)
def test_ssb_candidate_first_symbols(case: str, freq_hz: float, expected: tuple[int, ...]) -> None:
    assert ssb_candidate_first_symbols(case, freq_hz) == expected


def test_candidate_symbols_fit_in_a_half_frame() -> None:
    """Every candidate's four symbols must fit inside the half-frame.

    A half-frame is 5 ms: 70 symbols at 15 kHz SCS, 140 at 30 kHz. Cases B
    and C at 30 kHz index symbols in their own numerology, so the bound is
    140 for those and 70 for Case A.
    """
    for case, scs_khz in (("A", 15), ("B", 30), ("C", 30)):
        limit = 70 if scs_khz == 15 else 140
        for freq in (1_845_000_000, 3_500_000_000):
            for first in ssb_candidate_first_symbols(case, freq):
                assert first + 4 <= limit


def test_unknown_case_raises() -> None:
    for case in ("D", "E", "Z"):
        with pytest.raises(ValueError, match="A, B or C"):
            ssb_candidate_first_symbols(case, 3_500_000_000)
