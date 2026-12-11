# SPDX-License-Identifier: AGPL-3.0-or-later
"""LTE PSS generation, from 3GPP TS 36.211 V18.3.0 §6.11.1.

The LTE counterpart of `cellscan/decoders/nr/sync_signals.py` and
`cellscan/decoders/wcdma/sync_codes.py`: a pure function of the specification
and nothing else, so it is fully testable with no hardware attached
(CLAUDE.md §5).

Added in M15 Stage C. It is the one physical-layer detector the survey needed
that this project did not already have — the WCDMA PSC (M12 Stage A) and the
NR PSS (M11 Stage A) exist and are reused rather than rewritten.

**Why more than one construction of one sequence.** A Zadoff-Chu sequence is
forgiving of transcription errors in a way that flatters a naive test. *Any*
root u coprime with 63 gives a constant-modulus sequence with a flat spectrum
and an ideal periodic autocorrelation, so "length 62, unit magnitude, sharp
autocorrelation" passes just as well against u = 24 as against u = 25. So do
the three sequences' mutual near-orthogonality and their conjugate symmetry.
Those tests cannot fail on the errors that matter.

Three things therefore pin it down, and they fail differently:

1. `pss_sequence()` — the spec's own two-branch closed form.
2. `pss_sequence_by_zadoff_chu()` — build the full length-63 ZC sequence
   x_u(m) = exp(-j*pi*u*m*(m+1)/63) and *delete its middle element*. This is
   the construction the spec's two branches are an expansion of, and it
   checks the branch boundary: the second branch's (n+1)(n+2) is x_u at
   m = n + 1, so an off-by-one anywhere in the puncturing shows up here and
   nowhere else.
3. `tests/test_lte_sync_signals.py` checks the result against a reference
   dumped from `external/srsRAN_4G`'s independent transcription of the same
   clause (`lib/src/phy/sync/pss.c::srsran_pss_generate`). That is the only
   check that can catch a wrong *root index*, which is a table lookup no
   self-consistency argument can reach — exactly the role srsRAN played for
   the NR PSS in docs/NR_DECODER.md §2.1.

The SSS is not here. Stage C classifies technology, not cells: identifying
which LTE cell is transmitting is the existing M4 decoder's job, and
scaffolding for unauthorized work is against CLAUDE.md §2.
"""

from __future__ import annotations

import numpy as np

from cellscan.model.lte_constants import (
    LTE_PSS_FIRST_SUBCARRIER_OFFSET,
    LTE_PSS_LENGTH,
    LTE_PSS_ROOT_INDICES,
    LTE_PSS_ZC_LENGTH,
)


def _validate_n_id_2(n_id_2: int) -> None:
    if n_id_2 not in LTE_PSS_ROOT_INDICES:
        raise ValueError(
            f"N_ID^(2) must be one of {sorted(LTE_PSS_ROOT_INDICES)}, got {n_id_2!r}"
        )


def pss_root_index(n_id_2: int) -> int:
    """The Zadoff-Chu root u for one N_ID^(2), TS 36.211 Table 6.11.1.1-1."""
    _validate_n_id_2(n_id_2)
    return LTE_PSS_ROOT_INDICES[n_id_2]


def pss_sequence(n_id_2: int) -> np.ndarray:
    """d_u(0..61) for one N_ID^(2), as complex128. TS 36.211 §6.11.1.1.

    The spec's own form, transcribed branch for branch:

        d_u(n) = exp(-j*pi*u*n*(n+1)/63)       n = 0 .. 30
        d_u(n) = exp(-j*pi*u*(n+1)*(n+2)/63)   n = 31 .. 61
    """
    u = pss_root_index(n_id_2)
    n_low = np.arange(0, 31, dtype=np.float64)
    n_high = np.arange(31, LTE_PSS_LENGTH, dtype=np.float64)
    low = np.exp(-1j * np.pi * u * n_low * (n_low + 1.0) / LTE_PSS_ZC_LENGTH)
    high = np.exp(
        -1j * np.pi * u * (n_high + 1.0) * (n_high + 2.0) / LTE_PSS_ZC_LENGTH
    )
    return np.concatenate([low, high])


def zadoff_chu_root_sequence(n_id_2: int) -> np.ndarray:
    """The unpunctured length-63 root sequence x_u(0..62).

    x_u(m) = exp(-j*pi*u*m*(m+1)/63). Not transmitted — it exists so that
    `pss_sequence_by_zadoff_chu` can puncture it, and so that the ZC
    properties (constant modulus, ideal periodic autocorrelation) can be
    asserted of the object that actually has them. The *punctured* sequence
    does not have an ideal periodic autocorrelation, and a test that claimed
    it did would be testing the wrong thing.
    """
    u = pss_root_index(n_id_2)
    m = np.arange(LTE_PSS_ZC_LENGTH, dtype=np.float64)
    return np.exp(-1j * np.pi * u * m * (m + 1.0) / LTE_PSS_ZC_LENGTH)


def pss_sequence_by_zadoff_chu(n_id_2: int) -> np.ndarray:
    """The same 62 values, by deleting the middle element of the length-63 ZC.

    The spec's two branches are exactly "x_u with m = 31 removed": the first
    branch is x_u(n) for n <= 30 and the second is x_u(n + 1) for n >= 31.
    Verifying that identity is the point — it is where an off-by-one in the
    puncturing would show, and nowhere else does.
    """
    x = zadoff_chu_root_sequence(n_id_2)
    return np.delete(x, LTE_PSS_ZC_LENGTH // 2)


def pss_subcarrier_offsets_from_carrier_centre() -> np.ndarray:
    """Where the PSS sits, as offsets in subcarriers from the DC subcarrier.

    TS 36.211 §6.11.1.2 maps d(n) to k = n - 31 + N_RB^DL * N_sc^RB / 2, and
    the second term *is* the DC subcarrier index, so the offsets are
    -31 .. +30 — 31 subcarriers below DC, the DC subcarrier itself, and 30
    above. The asymmetry is real and is the detail a symmetric guess gets
    wrong by half a subcarrier, which at 15 kHz spacing is a 7.5 kHz error.
    """
    return np.arange(LTE_PSS_LENGTH) + LTE_PSS_FIRST_SUBCARRIER_OFFSET
