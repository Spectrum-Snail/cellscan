# SPDX-License-Identifier: AGPL-3.0-or-later
"""LTE PSS generation — 3GPP TS 36.211 §6.11.1.1.

`external/srsRAN_4G` carries an independent transcription of the same clause
(`lib/src/phy/sync/pss.c::srsran_pss_generate`), so this stage has a real
reference implementation to check against, as M11 Stage A did for the NR PSS
and M12 Stage A never had for the WCDMA PSC.
`tests/data/lte/pss_srsran_reference.txt` is its output;
`tests/data/lte/pss_srsran_reference_oracle.c` is the program that produced it.

`test_matches_srsran_reference_implementation` is the decisive test here.
Everything else is self-consistency, and a Zadoff-Chu sequence is unusually
good at *passing* self-consistency tests while being wrong: any root coprime
with 63 gives a constant-modulus, flat-spectrum, ideally-autocorrelating
sequence, so "it looks like a ZC sequence" cannot catch a wrong root index.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.lte.sync_signals import (
    pss_root_index,
    pss_sequence,
    pss_sequence_by_zadoff_chu,
    pss_subcarrier_offsets_from_carrier_centre,
    zadoff_chu_root_sequence,
)
from cellscan.model.lte_constants import (
    LTE_N_ID_2_VALUES,
    LTE_PSS_LENGTH,
    LTE_PSS_ROOT_INDICES,
    LTE_PSS_ZC_LENGTH,
)

_REFERENCE = Path(__file__).parent / "data" / "lte" / "pss_srsran_reference.txt"


def test_matches_srsran_reference_implementation() -> None:
    """The one test that can catch a wrong root index.

    srsRAN computes the sequence in float32 with `cosf`/`sinf`, so the
    tolerance is set by its arithmetic and not by ours: agreement to 1e-3 over
    186 complex values is far tighter than any transcription error could
    survive -- a single wrong root gives O(1) disagreement.
    """
    reference = np.loadtxt(_REFERENCE)
    assert reference.shape == (len(LTE_N_ID_2_VALUES), 2 * LTE_PSS_LENGTH)
    for n_id_2 in LTE_N_ID_2_VALUES:
        expected = reference[n_id_2][0::2] + 1j * reference[n_id_2][1::2]
        np.testing.assert_allclose(pss_sequence(n_id_2), expected, atol=1e-3)


def test_a_wrong_root_would_fail_the_srsran_check() -> None:
    """The reference test can fail. Root 24 instead of 25 is not subtle."""
    reference = np.loadtxt(_REFERENCE)
    expected = reference[0][0::2] + 1j * reference[0][1::2]
    m = np.arange(LTE_PSS_ZC_LENGTH, dtype=float)
    wrong_full = np.exp(-1j * np.pi * 24 * m * (m + 1) / LTE_PSS_ZC_LENGTH)
    wrong = np.delete(wrong_full, LTE_PSS_ZC_LENGTH // 2)
    assert np.abs(wrong - expected).max() > 0.5


@pytest.mark.parametrize("n_id_2", LTE_N_ID_2_VALUES)
def test_the_two_constructions_agree(n_id_2: int) -> None:
    """The spec's two branches are the length-63 ZC with its middle deleted."""
    np.testing.assert_allclose(
        pss_sequence(n_id_2), pss_sequence_by_zadoff_chu(n_id_2), atol=1e-12
    )


def test_the_puncture_is_the_middle_element_and_an_off_by_one_would_show() -> None:
    """Deleting index 30 or 32 instead of 31 disagrees with the spec's form."""
    x = zadoff_chu_root_sequence(0)
    spec_form = pss_sequence(0)
    for wrong_index in (30, 32):
        assert not np.allclose(np.delete(x, wrong_index), spec_form, atol=1e-9)


def test_root_indices_are_the_table() -> None:
    assert LTE_PSS_ROOT_INDICES == {0: 25, 1: 29, 2: 34}
    assert [pss_root_index(k) for k in LTE_N_ID_2_VALUES] == [25, 29, 34]


def test_rejects_an_out_of_range_n_id_2() -> None:
    for bad in (-1, 3, 168):
        with pytest.raises(ValueError, match=r"N_ID\^\(2\)"):
            pss_sequence(bad)


@pytest.mark.parametrize("n_id_2", LTE_N_ID_2_VALUES)
def test_length_and_unit_modulus(n_id_2: int) -> None:
    seq = pss_sequence(n_id_2)
    assert seq.shape == (LTE_PSS_LENGTH,)
    np.testing.assert_allclose(np.abs(seq), 1.0, atol=1e-12)


@pytest.mark.parametrize("n_id_2", LTE_N_ID_2_VALUES)
def test_the_unpunctured_root_sequence_has_ideal_periodic_autocorrelation(
    n_id_2: int,
) -> None:
    """The ZC property belongs to the length-63 sequence, not to the PSS.

    Asserted of `zadoff_chu_root_sequence` and deliberately *not* of
    `pss_sequence`: the transmitted sequence is punctured and does not have
    it, and a test that claimed otherwise would be testing the wrong object.
    """
    x = zadoff_chu_root_sequence(n_id_2)
    correlation = np.fft.ifft(np.abs(np.fft.fft(x)) ** 2)
    assert abs(correlation[0]) == pytest.approx(LTE_PSS_ZC_LENGTH, rel=1e-9)
    assert np.abs(correlation[1:]).max() < 1e-9


def test_the_three_sequences_are_distinct_but_not_orthogonal() -> None:
    """And the measured figures are recorded, because one pair is poor.

    Normalised |inner product|, measured: u=25 vs u=29 is 0.129, u=29 vs u=34
    is 0.129, and **u=25 vs u=34 is 0.384**. The last pair is the one the
    naive expectation gets wrong -- LTE's three PSS roots are not mutually
    near-orthogonal the way NR's three m-sequence shifts are, and a classifier
    that reported N_ID^(2) as a finding would have to say so. Stage C does
    not: it reports the technology, and `best_n_id_2` is a diagnostic.
    """
    seqs = [pss_sequence(k) for k in LTE_N_ID_2_VALUES]
    measured = {}
    for i in range(3):
        for j in range(i + 1, 3):
            measured[(i, j)] = abs(np.vdot(seqs[i], seqs[j])) / LTE_PSS_LENGTH
    assert measured[(0, 1)] == pytest.approx(0.129, abs=0.001)
    assert measured[(1, 2)] == pytest.approx(0.129, abs=0.001)
    assert measured[(0, 2)] == pytest.approx(0.384, abs=0.001)


def test_subcarrier_offsets_are_minus_31_to_plus_30_and_include_dc() -> None:
    """TS 36.211 §6.11.1.2: k = n - 31 + N_RB^DL * N_sc^RB / 2.

    The asymmetry is the point. srsRAN's `srsran_pss_put_slot` writes at
    `nof_prb * SRSRAN_NRE / 2 - 31` and zeroes five REs either side, which is
    the same statement.
    """
    offsets = pss_subcarrier_offsets_from_carrier_centre()
    assert offsets.tolist() == list(range(-31, 31))
    assert len(offsets) == LTE_PSS_LENGTH
    assert 0 in offsets.tolist()
    assert offsets.min() == -31 and offsets.max() == 30
