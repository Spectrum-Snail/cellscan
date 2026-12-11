# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the bandwidth -> raw decimation mapping (docs/CAPTURE_INTERFACE.md §3)
and for the self-consistency of the transcribed TS 36.101 Table 5.7.3-1 rows."""

from __future__ import annotations

import pytest

from cellscan.model.lte_constants import (
    EARFCN_STEP_HZ,
    LTE_BANDWIDTH_HZ_TO_PRB,
    LTE_DL_BANDS,
    DuplexMode,
    LteDlBand,
    bandwidth_for_prb,
    bandwidth_to_decimation,
    overlapping_dl_ranges,
)


@pytest.mark.parametrize(
    "bandwidth_hz,expected",
    [
        (1.4e6, "1 / 32"),
        (3e6, "1 / 16"),
        (5e6, "1 / 8"),
        (10e6, "1 / 4"),
        (20e6, "1 / 2"),
    ],
)
def test_known_bandwidths_map_to_decimation(bandwidth_hz, expected):
    assert bandwidth_to_decimation(bandwidth_hz) == expected


def test_15mhz_raises_clear_error():
    with pytest.raises(ValueError, match="15 MHz"):
        bandwidth_to_decimation(15e6)


def test_unknown_bandwidth_raises():
    with pytest.raises(ValueError, match="not one of the standard"):
        bandwidth_to_decimation(6e6)


@pytest.mark.parametrize("bandwidth_hz,prb", list(LTE_BANDWIDTH_HZ_TO_PRB.items()))
def test_bandwidth_for_prb_inverts_every_standard_bandwidth(bandwidth_hz, prb):
    assert bandwidth_for_prb(prb) == bandwidth_hz


def test_bandwidth_for_prb_rejects_an_unrecognised_prb_count():
    with pytest.raises(ValueError, match="not one of the standard LTE PRB counts"):
        bandwidth_for_prb(999)


# --- Table 5.7.3-1 row consistency -----------------------------------------
#
# LteDlBand.__post_init__ runs at import, so a transcription slip in
# LTE_DL_BANDS is already a hard import failure. These tests prove the check is
# still live and still catches each class of slip for the new rows' shape,
# rather than having been quietly weakened by adding a field.


def _row_kwargs(band: int) -> dict:
    row = LTE_DL_BANDS[band]
    return {
        "band": row.band,
        "f_dl_low_hz": row.f_dl_low_hz,
        "f_dl_high_hz": row.f_dl_high_hz,
        "n_offs_dl": row.n_offs_dl,
        "n_dl_min": row.n_dl_min,
        "n_dl_max": row.n_dl_max,
        "duplex": row.duplex,
    }


@pytest.mark.parametrize("band", sorted(LTE_DL_BANDS))
def test_every_row_is_internally_consistent(band):
    """One EARFCN per 100 kHz of the operating band, N_DL starting at N_Offs-DL."""
    row = LTE_DL_BANDS[band]
    assert row.band == band
    channels = row.n_dl_max - row.n_dl_min + 1
    assert row.f_dl_high_hz - row.f_dl_low_hz == channels * EARFCN_STEP_HZ
    assert row.n_dl_min == row.n_offs_dl


@pytest.mark.parametrize("band", [28, 38, 41])
def test_new_row_span_error_is_still_caught(band):
    kwargs = _row_kwargs(band)
    kwargs["n_dl_max"] += 1  # one EARFCN too many for the transcribed span
    with pytest.raises(ValueError, match="transcription error"):
        LteDlBand(**kwargs)


@pytest.mark.parametrize("band", [28, 38, 41])
def test_new_row_offset_error_is_still_caught(band):
    kwargs = _row_kwargs(band)
    kwargs["n_offs_dl"] += 1  # N_Offs-DL no longer at the bottom of the range
    with pytest.raises(ValueError, match="N_Offs-DL"):
        LteDlBand(**kwargs)


def test_duplex_must_be_a_duplex_mode():
    kwargs = _row_kwargs(38)
    kwargs["duplex"] = "TDD"  # a bare string is not the enum
    with pytest.raises(ValueError, match="duplex must be a DuplexMode"):
        LteDlBand(**kwargs)


def test_duplex_is_required():
    kwargs = _row_kwargs(41)
    del kwargs["duplex"]
    with pytest.raises(TypeError):
        LteDlBand(**kwargs)


def test_overlaps_are_ordered_and_well_formed():
    overlaps = overlapping_dl_ranges()
    assert overlaps, "the table is expected to contain overlapping bands"
    for overlap in overlaps:
        assert len(overlap.bands) >= 2
        assert overlap.low_hz <= overlap.high_hz
        assert (overlap.high_hz - overlap.low_hz) % EARFCN_STEP_HZ == 0
    lows = [o.low_hz for o in overlaps]
    assert lows == sorted(lows)


def test_overlaps_are_not_a_duplex_artefact():
    """Overlapping downlinks are not confined to the TDD rows.

    Bands 20 and 28 are both FDD and their downlinks still overlap (791-803
    MHz), so band resolution cannot be made unambiguous by filtering on duplex
    mode — the ambiguity is in the frequency plan itself. Asserted to stop that
    shortcut from being introduced later.
    """
    fdd_only = [
        o
        for o in overlapping_dl_ranges()
        if {LTE_DL_BANDS[b].duplex for b in o.bands} == {DuplexMode.FDD}
    ]
    assert [o.bands for o in fdd_only] == [(20, 28)]
