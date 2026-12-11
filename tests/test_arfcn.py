# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for EARFCN <-> frequency conversion (3GPP TS 36.101 §5.7.3).

The values in KNOWN_CHANNELS are hand-worked from
    F_DL = F_DL_low + 0.1 * (N_DL - N_Offs-DL)   [MHz]
using the band rows in cellscan/model/lte_constants.py. If a row is ever
corrected against the document, these fail loudly — which is the point.
"""

from __future__ import annotations

import pytest

from cellscan.model.arfcn import (
    AmbiguousBandError,
    ArfcnError,
    OffRasterError,
    UnknownBandError,
    bands_containing_hz,
    earfcn_to_hz,
    hz_to_earfcn,
    nearest_earfcn,
)
from cellscan.model.lte_constants import (
    EARFCN_STEP_HZ,
    LTE_DL_BANDS,
    DuplexMode,
    overlapping_dl_ranges,
)

# (band, EARFCN, frequency in Hz), worked by hand.
KNOWN_CHANNELS = [
    # Band 1, F_DL_low 2110 MHz, N_Offs-DL 0.
    (1, 0, 2_110_000_000.0),        # bottom of the band
    (1, 300, 2_140_000_000.0),      # 2110 + 0.1 * 300
    (1, 599, 2_169_900_000.0),      # top channel: 2110 + 0.1 * 599
    # Band 3, F_DL_low 1805 MHz, N_Offs-DL 1200.
    (3, 1200, 1_805_000_000.0),
    (3, 1575, 1_842_500_000.0),     # 1805 + 0.1 * (1575 - 1200)
    (3, 1600, 1_845_000_000.0),     # synthetic mid-band example
    (3, 1949, 1_879_900_000.0),
    # Band 7, F_DL_low 2620 MHz, N_Offs-DL 2750.
    (7, 2750, 2_620_000_000.0),
    (7, 3100, 2_655_000_000.0),     # 2620 + 0.1 * 350
    (7, 3449, 2_689_900_000.0),
    # Band 8, F_DL_low 925 MHz, N_Offs-DL 3450.
    (8, 3450, 925_000_000.0),
    (8, 3725, 952_500_000.0),       # 925 + 0.1 * 275
    (8, 3799, 959_900_000.0),
    # Band 20, F_DL_low 791 MHz, N_Offs-DL 6150.
    (20, 6150, 791_000_000.0),
    (20, 6300, 806_000_000.0),      # 791 + 0.1 * 150
    (20, 6449, 820_900_000.0),
    # Band 28, F_DL_low 758 MHz, N_Offs-DL 9210.
    (28, 9210, 758_000_000.0),
    (28, 9435, 780_500_000.0),      # 758 + 0.1 * 225
    (28, 9659, 802_900_000.0),
    # Band 38, F_DL_low 2570 MHz, N_Offs-DL 37750 (TDD).
    (38, 37750, 2_570_000_000.0),
    (38, 38000, 2_595_000_000.0),   # 2570 + 0.1 * 250
    (38, 38249, 2_619_900_000.0),
    # Band 41, F_DL_low 2496 MHz, N_Offs-DL 39650 (TDD).
    (41, 39650, 2_496_000_000.0),
    (41, 40620, 2_593_000_000.0),   # 2496 + 0.1 * 970
    (41, 41589, 2_689_900_000.0),
]

# EARFCNs that identify their band on their own, for the bare-argument calls
# below. Every EARFCN does — Table 5.7.3-1's N_DL ranges are disjoint — but
# the *frequencies* of the overlapping bands do not, so those rows are
# exercised with an explicit band= only.
UNAMBIGUOUS_CHANNELS = [
    row for row in KNOWN_CHANNELS if len(bands_containing_hz(row[2])) == 1
]


@pytest.mark.parametrize("band,earfcn,freq_hz", KNOWN_CHANNELS)
def test_earfcn_to_hz(band, earfcn, freq_hz):
    # No band= needed in either direction here: N_DL ranges are disjoint.
    assert earfcn_to_hz(earfcn) == freq_hz
    assert earfcn_to_hz(earfcn, band=band) == freq_hz


@pytest.mark.parametrize("band,earfcn,freq_hz", KNOWN_CHANNELS)
def test_hz_to_earfcn(band, earfcn, freq_hz):
    assert hz_to_earfcn(freq_hz, band=band) == earfcn


@pytest.mark.parametrize("band,earfcn,freq_hz", UNAMBIGUOUS_CHANNELS)
def test_hz_to_earfcn_without_band_outside_the_overlaps(band, earfcn, freq_hz):
    assert hz_to_earfcn(freq_hz) == earfcn


@pytest.mark.parametrize("band,earfcn,freq_hz", KNOWN_CHANNELS)
def test_round_trip(band, earfcn, freq_hz):
    assert hz_to_earfcn(earfcn_to_hz(earfcn, band=band), band=band) == earfcn


def test_every_populated_band_round_trips_end_to_end():
    """Both edges of every populated row survive a round trip."""
    for band, row in LTE_DL_BANDS.items():
        for earfcn in (row.n_dl_min, row.n_dl_max):
            assert hz_to_earfcn(earfcn_to_hz(earfcn, band=band), band=band) == earfcn


def test_highest_channel_is_one_step_below_f_dl_high():
    """Table 5.7.3-1 N_DL ranges are inclusive, so N_DL_max sits at F_DL_high - 0.1 MHz."""
    for row in LTE_DL_BANDS.values():
        assert row.f_dl_highest_channel_hz == row.f_dl_high_hz - EARFCN_STEP_HZ
        assert earfcn_to_hz(row.n_dl_max) == float(row.f_dl_high_hz - EARFCN_STEP_HZ)


# --- band resolution -------------------------------------------------------


def test_bands_outside_the_overlaps_still_resolve_implicitly():
    """Band resolution stays implicit everywhere the table does not overlap."""
    overlapped = {
        band for overlap in overlapping_dl_ranges() for band in overlap.bands
    }
    for row in LTE_DL_BANDS.values():
        if row.band in overlapped:
            continue
        for freq in (row.f_dl_low_hz, row.f_dl_highest_channel_hz):
            assert bands_containing_hz(freq) == [row.band]


def test_the_table_produces_exactly_the_three_documented_overlaps():
    """The overlap set is derived from LTE_DL_BANDS, so pin what it derives.

    Three ranges: band 28's downlink (APT700) running up under band 20's (EU
    800) — both FDD — plus band 38 and band 7 each sitting inside the much
    wider TDD band 41. Transcribing a further band may legitimately change
    this; if it does, update the expectation deliberately rather than relaxing
    the assertion.
    """
    assert [
        (o.bands, o.low_hz, o.high_hz) for o in overlapping_dl_ranges()
    ] == [
        ((20, 28), 791_000_000, 802_900_000),
        ((38, 41), 2_570_000_000, 2_619_900_000),
        ((7, 41), 2_620_000_000, 2_689_900_000),
    ]


def test_every_overlap_range_is_covered_by_all_of_its_bands():
    """Cross-check the sweep against bands_containing_hz at both endpoints."""
    for overlap in overlapping_dl_ranges():
        for freq in (overlap.low_hz, overlap.high_hz):
            assert tuple(bands_containing_hz(freq)) == overlap.bands


def test_every_row_records_a_duplex_mode():
    assert all(isinstance(r.duplex, DuplexMode) for r in LTE_DL_BANDS.values())
    assert LTE_DL_BANDS[20].duplex is DuplexMode.FDD
    assert LTE_DL_BANDS[28].duplex is DuplexMode.FDD
    assert LTE_DL_BANDS[38].duplex is DuplexMode.TDD
    assert LTE_DL_BANDS[41].duplex is DuplexMode.TDD


# --- band= is required inside an overlap -----------------------------------

# One frequency per documented overlap range, and the EARFCN it resolves to in
# each of that range's candidate bands. Worked by hand from §5.7.3.
OVERLAP_CASES = [
    # 20/28: 800 MHz. 791 + 0.1*(6300-6150) = 806 -> band 20;
    #                 758 + 0.1*(9630-9210) = 800 -> band 28.
    pytest.param(800_000_000.0, {20: 6240, 28: 9630}, id="20/28-800MHz"),
    # 38/41: 2595 MHz. 2570 + 0.1*(38000-37750) = 2595 -> band 38;
    #                  2496 + 0.1*(40640-39650) = 2595 -> band 41.
    pytest.param(2_595_000_000.0, {38: 38000, 41: 40640}, id="38/41-2595MHz"),
    # 7/41: 2655 MHz. 2620 + 0.1*(3100-2750) = 2655 -> band 7;
    #                 2496 + 0.1*(41240-39650) = 2655 -> band 41.
    pytest.param(2_655_000_000.0, {7: 3100, 41: 41240}, id="7/41-2655MHz"),
]


@pytest.mark.parametrize("freq_hz,expected", OVERLAP_CASES)
def test_overlap_requires_band_and_names_the_candidates(freq_hz, expected):
    """Omitting band= inside an overlap raises and names every candidate."""
    with pytest.raises(AmbiguousBandError) as excinfo:
        hz_to_earfcn(freq_hz)
    message = str(excinfo.value)
    assert str(sorted(expected)) in message
    assert "pass band=" in message
    for band in sorted(expected):
        row = LTE_DL_BANDS[band]
        assert f"{band} ({row.duplex.value}, " in message


@pytest.mark.parametrize("freq_hz,expected", OVERLAP_CASES)
def test_overlap_resolves_when_band_is_supplied(freq_hz, expected):
    for band, earfcn in expected.items():
        assert hz_to_earfcn(freq_hz, band=band) == earfcn
        assert earfcn_to_hz(earfcn, band=band) == freq_hz
        # And the EARFCN alone is still unambiguous — only frequencies overlap.
        assert earfcn_to_hz(earfcn) == freq_hz


@pytest.mark.parametrize("freq_hz,expected", OVERLAP_CASES)
def test_overlap_requires_band_for_nearest_earfcn_too(freq_hz, expected):
    """The snapping path must refuse to guess on exactly the same ranges."""
    with pytest.raises(AmbiguousBandError):
        nearest_earfcn(freq_hz + 40_000)
    for band, earfcn in expected.items():
        match = nearest_earfcn(freq_hz + 40_000, band=band)
        assert (match.earfcn, match.band) == (earfcn, band)
        assert match.offset_hz == 40_000.0


def test_earfcn_ranges_are_disjoint():
    ranges = sorted((r.n_dl_min, r.n_dl_max) for r in LTE_DL_BANDS.values())
    for (_, prev_max), (next_min, _) in zip(ranges, ranges[1:]):
        assert prev_max < next_min


def test_frequency_in_unpopulated_band_raises():
    # 1 950 MHz is real E-UTRA downlink spectrum, but in no populated band.
    # The error must point at the untranscribed table, not deny the frequency.
    with pytest.raises(UnknownBandError, match="TODO"):
        hz_to_earfcn(1_950_000_000.0)


def test_frequency_below_all_bands_raises():
    with pytest.raises(UnknownBandError):
        hz_to_earfcn(700_000_000.0)


def test_frequency_just_above_top_channel_raises():
    with pytest.raises(UnknownBandError):
        hz_to_earfcn(2_170_000_000.0)  # F_DL_high of band 1 is not a channel


def test_wrong_explicit_band_raises():
    with pytest.raises(UnknownBandError, match="outside the downlink of band 8"):
        hz_to_earfcn(1_845_000_000.0, band=8)


def test_untranscribed_band_raises_with_pointer_to_the_table():
    with pytest.raises(UnknownBandError, match="no transcribed downlink row"):
        hz_to_earfcn(1_950_000_000.0, band=2)


def test_earfcn_outside_populated_ranges_raises():
    with pytest.raises(UnknownBandError, match="no known N_DL range"):
        earfcn_to_hz(1000)  # band 2 territory


def test_earfcn_outside_explicit_band_raises():
    with pytest.raises(UnknownBandError, match="outside the N_DL range of band 3"):
        earfcn_to_hz(1950, band=3)


def test_ambiguity_is_raised_not_guessed(monkeypatch):
    """If overlapping bands are ever transcribed, resolution must refuse to guess."""
    band3 = LTE_DL_BANDS[3]
    overlapping = type(band3)(
        band=9,  # fabricated row, invented for this test — do NOT transcribe it
        f_dl_low_hz=band3.f_dl_low_hz,
        f_dl_high_hz=band3.f_dl_high_hz,
        n_offs_dl=3800,
        n_dl_min=3800,
        n_dl_max=3800 + (band3.n_dl_max - band3.n_dl_min),
        duplex=DuplexMode.FDD,
    )
    monkeypatch.setitem(LTE_DL_BANDS, 9, overlapping)
    with pytest.raises(AmbiguousBandError, match=r"\[3, 9\]"):
        hz_to_earfcn(1_845_000_000.0)
    assert hz_to_earfcn(1_845_000_000.0, band=3) == 1600


# --- raster ----------------------------------------------------------------


def test_off_raster_frequency_is_rejected():
    with pytest.raises(OffRasterError, match="1600 and 1601"):
        hz_to_earfcn(1_845_040_000.0)


def test_nearest_earfcn_snaps_down_and_reports_offset():
    match = nearest_earfcn(1_845_040_000.0)
    assert (match.earfcn, match.band) == (1600, 3)
    assert match.freq_hz == 1_845_000_000.0
    assert match.offset_hz == 40_000.0


def test_nearest_earfcn_snaps_up_and_reports_negative_offset():
    match = nearest_earfcn(1_845_060_000.0)
    assert match.earfcn == 1601
    assert match.freq_hz == 1_845_100_000.0
    assert match.offset_hz == -40_000.0


def test_nearest_earfcn_exact_half_step_rounds_down():
    match = nearest_earfcn(1_845_050_000.0)
    assert match.earfcn == 1600
    assert match.offset_hz == 50_000.0


def test_nearest_earfcn_on_raster_has_zero_offset():
    match = nearest_earfcn(1_845_000_000.0)
    assert match.earfcn == 1600
    assert match.offset_hz == 0.0


def test_nearest_earfcn_clamps_at_band_edges():
    """Half a step outside the outermost channels still resolves."""
    top = nearest_earfcn(2_169_930_000.0)          # band 1, above the top channel
    assert (top.earfcn, top.freq_hz) == (599, 2_169_900_000.0)
    assert top.offset_hz == 30_000.0

    # Band 20's bottom edge sits inside band 28, so this one needs band=.
    bottom = nearest_earfcn(790_980_000.0, band=20)  # below band 20's F_DL_low
    assert (bottom.earfcn, bottom.freq_hz) == (6150, 791_000_000.0)
    assert bottom.offset_hz == -20_000.0


def test_nearest_earfcn_still_rejects_a_frequency_outside_every_band():
    with pytest.raises(UnknownBandError):
        nearest_earfcn(1_950_000_000.0)


# --- input hygiene ---------------------------------------------------------


def test_sub_hertz_float_noise_is_tolerated():
    assert hz_to_earfcn(1_844_999_999.9999998) == 1600


def test_non_finite_frequency_raises():
    with pytest.raises(ArfcnError, match="finite"):
        hz_to_earfcn(float("nan"))


def test_non_integer_earfcn_raises():
    with pytest.raises(ArfcnError, match="must be an int"):
        earfcn_to_hz(1600.0)  # type: ignore[arg-type]
