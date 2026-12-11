# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for UARFCN <-> frequency conversion (3GPP TS 25.101 §5.4.3, §5.4.4).

The values in KNOWN_CHANNELS are hand-worked from

    N_D = 5 * (F_DL - F_DL_Offset)      [MHz]

using TS 25.101 Table 5.1's formula offsets and cross-checked against
Table 5.2's assigned N_D ranges. If a row in
cellscan/model/wcdma_constants.py is ever corrected against the document,
these fail loudly — which is the point.

The invented off-raster examples test coherent loss at two nonzero offsets.
"""

from __future__ import annotations

import math

import pytest

from cellscan.model.arfcn import (
    AmbiguousBandError,
    ArfcnError,
    OffRasterError,
    UnknownBandError,
    check_uarfcn_raster,
    hz_to_uarfcn,
    lte_bands_overlapping_utra_dl,
    nearest_uarfcn,
    uarfcn_to_hz,
    utra_bands_containing_hz,
)
from cellscan.model.wcdma_constants import (
    CHIP_RATE_CPS,
    PSC_LENGTH_CHIPS,
    UARFCN_PER_MHZ,
    UARFCN_STEP_HZ,
    UTRA_DL_BANDS,
)

# (UTRA band, UARFCN, frequency in Hz), worked by hand from Table 5.1.
KNOWN_CHANNELS = [
    # Band VIII: F_DL_Offset = 340 MHz, so N_D = 5 * (F_MHz - 340).
    (8, 2937, 927_400_000),      # F_DL_low  — Table 5.2 lowest assigned
    (8, 3012, 942_400_000),      # synthetic in-band channel
    (8, 3086, 957_200_000),      # synthetic channel near the upper edge
    (8, 3088, 957_600_000),      # F_DL_high — Table 5.2 highest assigned
    # Band I: F_DL_Offset = 0, so N_D = 5 * F_MHz.
    (1, 10562, 2_112_400_000),   # F_DL_low
    (1, 10612, 2_122_400_000),
    (1, 10649, 2_129_800_000),
    (1, 10700, 2_140_000_000),
    (1, 10712, 2_142_400_000),
    (1, 10838, 2_167_600_000),   # F_DL_high
]

# (test centre Hz, nearest UARFCN, exact Hz, offset Hz, coherent loss dB).
# The loss column is |sinc(Δf · 256/3.84e6)| in dB and is what makes these
# rows matter: a 25–50 kHz miss is not a rounding detail for a 256-chip
# coherent correlator.
OFF_RASTER_TEST_CENTRES = [
    (2_144_350_000, 10722, 2_144_400_000, -50_000, -21.65),
    (2_148_025_000, 10740, 2_148_000_000, +25_000, -15.63),
    (2_132_950_000, 10665, 2_133_000_000, -50_000, -21.65),
]

ON_RASTER_TEST_CENTRES = [942_400_000, 952_800_000, 2_124_200_000]


@pytest.mark.parametrize(("band", "uarfcn", "hz"), KNOWN_CHANNELS)
def test_hz_to_uarfcn_round_trip(band: int, uarfcn: int, hz: int) -> None:
    assert hz_to_uarfcn(hz) == uarfcn
    assert hz_to_uarfcn(hz, band=band) == uarfcn
    assert uarfcn_to_hz(uarfcn) == float(hz)
    assert uarfcn_to_hz(uarfcn, band=band) == float(hz)


@pytest.mark.parametrize(("band", "uarfcn", "hz"), KNOWN_CHANNELS)
def test_formula_matches_spec_directly(band: int, uarfcn: int, hz: int) -> None:
    """N_D = 5 * (F_DL - F_DL_Offset), computed here rather than looked up."""
    offset_hz = UTRA_DL_BANDS[band].f_dl_offset_hz
    assert uarfcn == UARFCN_PER_MHZ * (hz - offset_hz) // 1_000_000


@pytest.mark.parametrize("hz", ON_RASTER_TEST_CENTRES)
def test_confirmed_and_marginal_rows_are_on_raster(hz: int) -> None:
    """Every Stage A row that produced a peak sits exactly on the raster."""
    match = nearest_uarfcn(hz)
    assert match.on_raster
    assert match.offset_hz == 0.0
    assert match.coherent_loss_db() == 0.0
    assert hz_to_uarfcn(hz) == match.uarfcn  # strict conversion accepts it


@pytest.mark.parametrize(
    ("hz", "uarfcn", "exact_hz", "offset_hz", "loss_db"), OFF_RASTER_TEST_CENTRES
)
def test_failed_rows_are_off_raster_by_a_costly_amount(
    hz: int, uarfcn: int, exact_hz: int, offset_hz: int, loss_db: float
) -> None:
    """Every Stage A row that failed is off-raster, and by how much it costs."""
    with pytest.raises(OffRasterError):
        hz_to_uarfcn(hz)

    match = nearest_uarfcn(hz)
    assert not match.on_raster
    assert match.uarfcn == uarfcn
    assert match.freq_hz == float(exact_hz)
    assert match.offset_hz == float(offset_hz)
    assert match.coherent_loss_db() == pytest.approx(loss_db, abs=0.01)


def test_coherent_loss_is_the_sinc_of_the_correlation_window() -> None:
    """The loss model, checked against the closed form rather than a constant.

    This is the arithmetic the whole Stage A2 hypothesis rests on, so it is
    computed two independent ways: the dataclass's numpy sinc, and math.sin
    here.
    """
    t_s = PSC_LENGTH_CHIPS / CHIP_RATE_CPS
    assert t_s == pytest.approx(66.667e-6, abs=1e-9)
    for offset_hz in (1_000, 4_000, 25_000, 50_000):
        x = math.pi * offset_hz * t_s
        expected_db = 20.0 * math.log10(abs(math.sin(x) / x))
        match = nearest_uarfcn(2_122_400_000 + offset_hz)
        assert match.offset_hz == float(offset_hz)
        assert match.coherent_loss_db() == pytest.approx(expected_db, abs=1e-6)


def test_stage_a_cfo_tolerance_is_consistent_with_the_raster_failures() -> None:
    """4 kHz costs ~1 dB; 25–50 kHz costs 15–22 dB. Not a contradiction.

    tests/test_wcdma_spike.py asserts the detector survives a 4 kHz CFO. That
    was read as evidence the correlator is offset-tolerant. It is not: sinc
    falls off far faster than linearly, and the gap between the tolerated
    offset and the catalogue's raster error is more than 14 dB.
    """
    tolerated = nearest_uarfcn(2_122_400_000 + 4_000).coherent_loss_db()
    worst_raster_miss = nearest_uarfcn(2_142_350_000).coherent_loss_db()
    assert tolerated > -1.1
    assert worst_raster_miss < -20.0
    assert tolerated - worst_raster_miss > 14.0


def test_nearest_uarfcn_ties_round_down() -> None:
    """Exactly half a step between two channels rounds to the lower UARFCN,
    matching nearest_earfcn's documented convention."""
    match = nearest_uarfcn(2_122_400_000 + UARFCN_STEP_HZ // 2)
    assert match.uarfcn == 10612
    assert match.offset_hz == float(UARFCN_STEP_HZ // 2)


def test_nearest_uarfcn_clamps_into_the_assigned_range() -> None:
    """Half a step below F_DL_low still snaps to the lowest assigned channel."""
    row = UTRA_DL_BANDS[8]
    match = nearest_uarfcn(row.f_dl_low_hz - UARFCN_STEP_HZ // 2 + 1)
    assert match.uarfcn == row.n_dl_min
    assert match.freq_hz == float(row.f_dl_low_hz)


def test_check_uarfcn_raster_warns_but_returns_the_real_channel(caplog) -> None:
    with caplog.at_level("WARNING", logger="cellscan.model.arfcn"):
        match = check_uarfcn_raster(2_142_350_000)
    assert match.uarfcn == 10712
    assert match.freq_hz == 2_142_400_000.0
    assert "off the 200000 Hz UTRA channel raster" in caplog.text
    assert "-21.7 dB" in caplog.text or "-21.6 dB" in caplog.text


def test_check_uarfcn_raster_is_silent_on_raster(caplog) -> None:
    with caplog.at_level("WARNING", logger="cellscan.model.arfcn"):
        match = check_uarfcn_raster(957_400_000)
    assert match.on_raster
    assert caplog.text == ""


def test_check_uarfcn_raster_strict_refuses() -> None:
    with pytest.raises(OffRasterError, match="nearest real channel is UARFCN 10712"):
        check_uarfcn_raster(2_142_350_000, strict=True)


def test_band_edges_and_ranges_agree_with_table_5_2() -> None:
    """Table 5.1's frequency range and Table 5.2's N_D range are one fact.

    UtraDlBand.__post_init__ already enforces this at import; asserting it
    here too means a broken transcription fails as a test, not only as an
    ImportError somewhere unrelated.
    """
    for band, row in UTRA_DL_BANDS.items():
        assert hz_to_uarfcn(row.f_dl_low_hz, band=band) == row.n_dl_min
        assert hz_to_uarfcn(row.f_dl_high_hz, band=band) == row.n_dl_max
        span_hz = row.f_dl_high_hz - row.f_dl_low_hz
        channels = row.n_dl_max - row.n_dl_min
        assert span_hz == channels * UARFCN_STEP_HZ


def test_bands_1_and_8_have_no_additional_100khz_channels() -> None:
    """TS 25.101 Table 5.2 DL "Additional" column is "-" for both.

    Load-bearing: if either band had 100 kHz-shifted channels, an off-raster
    catalogue centre might be a legal carrier after all and the whole Stage A2
    hypothesis would be unsound.
    """
    for row in UTRA_DL_BANDS.values():
        assert row.has_additional_channels is False


def test_populated_utra_bands_do_not_overlap_each_other() -> None:
    for band, row in UTRA_DL_BANDS.items():
        assert utra_bands_containing_hz(row.f_dl_low_hz) == [band]
        assert utra_bands_containing_hz(row.f_dl_high_hz) == [band]


def test_utra_bands_overlap_only_their_same_numbered_lte_band() -> None:
    """The M1b overlap discipline applied across the LTE and UTRA tables.

    UTRA band 1's downlink lies wholly inside E-UTRA band 1's, and UTRA band
    8's inside E-UTRA band 8's, so the two numbering schemes agree and no
    band= requirement arises from the collision. This is computed, not
    assumed; adding a UTRA band that overlaps a differently numbered LTE band
    breaks this test, which is the intended alarm.
    """
    assert lte_bands_overlapping_utra_dl() == {1: [1], 8: [8]}


def test_unknown_band_and_bad_types_raise() -> None:
    with pytest.raises(UnknownBandError):
        hz_to_uarfcn(1_800_000_000)
    with pytest.raises(UnknownBandError):
        hz_to_uarfcn(944_800_000, band=3)
    with pytest.raises(UnknownBandError):
        uarfcn_to_hz(1)
    with pytest.raises(UnknownBandError):
        uarfcn_to_hz(2988, band=1)
    with pytest.raises(ArfcnError):
        uarfcn_to_hz(2988.0)  # type: ignore[arg-type]
    with pytest.raises(ArfcnError):
        uarfcn_to_hz(True)  # type: ignore[arg-type]
    with pytest.raises(ArfcnError):
        hz_to_uarfcn(float("nan"))


def test_ambiguous_band_error_is_reachable_if_a_row_overlaps(monkeypatch) -> None:
    """Bands 1 and 8 are disjoint, so the M1b guard is proven with a fabricated
    row — the same technique tests/test_arfcn.py used before the LTE table
    acquired real overlaps. TS 25.101 band X's downlink range is identical to
    band I's, so this is the situation the guard exists for, not a hypothetical.
    """
    from cellscan.model import arfcn as arfcn_mod
    from cellscan.model.wcdma_constants import UtraDlBand

    band_x = UtraDlBand(
        band=10,
        f_dl_offset_hz=1_490_000_000,
        f_dl_low_hz=2_112_400_000,
        f_dl_high_hz=2_167_600_000,
        n_dl_min=3112,
        n_dl_max=3388,
        has_additional_channels=False,
    )
    monkeypatch.setitem(arfcn_mod.UTRA_DL_BANDS, 10, band_x)
    assert utra_bands_containing_hz(2_122_400_000) == [1, 10]
    with pytest.raises(AmbiguousBandError, match=r"UTRA bands \[1, 10\]"):
        hz_to_uarfcn(2_122_400_000)
    assert hz_to_uarfcn(2_122_400_000, band=1) == 10612
    assert hz_to_uarfcn(2_122_400_000, band=10) == 3162
