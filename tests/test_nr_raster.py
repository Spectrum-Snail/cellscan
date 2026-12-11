# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage 0 — NR-ARFCN and GSCN rasters, and the NR downlink band table.

The worked examples below are the point of this file. Two rasters were
implemented from TS 38.101-1 §5.4.2/§5.4.3 formulas; TS 38.104 Table 5.4.3.3-1
lists, per band, the GSCN a UE actually searches. Those are independently
sourced numbers, so crossing them checks that the formulas were implemented
*correctly* rather than merely plausibly — the check docs/ROADMAP.md M12
Stage A2 shows the cost of skipping.

No hardware, no IQ, no detector.
"""

from __future__ import annotations

import dataclasses

import pytest

from cellscan.model.arfcn import (
    OffRasterError,
    OutOfRasterRangeError,
    UnknownBandError,
    applicable_gscn,
    enumerate_gscn,
    gscn_to_hz,
    hz_to_gscn,
    hz_to_nrarfcn,
    nrarfcn_to_hz,
)
from cellscan.model.nr_constants import (
    DEVICE_TUNE_HIGH_HZ,
    DEVICE_TUNE_LOW_HZ,
    FR2_LOW_HZ,
    GSCN_MAX,
    GSCN_MIN,
    GSCN_RANGES,
    GSCN_SUB3_M_VALUES,
    NR_ARFCN_RANGES,
    NR_DL_BANDS,
    NRARFCN_MAX,
    NRARFCN_MIN,
    Duplex,
    bands_within_device_range,
)


# ---------------------------------------------------------------------------
# NR-ARFCN — TS 38.101-1 §5.4.2.1, Table 5.4.2.1-1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hz, nrarfcn",
    [
        # Range 1, delta_F_Global = 5 kHz, F_REF-Offs = 0, N_REF-Offs = 0:
        # N_REF is simply F / 5 kHz.
        (0, 0),
        (5_000, 1),
        # An invented frequency on the 5 kHz raster.
        (1_845_000_000, 369_000),
        (2_999_995_000, 599_999),  # top of range 1
        # Range 2, 15 kHz step anchored at 3000 MHz / N_REF 600000.
        (3_000_000_000, 600_000),
        (3_600_000_000, 640_000),
        (24_249_990_000, 2_016_666),  # top of range 2
        # Range 3, 60 kHz step anchored at 24250.08 MHz / N_REF 2016667.
        (24_250_080_000, 2_016_667),
        (99_999_960_000, 3_279_165),  # top of range 3
    ],
)
def test_nrarfcn_round_trip(hz: int, nrarfcn: int) -> None:
    assert hz_to_nrarfcn(hz) == nrarfcn
    assert nrarfcn_to_hz(nrarfcn) == float(hz)


def test_nrarfcn_ranges_abut_without_gaps() -> None:
    """Table 5.4.2.1-1's three rows must partition 0-100 GHz exactly."""
    for lower, upper in zip(NR_ARFCN_RANGES, NR_ARFCN_RANGES[1:]):
        assert lower.f_high_hz == upper.f_low_hz
        assert lower.n_ref_max + 1 == upper.n_ref_min


def test_nrarfcn_rejects_off_raster_frequency() -> None:
    # 2.5 kHz is half a step below 3 GHz: a real frequency, not a channel.
    with pytest.raises(OffRasterError) as exc:
        hz_to_nrarfcn(1_852_502_500)
    assert "5000 Hz global channel raster" in str(exc.value)
    assert "370500 and 370501" in str(exc.value)


def test_nrarfcn_rejects_out_of_range() -> None:
    with pytest.raises(OutOfRasterRangeError):
        nrarfcn_to_hz(NRARFCN_MAX + 1)
    with pytest.raises(OutOfRasterRangeError):
        nrarfcn_to_hz(NRARFCN_MIN - 1)
    with pytest.raises(OutOfRasterRangeError):
        hz_to_nrarfcn(100_000_000_000)


def test_nrarfcn_rejects_non_int() -> None:
    with pytest.raises(Exception):
        nrarfcn_to_hz(370_500.0)  # type: ignore[arg-type]
    with pytest.raises(Exception):
        nrarfcn_to_hz(True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# GSCN — TS 38.101-1 §5.4.3.1, Table 5.4.3.1-1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gscn, hz",
    [
        # Sub-3 GHz: SS_REF = N * 1200 kHz + M * 50 kHz, GSCN = 3N + (M-3)/2.
        # GSCN mod 3 == 2 -> M = 1, == 0 -> M = 3, == 1 -> M = 5.
        (2, 1_250_000),        # N=1, M=1 -- the bottom of the raster
        (3, 1_350_000),        # N=1, M=3
        (4, 1_450_000),        # N=1, M=5
        (5, 2_450_000),        # N=2, M=1 -- the 50 kHz vernier wraps into N
        (4517, 1_807_250_000),  # N=1506, M=1 -- first GSCN of n3
        (5279, 2_112_050_000),  # N=1760, M=1 -- first GSCN of n1
        (7498, 2_999_050_000),  # N=2499, M=5 -- top of the sub-3 GHz raster
        # 3-24.25 GHz: SS_REF = 3000 MHz + N * 1.44 MHz, GSCN = 7499 + N.
        (7499, 3_000_000_000),
        (7711, 3_305_280_000),  # first GSCN of n78
        (22_255, 24_248_640_000),
        # Above 24.25 GHz: 24250.08 MHz + N * 17.28 MHz, GSCN = 22256 + N.
        (22_256, 24_250_080_000),
        (26_639, 99_988_320_000),
    ],
)
def test_gscn_round_trip(gscn: int, hz: int) -> None:
    assert gscn_to_hz(gscn) == float(hz)
    assert hz_to_gscn(hz) == gscn


def test_gscn_is_monotonic_and_dense_across_the_m_vernier() -> None:
    """Consecutive GSCN must step 100 kHz within an N and 1.0 MHz across one.

    This is the part of §5.4.3.1 easiest to get wrong: M = 1/3/5 are three
    candidates 100 kHz apart inside one N (M * 50 kHz for M = 1, 3, 5), and
    (M-3)/2 has to interleave them with the 1.2 MHz N steps -- leaving a
    1.0 MHz gap from M=5 to the next N's M=1 -- so ordering never breaks.
    """
    freqs = [gscn_to_hz(g) for g in range(2, 400)]
    deltas = {b - a for a, b in zip(freqs, freqs[1:])}
    assert deltas == {100_000.0, 1_000_000.0}


def test_gscn_covers_only_the_three_legal_m_values() -> None:
    for gscn in range(2, 200):
        hz = int(gscn_to_hz(gscn))
        assert (hz % 1_200_000) // 50_000 in GSCN_SUB3_M_VALUES


def test_gscn_rejects_off_raster_frequency() -> None:
    # A legal NR-ARFCN that is not a GSCN: the two rasters are different grids.
    assert hz_to_nrarfcn(1_807_200_000) == 361_440
    with pytest.raises(OffRasterError):
        hz_to_gscn(1_807_200_000)  # N=1506, M=0 -- M=0 is not in {1,3,5}
    with pytest.raises(OffRasterError):
        hz_to_gscn(1_807_260_000)  # not a whole number of 50 kHz


def test_gscn_rejects_out_of_range() -> None:
    with pytest.raises(OutOfRasterRangeError):
        gscn_to_hz(GSCN_MIN - 1)
    with pytest.raises(OutOfRasterRangeError):
        gscn_to_hz(GSCN_MAX + 1)
    with pytest.raises(OutOfRasterRangeError):
        hz_to_gscn(100_000_000_000)


def test_gscn_ranges_match_table_edges() -> None:
    """Each Table 5.4.3.1-1 row's GSCN extremes must land inside its row."""
    for row in GSCN_RANGES:
        assert row.f_low_hz <= gscn_to_hz(row.gscn_min) < row.f_high_hz
        assert row.f_low_hz <= gscn_to_hz(row.gscn_max) < row.f_high_hz


# ---------------------------------------------------------------------------
# enumerate_gscn cross-checked against TS 38.104 Table 5.4.3.3-1
# ---------------------------------------------------------------------------

# TS 38.104 Table 5.4.3.3-1 <First>-<Step>-<Last>, transcribed in
# nr_constants.NR_DL_BANDS and restated here so the test asserts against
# literals rather than against the table it is checking.
TABLE_5_4_3_3_1 = {
    1: (5279, 1, 5419),
    3: (4517, 1, 4693),
    7: (6554, 1, 6718),
    8: (2318, 1, 2395),
    20: (1982, 1, 2047),
    28: (1901, 1, 2002),
    40: (5756, 1, 5995),
    78: (7711, 1, 8051),
}


@pytest.mark.parametrize("band", sorted(TABLE_5_4_3_3_1))
def test_table_5_4_3_3_1_entries_fall_inside_the_band(band: int) -> None:
    """The cross-check the gate asks for, on eight bands.

    Every GSCN TS 38.104 says a UE must search in this band has to map, via
    the §5.4.3.1 formula implemented here, to a frequency inside the band's
    downlink range from TS 38.101-1 Table 5.2-1. Three numbers from three
    different tables have to agree; a sign error, a wrong M mapping, or a
    misread step would break it.
    """
    first, step, last = TABLE_5_4_3_3_1[band]
    row = NR_DL_BANDS[band]
    for gscn in range(first, last + 1, step):
        hz = gscn_to_hz(gscn)
        assert row.f_dl_low_hz <= hz <= row.f_dl_high_hz, (
            f"GSCN {gscn} -> {hz} Hz is outside n{band} "
            f"({row.f_dl_low_hz}-{row.f_dl_high_hz} Hz)"
        )


@pytest.mark.parametrize("band", sorted(TABLE_5_4_3_3_1))
def test_enumerate_gscn_is_a_superset_of_the_38_104_entries(band: int) -> None:
    """The formula-derived in-band raster must contain the table's entries.

    Superset, not equality: TS 38.104 drops entries within roughly half an
    SSB (20 RB) of a band edge, so the enumeration is legitimately wider.
    Equality would be the wrong assertion and would fail on every band.
    """
    enumerated = {e.gscn for e in enumerate_gscn(band)}
    applicable = {e.gscn for e in applicable_gscn(band)}
    assert applicable
    assert applicable <= enumerated


@pytest.mark.parametrize(
    "band, first, last, count",
    [
        # Worked examples, computed by hand from §5.4.3.1 and checked above:
        #   n3  1805-1880 MHz: GSCN 4513 -> N=1505,M=1 -> 1806.05 MHz (first
        #       raster point at or above 1805) ... 4699 -> N=1567,M=5 ->
        #       1880.65 is out, so 4699 -> N=1566,M=5 -> 1879.45 MHz.
        (3, 4513, 4699, 187),
        # n1  2110-2170 MHz.
        (1, 5276, 5425, 150),
        # n78 3300-3800 MHz, above 3 GHz: plain 1.44 MHz steps, so
        #   (3800-3300)/1.44 = 347.2 -> 347 points.
        (78, 7708, 8054, 347),
    ],
)
def test_enumerate_gscn_endpoints(band: int, first: int, last: int, count: int) -> None:
    entries = enumerate_gscn(band)
    row = NR_DL_BANDS[band]
    assert entries[0].gscn == first
    assert entries[-1].gscn == last
    assert len(entries) == count
    # Bracketing: nothing outside the band, and nothing missed just inside it.
    assert row.f_dl_low_hz <= entries[0].freq_hz
    assert entries[-1].freq_hz <= row.f_dl_high_hz
    assert gscn_to_hz(first - 1) < row.f_dl_low_hz
    assert gscn_to_hz(last + 1) > row.f_dl_high_hz
    assert [e.gscn for e in entries] == list(range(first, last + 1))


def test_enumerate_gscn_frequencies_round_trip() -> None:
    for entry in enumerate_gscn(8):
        assert hz_to_gscn(entry.freq_hz) == entry.gscn


def test_applicable_gscn_honours_step_size() -> None:
    """n41's 15 kHz row steps by 3, not 1 -- the only such band transcribed."""
    entries = applicable_gscn(41, ssb_scs_khz=15)
    assert entries[0].gscn == 6246
    assert entries[-1].gscn == 6717
    assert {b.gscn - a.gscn for a, b in zip(entries, entries[1:])} == {3}


def test_applicable_gscn_merges_scs_rows_when_unfiltered() -> None:
    merged = {e.gscn for e in applicable_gscn(41)}
    fifteen = {e.gscn for e in applicable_gscn(41, ssb_scs_khz=15)}
    thirty = {e.gscn for e in applicable_gscn(41, ssb_scs_khz=30)}
    assert merged == fifteen | thirty
    assert fifteen and thirty and fifteen != thirty


def test_applicable_gscn_raises_for_a_band_with_an_empty_row(monkeypatch) -> None:
    """A band whose Table 5.4.3.3-1 row is not transcribed fails loudly.

    No transcribed band is in that state since D80 resolved n38, so the
    condition is constructed: n38's row is emptied for the duration of the test.
    """
    monkeypatch.setitem(
        NR_DL_BANDS, 38, dataclasses.replace(NR_DL_BANDS[38], ss_raster=())
    )
    with pytest.raises(UnknownBandError, match="TODO"):
        applicable_gscn(38)
    # ...but the formula-derived enumeration still works for it.
    assert len(enumerate_gscn(38)) > 0


def test_applicable_gscn_raises_for_unknown_scs() -> None:
    with pytest.raises(UnknownBandError, match="SSB SCS"):
        applicable_gscn(3, ssb_scs_khz=30)


def test_unknown_band_raises_rather_than_approximating() -> None:
    for fn in (enumerate_gscn, applicable_gscn):
        with pytest.raises(UnknownBandError, match="TODO"):
            fn(2)


# ---------------------------------------------------------------------------
# NR_DL_BANDS
# ---------------------------------------------------------------------------


def test_every_transcribed_band_is_tunable_by_the_device() -> None:
    """The table's stated scope: only bands the hardware can reach."""
    assert bands_within_device_range() == sorted(NR_DL_BANDS)
    for row in NR_DL_BANDS.values():
        assert DEVICE_TUNE_LOW_HZ <= row.f_dl_low_hz
        assert row.f_dl_high_hz <= DEVICE_TUNE_HIGH_HZ


def test_no_fr2_band_is_transcribed() -> None:
    """FR2's floor is above every supported device variant's ceiling."""
    assert DEVICE_TUNE_HIGH_HZ < FR2_LOW_HZ
    for row in NR_DL_BANDS.values():
        assert row.f_dl_high_hz < FR2_LOW_HZ


def test_every_band_records_duplex_mode() -> None:
    """M1b's rule, carried into the NR table."""
    expected = {
        1: Duplex.FDD, 3: Duplex.FDD, 7: Duplex.FDD, 8: Duplex.FDD,
        20: Duplex.FDD, 28: Duplex.FDD,
        38: Duplex.TDD, 40: Duplex.TDD, 41: Duplex.TDD, 78: Duplex.TDD,
    }
    assert {b: r.duplex for b, r in NR_DL_BANDS.items()} == expected


def test_band_edges_are_ordered_and_named() -> None:
    for band, row in NR_DL_BANDS.items():
        assert row.f_dl_low_hz < row.f_dl_high_hz
        assert row.band == band
        assert row.name == f"n{band}"


# ---------------------------------------------------------------------------
# D80: every in-scope band's row pinned to the supplied TS 38.104 v17.6.0
# Table 5.4.3.3-1 (docs/spec/TS38104_v17.6.0_Table_5.4.3.3-1.txt)
# ---------------------------------------------------------------------------

# (SCS kHz, pattern, first, step, last), literals typed from the supplied table.
SUPPLIED_ROWS = {
    1: [(15, "Case A", 5279, 1, 5419)],
    3: [(15, "Case A", 4517, 1, 4693)],
    7: [(15, "Case A", 6554, 1, 6718)],
    8: [(15, "Case A", 2318, 1, 2395)],
    20: [(15, "Case A", 1982, 1, 2047)],
    28: [(15, "Case A", 1901, 1, 2002)],
    40: [(15, "Case A", 5756, 1, 5995)],
    41: [(15, "Case A", 6246, 3, 6717), (30, "Case C", 6252, 3, 6714)],
    78: [(30, "Case C", 7711, 1, 8051)],
}
# NOTE 2 of the same table: n38's 15 kHz Case A row is this explicit list.
SUPPLIED_N38_NOTE2 = (6432, 6443, 6457, 6468, 6479, 6493, 6507, 6518, 6532, 6543)
SUPPLIED_N38_30KHZ = (30, "Case C", 6437, 1, 6538)


@pytest.mark.parametrize("band", sorted(SUPPLIED_ROWS))
def test_band_row_matches_the_supplied_table(band: int) -> None:
    got = [
        (e.ssb_scs_khz, e.ss_block_pattern, e.first, e.step, e.last)
        for e in NR_DL_BANDS[band].ss_raster
    ]
    assert got == SUPPLIED_ROWS[band]
    assert all(not e.explicit_gscns for e in NR_DL_BANDS[band].ss_raster)


def test_n38_rows_match_the_supplied_table_and_note_2() -> None:
    fifteen, thirty = NR_DL_BANDS[38].ss_raster
    assert (fifteen.ssb_scs_khz, fifteen.ss_block_pattern) == (15, "Case A")
    # An explicit list, not a range: 6433..6442 etc. are not on the raster.
    assert fifteen.explicit_gscns == SUPPLIED_N38_NOTE2
    assert fifteen.gscns() == list(SUPPLIED_N38_NOTE2)
    assert 6433 not in fifteen.gscns()
    assert (
        thirty.ssb_scs_khz, thirty.ss_block_pattern,
        thirty.first, thirty.step, thirty.last,
    ) == SUPPLIED_N38_30KHZ
    assert len(thirty.gscns()) == 102


def test_every_in_scope_band_is_pinned() -> None:
    assert set(SUPPLIED_ROWS) | {38} == set(NR_DL_BANDS)


def test_n38_raster_points_lie_inside_the_band() -> None:
    row = NR_DL_BANDS[38]
    for entry in row.ss_raster:
        for gscn in entry.gscns():
            assert row.f_dl_low_hz <= gscn_to_hz(gscn) <= row.f_dl_high_hz


def test_applicable_gscn_n38_honours_the_explicit_list() -> None:
    assert [e.gscn for e in applicable_gscn(38, ssb_scs_khz=15)] == list(
        SUPPLIED_N38_NOTE2
    )
    assert len(applicable_gscn(38, ssb_scs_khz=30)) == 102
    # Merged: the list is a subset of the 30 kHz range except its own members
    # outside 6437..6538 (6432, 6543).
    assert {e.gscn for e in applicable_gscn(38)} == set(
        range(6437, 6539)
    ) | {6432, 6543}


def test_explicit_list_entry_validates() -> None:
    from cellscan.model.nr_constants import GscnRasterEntry

    e = GscnRasterEntry.from_list(15, "Case A", (5032, 5043, 5054))
    assert (e.first, e.step, e.last) == (5032, 0, 5054)
    assert e.gscns() == [5032, 5043, 5054]
    with pytest.raises(ValueError):
        GscnRasterEntry.from_list(15, "Case A", ())
    with pytest.raises(ValueError):
        GscnRasterEntry.from_list(15, "Case A", (5043, 5032))
    with pytest.raises(ValueError):
        GscnRasterEntry(15, "Case A", 5032, 1, 5054, (5032, 5043, 5054))


def test_n41_30khz_raster_contains_a_gscn_on_the_row() -> None:
    """GSCN 6648 (2659.35 MHz) is on n41's
    30 kHz Case C row 6252 <3> 6714: (6648 - 6252) = 396 = 3 * 132."""
    assert 6648 in NR_DL_BANDS[41].ss_raster[1].gscns()
    assert (6648 - 6252) % 3 == 0 and 6252 <= 6648 <= 6714
    assert gscn_to_hz(6648) == 2_659_350_000
