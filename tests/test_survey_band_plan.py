# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage 0 — the band plan and the tile plan.

Coverage completeness is the whole of Gate 0, and a missing band is a silent
failure no later stage catches, so the coverage test here is a proof over the
real plan rather than a spot check.
"""

from __future__ import annotations

import math

import pytest

from cellscan.model.gsm_constants import GSM_ARFCN_BANDS
from cellscan.model.lte_constants import LTE_DL_BANDS
from cellscan.model.nr_constants import NR_DL_BANDS
from cellscan.model.wcdma_constants import UTRA_DL_BANDS
from cellscan.survey.band_plan import (
    SURVEY_SAMPLE_RATE_HZ,
    TILE_OVERLAP_FRACTION,
    TILE_PASSBAND_HZ,
    USEFUL_BANDWIDTH_FRACTION,
    DlRange,
    Rat,
    SweepSegment,
    in_scope_ranges,
    sweep_segments,
    tile_coverage_gaps,
    tile_plan,
)


# --- the band plan is derived, not re-transcribed ---------------------------


def test_every_band_table_row_is_in_scope():
    """The plan is the union of the four existing tables and nothing else."""
    ranges = in_scope_ranges()
    by_rat: dict[Rat, set[str]] = {}
    for r in ranges:
        by_rat.setdefault(r.rat, set()).add(r.band)

    assert by_rat[Rat.LTE] == {str(b) for b in LTE_DL_BANDS}
    assert by_rat[Rat.NR] == {f"n{b}" for b in NR_DL_BANDS}
    assert by_rat[Rat.WCDMA] == {str(b) for b in UTRA_DL_BANDS}
    assert by_rat[Rat.GSM] == {row.name for row in GSM_ARFCN_BANDS}
    # One entry per table row, not per band name: E-GSM-900 has two rows.
    assert len(ranges) == (
        len(LTE_DL_BANDS) + len(NR_DL_BANDS) + len(UTRA_DL_BANDS)
        + len(GSM_ARFCN_BANDS)
    )


@pytest.mark.parametrize("band", sorted(LTE_DL_BANDS))
def test_lte_range_is_the_table_row_verbatim(band):
    row = LTE_DL_BANDS[band]
    got = next(r for r in in_scope_ranges()
               if r.rat is Rat.LTE and r.band == str(band))
    assert (got.low_hz, got.high_hz) == (row.f_dl_low_hz, row.f_dl_high_hz)


@pytest.mark.parametrize("band", sorted(NR_DL_BANDS))
def test_nr_range_is_the_table_row_verbatim(band):
    row = NR_DL_BANDS[band]
    got = next(r for r in in_scope_ranges()
               if r.rat is Rat.NR and r.band == f"n{band}")
    assert (got.low_hz, got.high_hz) == (row.f_dl_low_hz, row.f_dl_high_hz)


def test_gsm_range_extends_half_a_channel_past_the_outer_arfcns():
    """GSM_ARFCN_BANDS stores centres; the sweep must cover the whole channel."""
    got = next(r for r in in_scope_ranges()
               if r.rat is Rat.GSM and r.band == "DCS-1800")
    # TS 45.005 §2 Table 2: ARFCN 512 = 1805.2 MHz DL, ARFCN 885 = 1879.8 MHz.
    assert got.low_hz == 1_805_100_000
    assert got.high_hz == 1_879_900_000


def test_wcdma_range_extends_half_a_carrier_past_the_outer_centres():
    """And that this really does widen the plan beyond the LTE band edges."""
    got = next(r for r in in_scope_ranges()
               if r.rat is Rat.WCDMA and r.band == "1")
    # TS 25.101 Table 5.1 band I DL carrier range 2112.4-2167.6 MHz, +/- 2.5 MHz.
    assert (got.low_hz, got.high_hz) == (2_109_900_000, 2_170_100_000)
    assert got.low_hz < LTE_DL_BANDS[1].f_dl_low_hz
    assert got.high_hz > LTE_DL_BANDS[1].f_dl_high_hz


def test_no_regulatory_assignment_narrows_a_range():
    """Guards docs/ROADMAP.md M15's "full 3GPP downlink range" rule.

    A regulatory narrowing would show up as a range strictly inside its own
    band-table row. Nothing may be.
    """
    for r in in_scope_ranges():
        if r.rat is Rat.LTE:
            row = LTE_DL_BANDS[int(r.band)]
        elif r.rat is Rat.NR:
            row = NR_DL_BANDS[int(r.band[1:])]
        else:
            continue
        assert r.low_hz <= row.f_dl_low_hz
        assert r.high_hz >= row.f_dl_high_hz


# --- segments ---------------------------------------------------------------


def test_segments_are_disjoint_and_ascending():
    segments = sweep_segments()
    assert segments
    for a, b in zip(segments, segments[1:]):
        assert a.high_hz < b.low_hz


def test_segments_cover_every_range():
    segments = sweep_segments()
    for r in in_scope_ranges():
        assert any(s.low_hz <= r.low_hz and r.high_hz <= s.high_hz
                   for s in segments), r


def test_overlapping_bands_merge_into_one_segment():
    """b41 (2496-2690) contains b38 and b7; they must be swept once, not thrice."""
    segment = next(s for s in sweep_segments() if s.low_hz == 2_496_000_000)
    assert segment.high_hz == 2_690_000_000
    bands = {(r.rat, r.band) for r in segment.sources}
    assert (Rat.LTE, "7") in bands and (Rat.LTE, "38") in bands


# --- capture geometry, confirmed against the capture tool ------------------------


@pytest.mark.requires_ota_backend
def test_useful_bandwidth_fraction_matches_capture_tool_default():
    """The capture tool default is 0.80078125 = 49.2/61.44."""
    assert USEFUL_BANDWIDTH_FRACTION == pytest.approx(0.80078125, abs=1e-12)
    assert TILE_PASSBAND_HZ == pytest.approx(49.2e6, abs=1.0)
    assert SURVEY_SAMPLE_RATE_HZ == 61_440_000.0


# --- the tile plan ----------------------------------------------------------


def test_tile_plan_covers_every_band_with_no_gap():
    """Gate 0. Proven over the real plan, not eyeballed."""
    assert tile_coverage_gaps() == []


def test_tile_coverage_gaps_finds_a_hole_when_there_is_one():
    """The coverage proof must be capable of failing.

    A passband narrower than the tile plan assumed leaves the seams open;
    if `tile_coverage_gaps` still returned [] it would be proving nothing.
    """
    tiles = tile_plan()
    gaps = tile_coverage_gaps(tiles, passband_override_hz=TILE_PASSBAND_HZ * 0.5)
    assert gaps
    assert all(low < high for _, _, low, high in gaps)


def test_realised_overlap_is_never_less_than_asked_for():
    tiles = tile_plan()
    by_segment: dict[tuple[int, int], list] = {}
    for t in tiles:
        by_segment.setdefault((t.segment_low_hz, t.segment_high_hz), []).append(t)
    max_step = TILE_PASSBAND_HZ * (1.0 - TILE_OVERLAP_FRACTION)
    for run in by_segment.values():
        for a, b in zip(run, run[1:]):
            assert b.centre_hz - a.centre_hz <= max_step + 1.0


def test_tiles_are_ordered_by_frequency_and_indexed_contiguously():
    tiles = tile_plan()
    assert [t.index for t in tiles] == list(range(len(tiles)))
    assert all(a.centre_hz < b.centre_hz for a, b in zip(tiles, tiles[1:]))


def test_tile_count_is_the_minimum_the_step_allows():
    """No segment gets a tile it does not need."""
    step = TILE_PASSBAND_HZ * (1.0 - TILE_OVERLAP_FRACTION)
    expected = 0
    for s in sweep_segments():
        if s.span_hz <= TILE_PASSBAND_HZ:
            expected += 1
        else:
            reach = s.span_hz - TILE_PASSBAND_HZ
            expected += int(math.ceil(reach / step)) + 1
    assert len(tile_plan()) == expected


def test_narrow_segment_gets_one_centred_tile():
    """A segment narrower than one passband must not be split."""
    narrow = SweepSegment(
        low_hz=1_000_000_000,
        high_hz=1_010_000_000,
        sources=(DlRange(Rat.LTE, "x", 1_000_000_000, 1_010_000_000),),
    )
    from cellscan.survey.band_plan import _segment_tile_centres

    centres = _segment_tile_centres(narrow, TILE_PASSBAND_HZ, TILE_OVERLAP_FRACTION)
    assert centres == [1_005_000_000]


def test_every_tile_centre_is_inside_the_device_tuning_range():
    from cellscan.model.nr_constants import DEVICE_TUNE_HIGH_HZ, DEVICE_TUNE_LOW_HZ

    for t in tile_plan():
        assert DEVICE_TUNE_LOW_HZ <= t.centre_hz <= DEVICE_TUNE_HIGH_HZ
