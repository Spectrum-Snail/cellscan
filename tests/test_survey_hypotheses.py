# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage B — raster hypothesis generation.

The stage's most important test is `test_every_candidate_centre_is_on_a_legal
_raster_point`, which sweeps synthetic blocks across many offsets and proves
from both directions -- index to frequency and frequency back to index -- that
no candidate centre is ever off-raster.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cellscan.model import arfcn
from cellscan.model.gsm_arfcn import gsm_arfcn_to_hz
from cellscan.model.lte_constants import (
    LTE_BANDWIDTH_HZ_TO_PRB,
    LTE_DL_BANDS,
    occupied_bandwidth_hz,
)
from cellscan.model.nr_constants import NR_DL_BANDS
from cellscan.model.wcdma_constants import UTRA_DL_BANDS
from cellscan.survey.hypotheses import (
    GSM_OCCUPIED_BANDWIDTH_HZ,
    MIN_COVERAGE_FRACTION,
    CandidateBudget,
    ChannelHypothesis,
    RasterKind,
    SurveyBlock,
    Technology,
    _centre_window_hz,
    blocks_from_jsonl,
    candidate_budget,
    hypotheses_for_block,
    hypotheses_for_blocks,
    rank_key,
    ssb_span_hz,
    stitch_blocks,
    top_n,
)
from cellscan.survey.occupancy import OccupiedBlock

# Invented carriers, one per technology, with the bandwidth each is decoded
# at. The generated sweep below puts an occupied block on each, and this stage
# has to turn each into a candidate at exactly that centre.
KNOWN_CARRIERS: tuple[tuple[float, Technology, float], ...] = (
    (944.800e6, Technology.WCDMA, 5e6),
    (945.800e6, Technology.GSM, 200e3),
    (1840.000e6, Technology.LTE, 15e6),
    (2140.000e6, Technology.WCDMA, 5e6),
    (2666.550e6, Technology.NR, None),         # an SSB (GSCN), see below
)


def block(low_hz: float, high_hz: float, **kw) -> SurveyBlock:
    """A synthetic block with plausible measurement fields."""
    return SurveyBlock(
        low_hz=low_hz,
        high_hz=high_hz,
        peak_hz=kw.get("peak_hz", 0.5 * (low_hz + high_hz)),
        peak_over_floor_db=kw.get("peak_over_floor_db", 20.0),
        n_bins=kw.get("n_bins", int((high_hz - low_hz) / 1875.0)),
        tiles=kw.get("tiles", (0,)),
    )


def raster_frequency(h: ChannelHypothesis) -> float:
    """Recompute a hypothesis's centre from its (band, index) via arfcn.py."""
    if h.raster_kind is RasterKind.GSM_ARFCN:
        return gsm_arfcn_to_hz(h.raster_index, h.band)
    if h.raster_kind is RasterKind.UARFCN:
        return arfcn.uarfcn_to_hz(h.raster_index, int(h.band))
    if h.raster_kind is RasterKind.EARFCN:
        return arfcn.earfcn_to_hz(h.raster_index, int(h.band))
    if h.raster_kind is RasterKind.GSCN:
        return arfcn.gscn_to_hz(h.raster_index)
    raise AssertionError(f"unhandled raster kind {h.raster_kind}")


def raster_index(h: ChannelHypothesis) -> int:
    """Recompute a hypothesis's index from its centre -- the other direction."""
    from cellscan.model.gsm_arfcn import hz_to_gsm_arfcn

    if h.raster_kind is RasterKind.GSM_ARFCN:
        return hz_to_gsm_arfcn(h.centre_hz)
    if h.raster_kind is RasterKind.UARFCN:
        return arfcn.hz_to_uarfcn(h.centre_hz, int(h.band))
    if h.raster_kind is RasterKind.EARFCN:
        return arfcn.hz_to_earfcn(h.centre_hz, int(h.band))
    if h.raster_kind is RasterKind.GSCN:
        return arfcn.hz_to_gscn(h.centre_hz)
    raise AssertionError(f"unhandled raster kind {h.raster_kind}")


# ---------------------------------------------------------------------------
# The stage's most important test
# ---------------------------------------------------------------------------

# Blocks are swept across the downlink of each populated band, at widths that
# exercise every technology's fitting rule.
SWEEP_REGIONS: tuple[tuple[str, float, float], ...] = (
    ("band 20 / n20", 791.0e6, 821.0e6),
    ("band 8 / n8 / GSM-900 / UTRA VIII", 925.0e6, 960.0e6),
    ("band 3 / n3 / DCS-1800", 1805.0e6, 1880.0e6),
    ("band 1 / n1 / UTRA I", 2110.0e6, 2170.0e6),
    ("bands 7 / 38 / 41 / n7 / n38 / n41", 2496.0e6, 2690.0e6),
    ("n78", 3300.0e6, 3800.0e6),
)


@pytest.mark.parametrize("width_hz", [200e3, 1.5e6, 5e6, 12e6, 41e6])
@pytest.mark.parametrize("name,low_hz,high_hz", SWEEP_REGIONS)
def test_every_candidate_centre_is_on_a_legal_raster_point(
    name, low_hz, high_hz, width_hz
):
    """No off-raster candidate is ever emitted. Design decision 2, executable.

    A block of the given width is walked across the region in steps that are
    deliberately coprime with every raster (13.7 kHz -- not a divisor of
    100 kHz, 200 kHz, 50 kHz or 1.2 MHz), so the block edges land at every
    kind of offset relative to every raster. For each candidate, the centre is
    recomputed *from the index* through arfcn.py, and the index is recomputed
    *from the centre* through the inverse conversion. Both must agree exactly.
    """
    step_hz = 13_700.0
    seen = 0
    start = low_hz - width_hz / 2.0
    n_steps = int((high_hz + width_hz / 2.0 - start) / step_hz)
    for i in range(0, n_steps, max(1, n_steps // 40)):
        b = block(start + i * step_hz, start + i * step_hz + width_hz)
        for h in hypotheses_for_block(b):
            seen += 1
            assert h.centre_hz == raster_frequency(h), (
                f"{name}: {h.technology.value} candidate at {h.centre_hz} Hz is "
                f"not what arfcn.py returns for index {h.raster_index}"
            )
            assert raster_index(h) == h.raster_index, (
                f"{name}: {h.centre_hz} Hz does not invert to index "
                f"{h.raster_index}"
            )
    # `seen` may legitimately be zero for a combination no legal channel fits
    # -- a 200 kHz block in band 20, where the narrowest channel is LTE's
    # 1.4 MHz. That the sweep is not vacuous overall is
    # `test_the_offset_sweep_is_not_vacuous`.


@pytest.mark.parametrize("name,low_hz,high_hz", SWEEP_REGIONS)
def test_the_offset_sweep_is_not_vacuous(name, low_hz, high_hz):
    """Every swept region produces candidates at some width.

    Guards the test above: an assertion over an empty candidate list passes,
    so the sweep has to be shown to be sweeping something.
    """
    seen = 0
    for width_hz in (200e3, 1.5e6, 5e6, 12e6, 41e6):
        for offset in (0.0, 13_700.0, 61_300.0):
            b = block(low_hz + offset, low_hz + offset + width_hz)
            seen += len(hypotheses_for_block(b))
    assert seen > 0, f"{name} produced no candidates at any width"


def test_a_block_centre_that_is_off_raster_is_never_emitted():
    """The centroid failure mode, tested directly.

    A 20 MHz block in band 1 placed so that its own midpoint is 2124.937 MHz
    -- on no LTE, UTRA or NR raster point -- must never produce a candidate
    there, however tempting the midpoint is.
    """
    b = block(2114.937e6, 2134.937e6)
    midpoint = 0.5 * (b.low_hz + b.high_hz)
    assert midpoint == 2124.937e6
    # On no raster in this band: not a multiple of the 100 kHz EARFCN step,
    # not on the 200 kHz UARFCN raster, not a GSCN.
    with pytest.raises(arfcn.OffRasterError):
        arfcn.hz_to_earfcn(midpoint, 1)
    with pytest.raises(arfcn.OffRasterError):
        arfcn.hz_to_uarfcn(midpoint, 1)
    hyps = hypotheses_for_block(b)
    assert hyps
    assert not [h for h in hyps if h.centre_hz == midpoint]


def test_the_block_peak_is_never_a_candidate_centre_unless_it_is_on_raster():
    """A peak is evidence of energy, not of a channel centre."""
    b = block(2114.937e6, 2134.937e6, peak_hz=2123.4567e6)
    assert not [h for h in hypotheses_for_block(b) if h.centre_hz == b.peak_hz]


# ---------------------------------------------------------------------------
# Wide blocks are several carriers, not one wide one
# ---------------------------------------------------------------------------


def test_a_wide_block_yields_hypotheses_across_its_whole_width():
    """Four adjacent 5 MHz WCDMA channels in band 1, in one block.

    docs/ROADMAP.md M15 Stage B task 3. The block spans four legal UARFCN
    centres 5 MHz apart; all four must appear, not just something near the
    middle.
    """
    centres = [2117.4e6, 2122.4e6, 2127.4e6, 2132.4e6]
    uarfcns = [arfcn.hz_to_uarfcn(c, 1) for c in centres]
    b = block(centres[0] - 2.5e6, centres[-1] + 2.5e6)
    assert b.width_hz == 20e6

    wcdma = {h.centre_hz for h in hypotheses_for_block(b)
             if h.technology is Technology.WCDMA}
    for centre, uarfcn in zip(centres, uarfcns):
        assert centre in wcdma, f"UARFCN {uarfcn} at {centre} Hz missing"

    # And it is not one hypothesis at the block's midpoint.
    assert len(wcdma) > 4


def test_a_wide_block_spans_the_raster_at_the_raster_step():
    """Consecutive same-bandwidth candidates are exactly one raster step apart."""
    b = block(2114.9e6, 2154.9e6)          # 40 MHz in band 1
    lte20 = sorted(h.centre_hz for h in hypotheses_for_block(b)
                   if h.technology is Technology.LTE
                   and h.band == "1"
                   and h.channel_bandwidth_hz == 20e6)
    assert len(lte20) > 100
    steps = {round(b - a) for a, b in zip(lte20, lte20[1:])}
    assert steps == {100_000}


def test_a_wide_block_is_not_collapsed_to_one_candidate():
    """The 40 MHz band 1 case from the prompt, counted."""
    b = block(2110.0e6, 2150.0e6)
    hyps = hypotheses_for_block(b)
    assert len({h.centre_hz for h in hyps}) > 100


# ---------------------------------------------------------------------------
# The fitting rule
# ---------------------------------------------------------------------------


def test_half_coverage_is_the_centre_in_block_rule():
    """At coverage = 0.5 the admissible centre window is exactly the block.

    Proved rather than asserted: the identity is what makes the rule easy to
    reason about, and it would break silently if the algebra in
    `_centre_window_hz` were changed.
    """
    b = block(1000e6, 1010e6)
    for occupied in (200e3, 1.08e6, 4.6848e6, 9e6):
        low, high = _centre_window_hz(b, occupied, 0.5)
        assert (low, high) == (b.low_hz, b.high_hz)


def test_full_coverage_requires_the_channel_inside_the_block():
    b = block(1000e6, 1010e6)
    low, high = _centre_window_hz(b, 4e6, 1.0)
    assert (low, high) == (1002e6, 1008e6)


def test_a_block_too_narrow_for_any_channel_yields_nothing():
    """Stage A's narrow false alarms are dismissed on legality, not threshold.

    A 34 kHz block cannot be half of any legal channel -- the narrowest is
    GSM's 200 kHz -- so no hypothesis is consistent with it. That is a real
    finding about the block, not a filter applied to hypotheses.
    """
    assert hypotheses_for_block(block(945.783e6, 945.817e6)) == []


def test_a_carrier_wider_than_its_block_still_appears():
    """A synthetic occupied block covers only part of a legal 15 MHz carrier."""
    b = block(1834.5e6, 1844.25e6)
    hyps = [h for h in hypotheses_for_block(b)
            if h.centre_hz == 1841.5e6 and h.channel_bandwidth_hz == 15e6]
    assert len(hyps) == 1
    assert 0.5 <= hyps[0].coverage < 1.0


def test_a_20_mhz_channel_is_not_hypothesised_for_a_200_khz_block():
    """The other side of the same rule."""
    b = block(1841.4e6, 1841.6e6)
    assert not [h for h in hypotheses_for_block(b)
                if h.channel_bandwidth_hz >= 10e6]


def test_lte_channels_may_not_hang_over_a_band_edge():
    """TS 36.101 Table 5.7.3-1 NOTE 1, enforced.

    A block at the very bottom of band 3 must not produce a 20 MHz channel
    whose lower edge falls below 1805 MHz.
    """
    row = LTE_DL_BANDS[3]
    b = block(row.f_dl_low_hz - 5e6, row.f_dl_low_hz + 20e6)
    for h in hypotheses_for_block(b):
        if h.technology is not Technology.LTE:
            continue
        half = h.channel_bandwidth_hz / 2.0
        edge_row = LTE_DL_BANDS[int(h.band)]
        assert h.centre_hz - half >= edge_row.f_dl_low_hz
        assert h.centre_hz + half <= edge_row.f_dl_high_hz


def test_every_candidate_centre_lies_inside_its_own_band():
    b = block(2496.0e6, 2536.0e6)
    for h in hypotheses_for_block(b):
        if h.technology is Technology.LTE:
            row = LTE_DL_BANDS[int(h.band)]
            assert row.f_dl_low_hz <= h.centre_hz <= row.f_dl_high_hz
        elif h.technology is Technology.NR:
            row = NR_DL_BANDS[int(h.band[1:])]
            assert row.f_dl_low_hz <= h.centre_hz <= row.f_dl_high_hz
        elif h.technology is Technology.WCDMA:
            row = UTRA_DL_BANDS[int(h.band)]
            assert row.f_dl_low_hz <= h.centre_hz <= row.f_dl_high_hz


# ---------------------------------------------------------------------------
# NR emits the synchronization raster, not the channel raster
# ---------------------------------------------------------------------------


def test_nr_candidates_are_gscn_not_nrarfcn():
    b = block(2650.0e6, 2670.0e6)
    nr = [h for h in hypotheses_for_block(b) if h.technology is Technology.NR]
    assert nr
    for h in nr:
        assert h.raster_kind is RasterKind.GSCN
        assert h.extra["is_ssb_position"] is True
        assert arfcn.gscn_to_hz(h.raster_index) == h.centre_hz


def test_nr_candidate_bandwidth_is_the_ssb_span_not_a_carrier_bandwidth():
    b = block(2650.0e6, 2670.0e6)
    for h in hypotheses_for_block(b):
        if h.technology is Technology.NR:
            assert h.occupied_bandwidth_hz == ssb_span_hz(h.extra["ssb_scs_khz"])
            assert h.occupied_bandwidth_hz in (3.6e6, 7.2e6)


def test_a_band_without_a_transcribed_ss_raster_row_enumerates_both_scs(monkeypatch):
    """The TODO(spec) fallback: both FR1 SSB spacings, flagged, never a guess.

    No transcribed band is in that state since D80 resolved n38, so n38's row
    is emptied for the test to exercise the fallback path.
    """
    import dataclasses

    monkeypatch.setitem(
        NR_DL_BANDS, 38, dataclasses.replace(NR_DL_BANDS[38], ss_raster=())
    )
    b = block(2570.0e6, 2610.0e6)
    n38 = [h for h in hypotheses_for_block(b) if h.band == "n38"]
    assert n38
    assert {h.extra["ssb_scs_khz"] for h in n38} == {15, 30}
    assert all(h.extra["provisional_ss_raster"] for h in n38)
    assert all(h.extra["ss_block_pattern"] == "unknown" for h in n38)


def test_n38_hypotheses_follow_the_supplied_table():
    """D80: n38 is 15 kHz Case A on the NOTE 2 GSCN list and 30 kHz Case C
    6437 <1> 6538 (TS 38.104 v17.6.0 Table 5.4.3.3-1), not provisional."""
    b = block(2570.0e6, 2620.0e6)
    n38 = [h for h in hypotheses_for_block(b) if h.band == "n38"]
    assert n38
    assert all(not h.extra["provisional_ss_raster"] for h in n38)
    fifteen = {h.raster_index for h in n38 if h.extra["ssb_scs_khz"] == 15}
    thirty = {h.raster_index for h in n38 if h.extra["ssb_scs_khz"] == 30}
    assert fifteen <= {6432, 6443, 6457, 6468, 6479, 6493, 6507, 6518, 6532, 6543}
    assert thirty <= set(range(6437, 6539))
    assert fifteen and thirty
    assert {h.extra["ss_block_pattern"] for h in n38 if h.extra["ssb_scs_khz"] == 15} == {"Case A"}
    assert {h.extra["ss_block_pattern"] for h in n38 if h.extra["ssb_scs_khz"] == 30} == {"Case C"}


def test_n40_hypotheses_are_15khz_case_a():
    """D80: n40 was 30 kHz Case C 5762 <1> 5989 before; the supplied table
    gives 15 kHz Case A 5756 <1> 5995."""
    b = block(2310.0e6, 2390.0e6)
    n40 = [h for h in hypotheses_for_block(b) if h.band == "n40"]
    assert n40
    assert {h.extra["ssb_scs_khz"] for h in n40} == {15}
    assert {h.extra["ss_block_pattern"] for h in n40} == {"Case A"}
    assert all(5756 <= h.raster_index <= 5995 for h in n40)


def test_a_band_with_a_transcribed_row_is_not_provisional():
    b = block(2650.0e6, 2670.0e6)
    n7 = [h for h in hypotheses_for_block(b) if h.band == "n7"]
    assert n7
    assert all(not h.extra["provisional_ss_raster"] for h in n7)
    assert {h.extra["ss_block_pattern"] for h in n7} == {"Case A"}


# ---------------------------------------------------------------------------
# Ranking, not filtering
# ---------------------------------------------------------------------------


def test_a_narrow_block_ranks_gsm_first():
    b = block(945.7e6, 945.9e6)
    hyps = hypotheses_for_block(b)
    assert hyps[0].technology is Technology.GSM


def test_a_five_megahertz_block_ranks_wcdma_first():
    b = block(944.8e6 - 2.5e6, 944.8e6 + 2.5e6)
    hyps = hypotheses_for_block(b)
    assert hyps[0].technology is Technology.WCDMA
    # ...and the one WCDMA channel the block accounts for in full ranks above
    # the ones half hanging off its edge.
    assert hyps[0].centre_hz == 944.8e6
    assert hyps[0].coverage == 1.0


def test_ranking_never_discards_a_lower_ranked_hypothesis():
    """A 5 MHz block still offers its LTE and GSM readings, further down."""
    b = block(944.8e6 - 2.5e6, 944.8e6 + 2.5e6)
    hyps = hypotheses_for_block(b)
    present = {h.technology for h in hyps}
    assert Technology.WCDMA in present
    assert Technology.LTE in present
    assert Technology.GSM in present
    tiers = [h.tier for h in hyps]
    assert tiers == sorted(tiers)


def test_the_ranking_is_a_total_order_and_is_deterministic():
    b = block(2110.0e6, 2130.0e6)
    first = hypotheses_for_block(b)
    second = hypotheses_for_block(b)
    assert [h.key for h in first] == [h.key for h in second]
    keys = [rank_key(h) for h in first]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)


def test_top_n_truncates_only_when_asked():
    b = block(2110.0e6, 2130.0e6)
    hyps = hypotheses_for_block(b)
    assert len(top_n(hyps, 10)) == 10
    assert [h.key for h in top_n(hyps, 10)] == [h.key for h in hyps[:10]]
    assert len(top_n(hyps, len(hyps) + 100)) == len(hyps)


def test_shared_bands_all_produce_hypotheses():
    """2600 MHz is claimed by LTE 7, 38 and 41 and by n7, n38 and n41.

    A frequency does not identify a band, let alone a technology, so every
    band whose downlink covers the block contributes. This is where the
    hypothesis count comes from and it is not a defect.
    """
    above = {(h.technology.value, h.band)
             for h in hypotheses_for_block(block(2620.0e6, 2640.0e6))}
    assert {("lte", "7"), ("lte", "41")} <= above
    assert {("nr", "n7"), ("nr", "n41")} <= above

    below = {(h.technology.value, h.band)
             for h in hypotheses_for_block(block(2596.0e6, 2616.0e6))}
    assert {("lte", "38"), ("lte", "41")} <= below
    assert {("nr", "n38"), ("nr", "n41")} <= below


# ---------------------------------------------------------------------------
# Stitching across tile boundaries
# ---------------------------------------------------------------------------


def _ob(low, high, peak=None, db=20.0, bins=10):
    return OccupiedBlock(
        low_hz=low, high_hz=high, peak_hz=peak if peak is not None else low,
        peak_dbfs=-100.0, peak_over_floor_db=db, n_bins=bins,
    )


def test_stitching_rejoins_a_carrier_split_at_a_tile_boundary():
    """docs/SURVEY.md §2.7's one structural caveat, closed here."""
    stitched = stitch_blocks([
        (3, _ob(1834.5e6, 1840.000e6, db=12.0)),
        (4, _ob(1840.000e6, 1844.25e6, db=19.0)),
    ])
    assert len(stitched) == 1
    assert stitched[0].low_hz == 1834.5e6
    assert stitched[0].high_hz == 1844.25e6
    assert stitched[0].tiles == (3, 4)
    assert stitched[0].stitched
    assert stitched[0].peak_over_floor_db == 19.0


def test_stitching_deduplicates_a_carrier_seen_by_two_tiles():
    stitched = stitch_blocks([
        (3, _ob(1859.9e6, 1860.9e6)),
        (4, _ob(1859.87e6, 1860.62e6)),
    ])
    assert len(stitched) == 1
    assert stitched[0].tiles == (3, 4)


def test_stitching_does_not_join_blocks_separated_by_a_guard_band():
    stitched = stitch_blocks([
        (0, _ob(900.0e6, 900.2e6)),
        (0, _ob(901.0e6, 901.2e6)),
    ])
    assert len(stitched) == 2


def test_a_single_tile_block_survives_stitching_unchanged():
    stitched = stitch_blocks([(7, _ob(2135.0e6, 2137.0e6, peak=2135.4e6))])
    assert len(stitched) == 1
    assert not stitched[0].stitched
    assert stitched[0].tiles == (7,)
    assert stitched[0].peak_hz == 2135.4e6


# ---------------------------------------------------------------------------
# Rediscovery, against a generated sweep
# ---------------------------------------------------------------------------


def _generated_blocks_jsonl(path: Path) -> Path:
    """Occupied blocks on each invented carrier, in Stage A's blocks.jsonl shape."""
    spans = [
        (944.8e6, 4.7e6), (945.8e6, 190e3), (1840.0e6, 13.5e6),
        (2140.0e6, 4.7e6), (2666.55e6, 7.2e6),
    ]
    rows = []
    for tile, (centre, width) in enumerate(spans):
        rows.append({
            "tile_index": tile, "centre_hz": centre,
            "low_hz": centre - width / 2, "high_hz": centre + width / 2,
            "peak_hz": centre, "peak_dbfs": -80.0,
            "peak_over_floor_db": 30.0, "n_bins": int(width / 1875.0),
        })
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture(scope="module")
def generated_blocks_jsonl(tmp_path_factory):
    return _generated_blocks_jsonl(tmp_path_factory.mktemp("blocks") / "blocks.jsonl")


@pytest.fixture(scope="module")
def sweep_hypotheses(generated_blocks_jsonl):
    blocks = stitch_blocks(blocks_from_jsonl(generated_blocks_jsonl))
    return blocks, hypotheses_for_blocks(blocks)


@pytest.mark.parametrize("freq_hz,technology,bandwidth_hz", KNOWN_CARRIERS)
def test_known_carriers_are_rediscovered_as_candidates(
    sweep_hypotheses, freq_hz, technology, bandwidth_hz
):
    """Each generated carrier becomes a candidate at *exactly* its centre, with
    the right technology among the hypotheses there.

    The NR carrier is the exception on bandwidth and deliberately so: it is a
    GSCN, i.e. an SSB position, and this stage does not hypothesise NR carrier
    bandwidths at all (see cellscan/survey/hypotheses.py, "WHY GSCN AND NOT
    NR-ARFCN").
    """
    _blocks, per_block = sweep_hypotheses
    at_centre = [h for bl in per_block for h in bl if h.centre_hz == freq_hz]
    assert at_centre, f"no candidate at all at {freq_hz / 1e6:.3f} MHz"
    matching = [h for h in at_centre if h.technology is technology]
    assert matching, sorted({h.technology.value for h in at_centre})
    if bandwidth_hz is not None:
        assert bandwidth_hz in {h.channel_bandwidth_hz for h in matching}


def test_the_nr_carrier_is_rediscovered_as_its_gscn(sweep_hypotheses):
    """2666.550 MHz is GSCN 6666 in n7 -- checked, not assumed."""
    _blocks, per_block = sweep_hypotheses
    hits = [h for bl in per_block for h in bl
            if h.centre_hz == 2666.55e6 and h.band == "n7"]
    assert hits
    assert {h.raster_index for h in hits} == {6666}


def test_no_candidate_in_the_generated_sweep_is_off_raster(sweep_hypotheses):
    _blocks, per_block = sweep_hypotheses
    for bl in per_block:
        for h in bl:
            assert h.centre_hz == raster_frequency(h)


def test_the_generated_sweep_candidate_count_is_bounded_and_reported(sweep_hypotheses):
    blocks, per_block = sweep_hypotheses
    budget = candidate_budget(per_block)
    assert isinstance(budget, CandidateBudget)
    assert budget.blocks == len(blocks)
    assert 0 < budget.hypotheses < 5_000
    assert budget.distinct_centres <= budget.hypotheses
    assert budget.max_per_block < 5_000
    assert {"gsm", "wcdma", "lte", "nr"} <= set(budget.by_technology)


def test_the_budget_reports_what_a_stage_c_candidate_may_cost(sweep_hypotheses):
    _blocks, per_block = sweep_hypotheses
    budget = candidate_budget(per_block)
    one_hour = 3600.0
    assert 0.0 < budget.affordable_cost_s(one_hour) < 5.0
    assert budget.affordable_cost_per_centre_s(one_hour) > (
        budget.affordable_cost_s(one_hour)
    )


# Bounding the output
# ---------------------------------------------------------------------------


def test_an_empty_sweep_budgets_to_nothing():
    budget = candidate_budget([])
    assert budget.hypotheses == 0
    assert budget.affordable_cost_s(3600.0) == float("inf")


def test_hypotheses_for_blocks_returns_one_list_per_block():
    blocks = [block(945.7e6, 945.9e6), block(944.8e6 - 2.5e6, 944.8e6 + 2.5e6)]
    per_block = hypotheses_for_blocks(blocks)
    assert len(per_block) == 2
    assert all(h.block_low_hz == blocks[0].low_hz for h in per_block[0])


# ---------------------------------------------------------------------------
# Constants, against their own spec sources
# ---------------------------------------------------------------------------


def test_lte_occupied_bandwidth_is_prb_times_180_khz():
    for bandwidth, n_rb in LTE_BANDWIDTH_HZ_TO_PRB.items():
        assert occupied_bandwidth_hz(bandwidth) == n_rb * 180_000
    assert occupied_bandwidth_hz(20e6) == 18e6
    with pytest.raises(ValueError):
        occupied_bandwidth_hz(17e6)


def test_gsm_channel_width_is_the_raster_spacing():
    assert GSM_OCCUPIED_BANDWIDTH_HZ == 200_000.0


def test_ssb_span_is_240_subcarriers():
    assert ssb_span_hz(15) == 3.6e6
    assert ssb_span_hz(30) == 7.2e6


def test_the_default_coverage_fraction_is_a_half():
    assert MIN_COVERAGE_FRACTION == 0.5


def test_blocks_from_mask_matches_the_jsonl_reader(tmp_path):
    """The two ways into this stage agree on the same generated tile."""
    import numpy as np

    from cellscan.survey.hypotheses import blocks_from_mask
    from cellscan.survey.noise_floor import percentile_floor
    from cellscan.survey.occupancy import (
        occupancy_mask,
        read_occupancy_mask,
        write_occupancy_mask,
    )

    rng = np.random.default_rng(1)
    freq = np.arange(4096, dtype=np.float64) * 1875.0
    psd = -140.0 + rng.normal(0.0, 0.1, freq.size)
    psd[1000:1100] += 30.0
    mask = occupancy_mask(freq, psd, percentile_floor(psd), margin_db=6.0,
                          meta={"tile_index": 4})
    path = write_occupancy_mask(tmp_path / "mask_004.npz", mask)
    from_mask = blocks_from_mask(read_occupancy_mask(path))
    assert from_mask and all(tile == 4 for tile, _ in from_mask)
    rows = [{"tile_index": 4, "centre_hz": 0.0, "low_hz": b.low_hz,
             "high_hz": b.high_hz, "peak_hz": b.peak_hz, "peak_dbfs": b.peak_dbfs,
             "peak_over_floor_db": b.peak_over_floor_db, "n_bins": b.n_bins}
            for _, b in from_mask]
    jsonl = tmp_path / "blocks.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert from_mask == blocks_from_jsonl(jsonl)


def test_the_blocks_fixture_reader_matches_the_stage_a_writer(generated_blocks_jsonl):
    pairs = blocks_from_jsonl(generated_blocks_jsonl)
    raw = [json.loads(line) for line in
           generated_blocks_jsonl.read_text().splitlines() if line.strip()]
    assert len(pairs) == len(raw)
    assert pairs[0][0] == raw[0]["tile_index"]
    assert pairs[0][1].low_hz == raw[0]["low_hz"]
