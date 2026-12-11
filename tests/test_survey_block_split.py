# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bug fix — Stage B->Stage C oversized-block split (`cellscan.survey.targeted`).

dd00388 dilates each Stage A block by half the widest LTE channel so a
fragmented or narrow-band carrier still satisfies `hypotheses.py`'s coverage
rule. Dilated neighbours then stitch into blocks of 40-240 MHz, wider than
`plan_capture` can ever place on one side of DC on any rate on the ladder
(docs/NR_DECODER.md §7.12 item 1) -- a default survey classified nothing.

Hypothesis generation is unchanged: `hypotheses_for_block` still runs on the
full dilated, stitched block. This module tests the fix, which is entirely
on the capture side of the boundary -- `split_for_capture` partitions an
oversized productive block into capture-sized windows by its own
hypotheses, and `productive_blocks` is the one place every Stage C consumer
now gets its index-aligned productive list from.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cellscan.model.lte_constants import LTE_BANDWIDTH_HZ_TO_PRB, occupied_bandwidth_hz
from cellscan.survey.hypotheses import SurveyBlock, hypotheses_for_block, hypotheses_for_blocks
from cellscan.survey.targeted import (
    TargetedPlanError,
    max_plannable_block_width_hz,
    plan_capture,
    productive_blocks,
    split_for_capture,
)

import tools.survey_classify_capture as classify_capture_tool
import tools.survey_classify as classify_tool
import tools.survey_dispatch_capture as dispatch_capture_tool


def _block(low_hz: float, high_hz: float, *, tiles: tuple[int, ...] = (0,)) -> SurveyBlock:
    return SurveyBlock(
        low_hz=low_hz,
        high_hz=high_hz,
        peak_hz=(low_hz + high_hz) / 2.0,
        peak_over_floor_db=20.0,
        n_bins=1000,
        tiles=tiles,
    )


# ---------------------------------------------------------------------------
# A plannable block passes through untouched, by identity
# ---------------------------------------------------------------------------


def test_plannable_block_returns_the_same_objects_unchanged():
    block = _block(935e6, 945e6)
    hyps = hypotheses_for_block(block)
    assert hyps, "fixture must actually produce hypotheses to be a meaningful check"

    out = split_for_capture(block, hyps)

    assert len(out) == 1
    window_block, window_hyps = out[0]
    assert window_block is block
    assert window_hyps == hyps


def test_max_plannable_block_width_matches_plan_captures_own_inequality():
    max_width = max_plannable_block_width_hz()
    # Exactly at the limit: plan_capture must still succeed.
    plan_capture(0, 900e6, 900e6 + max_width)
    # One hertz over: plan_capture must fail on every rate on the ladder.
    with pytest.raises(TargetedPlanError):
        plan_capture(0, 900e6, 900e6 + max_width + 1.0)


# ---------------------------------------------------------------------------
# The real, wide synthetic block: bands 38/7/41 (2450-2690 MHz), which the
# raster genuinely populates with LTE and NR hypotheses -- no invented data.
# ---------------------------------------------------------------------------

WIDE_BLOCK = _block(2_450_000_000.0, 2_690_000_000.0, tiles=(10, 11, 12))


@pytest.fixture(scope="module")
def wide_block_hypotheses():
    hyps = hypotheses_for_block(WIDE_BLOCK)
    assert len(hyps) > 1000, "the fixture band span should be raster-dense"
    return hyps


def test_wide_block_is_actually_wider_than_the_max():
    assert WIDE_BLOCK.width_hz == pytest.approx(240e6)
    assert WIDE_BLOCK.width_hz > max_plannable_block_width_hz()


def test_wide_synthetic_block_splits_into_plannable_windows(wide_block_hypotheses):
    max_width = max_plannable_block_width_hz()
    windows = split_for_capture(WIDE_BLOCK, wide_block_hypotheses)

    assert len(windows) > 1

    seen_hyps: list = []
    for window_block, window_hyps in windows:
        assert window_block.width_hz <= max_width + 1e-6
        # plan_capture must succeed on every window -- this is the actual bug.
        plan_capture(0, window_block.low_hz, window_block.high_hz)
        # Each window's own span sits inside the parent block.
        assert WIDE_BLOCK.low_hz <= window_block.low_hz
        assert window_block.high_hz <= WIDE_BLOCK.high_hz
        seen_hyps.extend(window_hyps)

    # Every hypothesis lands in exactly one window; the multiset is preserved.
    assert sorted(id(h) for h in seen_hyps) == sorted(id(h) for h in wide_block_hypotheses)
    assert len(seen_hyps) == len(wide_block_hypotheses)


def test_wide_synthetic_block_windows_are_ordered_and_within_parent(wide_block_hypotheses):
    windows = split_for_capture(WIDE_BLOCK, wide_block_hypotheses)
    lows = [w.low_hz for w, _ in windows]
    assert lows == sorted(lows)
    for window_block, _ in windows:
        assert WIDE_BLOCK.low_hz <= window_block.low_hz <= window_block.high_hz <= WIDE_BLOCK.high_hz


def test_all_hypotheses_sharing_a_centre_land_in_the_same_window(wide_block_hypotheses):
    windows = split_for_capture(WIDE_BLOCK, wide_block_hypotheses)
    centre_to_window: dict[float, int] = {}
    for i, (_, window_hyps) in enumerate(windows):
        for h in window_hyps:
            if h.centre_hz in centre_to_window:
                assert centre_to_window[h.centre_hz] == i, (
                    f"centre {h.centre_hz} split across windows "
                    f"{centre_to_window[h.centre_hz]} and {i}"
                )
            else:
                centre_to_window[h.centre_hz] = i


def test_each_hypothesis_clipped_extent_is_inside_its_window(wide_block_hypotheses):
    windows = split_for_capture(WIDE_BLOCK, wide_block_hypotheses)
    for window_block, window_hyps in windows:
        for h in window_hyps:
            clipped_low = max(WIDE_BLOCK.low_hz, h.low_hz)
            clipped_high = min(WIDE_BLOCK.high_hz, h.high_hz)
            assert window_block.low_hz <= clipped_low
            assert clipped_high <= window_block.high_hz


def test_window_count_is_not_wasteful_no_two_consecutive_windows_could_merge(
    wide_block_hypotheses,
):
    max_width = max_plannable_block_width_hz()
    windows = split_for_capture(WIDE_BLOCK, wide_block_hypotheses)
    for (a, _), (b, _) in zip(windows, windows[1:]):
        merged_width = max(a.high_hz, b.high_hz) - a.low_hz
        assert merged_width > max_width, (
            "windows %r and %r could have been merged into one capture" % (a, b)
        )


def test_windows_carry_the_parents_stage_a_measurements_not_new_ones(wide_block_hypotheses):
    windows = split_for_capture(WIDE_BLOCK, wide_block_hypotheses)
    for window_block, _ in windows:
        assert window_block.peak_hz == WIDE_BLOCK.peak_hz
        assert window_block.peak_over_floor_db == WIDE_BLOCK.peak_over_floor_db
        assert window_block.n_bins == WIDE_BLOCK.n_bins
        assert window_block.tiles == WIDE_BLOCK.tiles


def test_a_single_hypothesis_wider_than_the_max_window_cannot_happen_for_real_lte():
    """The widest occupied bandwidth in scope (LTE's 20 MHz channel, 18 MHz
    occupied, `lte_constants.occupied_bandwidth_hz`) is well under
    `max_plannable_block_width_hz()` -- the group-too-wide `TargetedPlanError`
    in `split_for_capture` is provably unreachable for any real raster
    entry, not just untested."""
    widest_occupied_hz = max(
        occupied_bandwidth_hz(bw) for bw in LTE_BANDWIDTH_HZ_TO_PRB
    )
    assert widest_occupied_hz < max_plannable_block_width_hz()


def test_split_for_capture_raises_if_a_single_group_cannot_fit_in_any_window():
    from cellscan.survey.hypotheses import ChannelHypothesis, RasterKind, Technology

    max_width = max_plannable_block_width_hz()
    block = _block(1000e6, 1000e6 + max_width + 10e6)
    # One synthetic hypothesis whose own occupied span alone exceeds the max
    # window width -- constructed directly, not from a real raster, because
    # no real one does this (previous test).
    oversized_bw = max_width + 1e6
    h = ChannelHypothesis(
        technology=Technology.LTE,
        band="synthetic",
        raster_kind=RasterKind.EARFCN,
        raster_index=0,
        centre_hz=block.low_hz + block.width_hz / 2.0,
        channel_bandwidth_hz=oversized_bw,
        occupied_bandwidth_hz=oversized_bw,
        block_low_hz=block.low_hz,
        block_high_hz=block.high_hz,
        coverage=1.0,
        fill=1.0,
        contains_block_peak=True,
        tier=0,
    )
    with pytest.raises(TargetedPlanError):
        split_for_capture(block, [h])


# ---------------------------------------------------------------------------
# productive_blocks(): build_plan yields zero skipped blocks and every
# consumer's own productive-list code path agrees index-for-index.
# ---------------------------------------------------------------------------


@pytest.fixture()
def dilated_masks_dir(tmp_path: Path) -> Path:
    """A synthetic Stage B `blocks.jsonl` holding one already-stitched,
    dilated 240 MHz block (as `stitch_blocks` would produce from dilated
    neighbours) plus one ordinary plannable block, to prove both paths
    coexist in one plan."""
    rows = [
        {
            "tile_index": 0, "centre_hz": 2_570_000_000.0,
            "low_hz": WIDE_BLOCK.low_hz, "high_hz": WIDE_BLOCK.high_hz,
            "peak_hz": WIDE_BLOCK.peak_hz, "peak_dbfs": -90.0,
            "peak_over_floor_db": WIDE_BLOCK.peak_over_floor_db,
            "n_bins": WIDE_BLOCK.n_bins,
        },
        {
            "tile_index": 1, "centre_hz": 940e6,
            "low_hz": 935e6, "high_hz": 945e6,
            "peak_hz": 940e6, "peak_dbfs": -90.0,
            "peak_over_floor_db": 20.0, "n_bins": 100,
        },
    ]
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    with (masks_dir / "blocks.jsonl").open("w") as f:
        for row in rows:
            f.write(__import__("json").dumps(row) + "\n")
    return masks_dir


def test_build_plan_on_a_dilated_block_skips_nothing(dilated_masks_dir):
    plan, skipped_blocks = classify_capture_tool.build_plan(dilated_masks_dir)
    assert skipped_blocks == []
    block_captures = [c for c, kind in plan if kind == "block"]
    assert len(block_captures) > 1  # the wide block alone must yield >1 window


def test_productive_blocks_index_alignment_across_consumers(dilated_masks_dir):
    """`build_plan`'s capture.index must line up with the very same window
    from `tools/survey_classify.py`'s and
    `tools/survey_dispatch_capture.py`'s own productive-list code paths."""
    plan, skipped_blocks = classify_capture_tool.build_plan(dilated_masks_dir)
    assert skipped_blocks == []

    from cellscan.survey.hypotheses import blocks_from_jsonl, stitch_blocks

    blocks = stitch_blocks(blocks_from_jsonl(dilated_masks_dir / "blocks.jsonl"))
    per_block = hypotheses_for_blocks(blocks)

    classify_productive = productive_blocks(blocks, per_block)
    dispatch_productive = dispatch_capture_tool._productive_blocks(dilated_masks_dir)

    assert len(classify_productive) == len(dispatch_productive)

    for capture, kind in plan:
        if kind != "block":
            continue
        expected_window, expected_hyps = classify_productive[capture.index]
        assert capture.block_low_hz == expected_window.low_hz
        assert capture.block_high_hz == expected_window.high_hz

        got_window, got_hyps = dispatch_productive[capture.index]
        assert got_window.low_hz == expected_window.low_hz
        assert got_window.high_hz == expected_window.high_hz
        assert got_hyps == expected_hyps
