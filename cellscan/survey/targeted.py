# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — the targeted re-capture plan.

This module is pure arithmetic over Stage B's blocks. It captures nothing —
`tools/survey_classify_capture.py` drives the hardware — and it classifies
nothing. It exists separately so the plan can be tested and its cost stated
without a radio attached.

Two decisions are recorded here rather than in the driver, because both
change the numbers:

**2. The rate is the smallest on the ladder that still fits.** The ladder is
supplied by the active backend. For OTA it is the 61.44 MHz raw clock
divided by a power of two (docs/CAPTURE_INTERFACE.md §3). Each classifier then extracts its
own sub-band from that capture, so the *capture* rate only has to cover the
block, not to equal any decoder's native rate.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

from cellscan.capture.registry import configured_device_capabilities
from cellscan.survey.band_plan import USEFUL_BANDWIDTH_FRACTION
from cellscan.survey.hypotheses import ChannelHypothesis, SurveyBlock

_CAPS = configured_device_capabilities()

logger = logging.getLogger("cellscan.survey.targeted")

# Delivered survey rates, ascending, and the hardware's usable RF ceiling.
RATE_LADDER_HZ: tuple[float, ...] | None = _CAPS.survey_rate_ladder_hz if _CAPS is not None else None
HARDWARE_PASSBAND_HZ: float | None = _CAPS.survey_hardware_passband_hz if _CAPS is not None else None

# How far above the block's upper edge DC is placed. Stage A found the DC
# spur one bin wide at +6 dB above its own threshold and 51–69 dB over the
# floor; 500 kHz is ~267 Stage A bins, and is also comfortably more than the
# 67.708 kHz FCCH offset plus a GSM channel width, so no candidate's FCCH
# search window can reach it.
DC_GUARD_HZ = 500_000.0


class TargetedPlanError(ValueError):
    """A block that no capture window on the ladder can cover."""


@dataclass(frozen=True)
class TargetedCapture:
    """One capture covering one occupied block."""

    index: int
    block_low_hz: float
    block_high_hz: float
    tune_hz: float
    sample_rate_hz: float
    passband_hz: float
    dc_in_block: bool = False

    def to_manifest_dict(self) -> dict[str, int | float | bool]:
        """Preserve the original manifest shape when DC stays outside."""
        record = asdict(self)
        if not self.dc_in_block:
            del record["dc_in_block"]
        return record

    @property
    def block_width_hz(self) -> float:
        return self.block_high_hz - self.block_low_hz

    @property
    def passband_low_hz(self) -> float:
        return self.tune_hz - self.passband_hz / 2.0

    @property
    def passband_high_hz(self) -> float:
        return self.tune_hz + self.passband_hz / 2.0

    def covers(self, freq_hz: float) -> bool:
        """Is `freq_hz` inside the capture's usable passband?"""
        return self.passband_low_hz <= freq_hz <= self.passband_high_hz

    def offset_hz(self, freq_hz: float) -> float:
        """Where `freq_hz` sits relative to the tune, in hertz."""
        return freq_hz - self.tune_hz


def passband_hz(
    sample_rate_hz: float,
    *,
    hardware_passband_hz: float | None = HARDWARE_PASSBAND_HZ,
) -> float:
    """Usable bandwidth of a capture at `sample_rate_hz`, floored to a hertz.

    The floor is not cosmetic: the OTA capture tool's `validateConfig` compares
    `--bandwidth` against `sample_rate * fraction` with a strict `>`, and the
    unfloored product of 61.44e6 and 49.2/61.44 evaluates to
    49200000.00000001 in binary floating point, which makes **every** capture
    exit 2. docs/SURVEY.md §1.1 disagreement 1.
    """
    bandwidth = float(math.floor(sample_rate_hz * USEFUL_BANDWIDTH_FRACTION))
    if hardware_passband_hz is not None:
        return min(bandwidth, hardware_passband_hz)
    return bandwidth


def plan_capture(
    index: int,
    block_low_hz: float,
    block_high_hz: float,
    *,
    dc_guard_hz: float = DC_GUARD_HZ,
    ladder_hz: Sequence[float] = RATE_LADDER_HZ,
    hardware_passband_hz: float | None = HARDWARE_PASSBAND_HZ,
) -> TargetedCapture:
    """The cheapest capture covering a block, preferring DC above its edge.

    DC goes at ``block_high_hz + dc_guard_hz``; the block then extends
    ``width + dc_guard`` below the tune, so the requirement is

        passband / 2  >=  width + dc_guard

    and the rate is the first on the ladder that satisfies it. If only a
    centred hardware window fits, accept DC inside the block and record it.
    """
    if block_high_hz <= block_low_hz:
        raise TargetedPlanError(
            f"block {block_low_hz} .. {block_high_hz} Hz has no width"
        )
    needed_hz = (block_high_hz - block_low_hz) + dc_guard_hz
    for rate in ladder_hz:
        pb = passband_hz(rate, hardware_passband_hz=hardware_passband_hz)
        if pb / 2.0 >= needed_hz:
            return TargetedCapture(
                index=index,
                block_low_hz=float(block_low_hz),
                block_high_hz=float(block_high_hz),
                tune_hz=float(block_high_hz) + dc_guard_hz,
                sample_rate_hz=float(rate),
                passband_hz=pb,
            )
    if (hardware_passband_hz is not None
            and block_high_hz - block_low_hz <= hardware_passband_hz):
        return TargetedCapture(
            index=index,
            block_low_hz=float(block_low_hz),
            block_high_hz=float(block_high_hz),
            tune_hz=(block_low_hz + block_high_hz) / 2.0,
            sample_rate_hz=float(max(ladder_hz)),
            passband_hz=hardware_passband_hz,
            dc_in_block=True,
        )
    raise TargetedPlanError(
        f"block {block_low_hz / 1e6:.3f}–{block_high_hz / 1e6:.3f} MHz needs "
        f"{2 * needed_hz / 1e6:.3f} MHz of passband with DC outside it; the "
        f"widest rate on the ladder gives {passband_hz(ladder_hz[-1], hardware_passband_hz=hardware_passband_hz) / 1e6:.3f} MHz"
    )


def plan_captures(
    blocks: Iterable[SurveyBlock],
    *,
    dc_guard_hz: float = DC_GUARD_HZ,
    ladder_hz: Sequence[float] = RATE_LADDER_HZ,
    hardware_passband_hz: float | None = HARDWARE_PASSBAND_HZ,
) -> list[TargetedCapture]:
    """One `TargetedCapture` per block, in the order given."""
    return [
        plan_capture(
            i, b.low_hz, b.high_hz, dc_guard_hz=dc_guard_hz, ladder_hz=ladder_hz,
            hardware_passband_hz=hardware_passband_hz,
        )
        for i, b in enumerate(blocks)
    ]


def plan_bytes(captures: Sequence[TargetedCapture], dwell_s: float) -> int:
    """Total `.sigmf-data` bytes the plan will write, at 8 bytes per cf32 sample."""
    return int(sum(round(c.sample_rate_hz * dwell_s) * 8 for c in captures))


# ---------------------------------------------------------------------------
# Splitting an oversized productive block into capture-sized windows
# ---------------------------------------------------------------------------
#
# dd00388 dilates each Stage A block by DC_GUARD_HZ... no -- by half the
# widest LTE channel, so a fragmented or narrow-band carrier still satisfies
# `hypotheses.py`'s coverage rule. Dilated neighbours then stitch
# (`stitch_blocks`) into blocks of 40-240 MHz. `plan_capture` places a block
# entirely on one side of DC, so it can only place a block up to
# `max_plannable_block_width_hz()` wide; anything wider raised
# `TargetedPlanError` and was silently skipped by `build_plan`, so a default
# survey classified nothing (docs/NR_DECODER.md §7.12 item 1).
#
# Dilation is doing its job for *hypothesis generation* and stays exactly as
# it is: `hypotheses_for_block` still runs on the full dilated, stitched
# block, unchanged candidate set, unchanged ranking/tier/fill/coverage
# fields. The fix is entirely on the capture side of the Stage B -> Stage C
# boundary: an oversized productive block is partitioned into capture
# windows by its own hypotheses, below.


def max_plannable_block_width_hz(
    *,
    dc_guard_hz: float = DC_GUARD_HZ,
    ladder_hz: Sequence[float] = RATE_LADDER_HZ,
    hardware_passband_hz: float | None = HARDWARE_PASSBAND_HZ,
) -> float:
    """The widest block `plan_capture` can still place on the ladder.

    A hardware passband ceiling permits a centred window of that full width.
    Otherwise, `plan_capture`'s own inequality is ``passband / 2 >= width + dc_guard``;
    solved for ``width`` at the ladder's widest rate, that is the largest
    block any rate on the ladder can cover with DC held outside it -- a
    narrower block needs no more passband than this and some rate on the
    ladder already satisfies it, a wider one satisfies no rate.  No new
    magic number: it is `passband_hz` of `max(ladder_hz)` and `dc_guard_hz`,
    the same two quantities `plan_capture` already uses.
    """
    if hardware_passband_hz is not None:
        return hardware_passband_hz
    return passband_hz(max(ladder_hz), hardware_passband_hz=None) / 2.0 - dc_guard_hz


def split_for_capture(
    block: SurveyBlock,
    hypotheses: Sequence[ChannelHypothesis],
    *,
    max_width_hz: float | None = None,
) -> list[tuple[SurveyBlock, list[ChannelHypothesis]]]:
    """Partition one productive block into capture-sized windows, post hoc.

    Hypothesis generation (`hypotheses_for_block`) already ran on the full
    dilated, stitched block -- this function does not touch the candidate
    set, ranking, tiers, fill or coverage fields. It only decides, after
    the fact, how many `plan_capture` calls are needed to actually capture
    what the block covers.

    If the block already fits under `max_width_hz`
    (`max_plannable_block_width_hz()` by default), it is returned
    unchanged: the very same `block` and `hypotheses` objects, by identity,
    so a plannable block behaves exactly as it did before this function
    existed.

    Otherwise the hypotheses are grouped by their exact `centre_hz`, every
    technology together -- Stage C scores and decides a verdict per centre
    across technologies, so one centre must never be split across two
    captures. Each group's required extent is the union of its hypotheses'
    occupied spans (`low_hz`..`high_hz`), clipped to the block: exactly the
    part of the channel an unsplit capture would have covered, no more.

    Groups are sorted by ``(extent_low, centre)`` and merged greedily,
    left to right: a window opens at the first group's extent and absorbs
    each following group, in sorted order, as long as doing so keeps the
    window's span within `max_width_hz`; otherwise the window closes and a
    new one opens on that group. Because groups are visited in ascending
    order of their low edge, a window's low edge is fixed the moment it
    opens -- no later group can be lower, so the window never needs to grow
    left -- and its high edge is a running max of every group it has
    absorbed, so every absorbed group's extent is always inside
    ``[window_low, window_high]``. That gives full coverage (every group,
    and so every centre, lands in exactly one window; the window's span is
    the union of the groups it holds) with no duplicates (each group is
    visited once).

    A single group whose own extent already exceeds `max_width_hz` raises
    `TargetedPlanError` -- no window could ever hold it and splitting
    cannot help; `build_plan`'s existing skip-and-record path takes over
    from there. This should not happen for any real raster: the widest
    occupied bandwidth in scope is LTE's 18 MHz channel
    (`lte_constants.py`), well under `max_plannable_block_width_hz()`'s
    ~24.1 MHz.
    """
    if max_width_hz is None:
        max_width_hz = max_plannable_block_width_hz()
    if block.width_hz <= max_width_hz:
        return [(block, list(hypotheses))]

    groups: dict[float, list[ChannelHypothesis]] = {}
    for h in hypotheses:
        groups.setdefault(h.centre_hz, []).append(h)

    extents = []
    for centre_hz, group in groups.items():
        low = max(block.low_hz, min(h.low_hz for h in group))
        high = min(block.high_hz, max(h.high_hz for h in group))
        extents.append({"centre": centre_hz, "low": low, "high": high})
    extents.sort(key=lambda e: (e["low"], e["centre"]))

    windows: list[dict] = []
    for e in extents:
        width = e["high"] - e["low"]
        if width > max_width_hz:
            raise TargetedPlanError(
                f"hypothesis at {e['centre'] / 1e6:.3f} MHz alone needs "
                f"{width / 1e6:.3f} MHz, wider than the "
                f"{max_width_hz / 1e6:.3f} MHz any capture window can hold"
            )
        if windows:
            merged_high = max(windows[-1]["high"], e["high"])
            if merged_high - windows[-1]["low"] <= max_width_hz:
                windows[-1]["high"] = merged_high
                windows[-1]["centres"].add(e["centre"])
                continue
        windows.append({"low": e["low"], "high": e["high"], "centres": {e["centre"]}})

    logger.info(
        "block %.3f-%.3f MHz (%.3f MHz wide) split into %d capture window(s)",
        block.low_hz / 1e6, block.high_hz / 1e6, block.width_hz / 1e6, len(windows),
    )

    out: list[tuple[SurveyBlock, list[ChannelHypothesis]]] = []
    for w in windows:
        window_block = SurveyBlock(
            low_hz=w["low"],
            high_hz=w["high"],
            peak_hz=block.peak_hz,
            peak_over_floor_db=block.peak_over_floor_db,
            n_bins=block.n_bins,
            tiles=block.tiles,
        )
        window_hyps = [h for h in hypotheses if h.centre_hz in w["centres"]]
        out.append((window_block, window_hyps))
    return out


def productive_blocks(
    blocks: Iterable[SurveyBlock],
    per_block: Iterable[Sequence[ChannelHypothesis]],
) -> list[tuple[SurveyBlock, list[ChannelHypothesis]]]:
    """The single definition of "productive": every block with at least one
    hypothesis, split into capture-sized windows (`split_for_capture`).

    Every consumer that index-aligns with Stage C's captures --
    `tools/survey_classify_capture.py::build_plan`,
    `tools/survey_classify.py`, `tools/survey_dispatch_capture.py`,
    `tools/lte_cellsearch_validate.py`, `cellscan/gui/data_access.py` --
    must call this instead of re-deriving the `if h` filter, so a capture's
    `index` always lines up with the same window everywhere.
    """
    out: list[tuple[SurveyBlock, list[ChannelHypothesis]]] = []
    for b, h in zip(blocks, per_block):
        if h:
            out.extend(split_for_capture(b, list(h)))
    return out
