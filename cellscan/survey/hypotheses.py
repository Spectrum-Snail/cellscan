# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage B — raster hypothesis generation.

An occupied block is not a channel. It is evidence that one or more channels
are *somewhere inside it*, seen through an energy detector with no processing
gain, cut at tile boundaries, and merged with whatever its neighbours were
doing. This module turns that evidence into a bounded list of **legal**
channel hypotheses for Stage C to falsify.

Two consequences follow, and both are deliberate:

* **No new raster arithmetic is written here.** ``_indices_in_window`` binary
  searches a band's index range using the *existing* index-to-frequency
  function, so this module cannot disagree with `arfcn.py` about where a
  channel is even in principle.
* **Nothing here decides what technology anything is.** A block in the 900 MHz
  downlink produces GSM, WCDMA, LTE and NR hypotheses simultaneously, ranked
  but never filtered. Classification is Stage C.

The occupancy masks this consumes come from Stage A. The catalogue CSV named
in docs/ROADMAP.md M15 design decision 6 is not read here, at any point, for
any purpose -- ``tests/test_survey_occupancy.py`` enforces that over the AST
of everything under ``cellscan/survey/``.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from cellscan.model import arfcn
from cellscan.model.gsm_arfcn import gsm_arfcn_to_hz
from cellscan.model.gsm_constants import CHANNEL_SPACING_HZ, GSM_ARFCN_BANDS
from cellscan.model.lte_constants import (
    LTE_BANDWIDTH_HZ_TO_PRB,
    LTE_DL_BANDS,
    occupied_bandwidth_hz as lte_occupied_bandwidth_hz,
)
from cellscan.model.nr_constants import (
    NR_DL_BANDS,
    SSB_N_SUBCARRIERS,
)
from cellscan.model.wcdma_constants import (
    NOMINAL_CHANNEL_BANDWIDTH_HZ,
    OCCUPIED_BANDWIDTH_HZ as WCDMA_OCCUPIED_BANDWIDTH_HZ,
    UTRA_DL_BANDS,
)
from cellscan.survey.occupancy import DEFAULT_MERGE_GAP_HZ, OccupancyMask, OccupiedBlock

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The rasters and the channel widths, per technology
# ---------------------------------------------------------------------------
#
# Every figure below is either read from a spec-sourced table this project
# already maintains, or derived from one. None is recalled here.
#
#   GSM    200 kHz raster, one channel width.  TS 45.005 §2 Table 2 via
#          gsm_constants.CHANNEL_SPACING_HZ and GSM_ARFCN_BANDS.
#   WCDMA  200 kHz raster (UARFCN), one nominal 5 MHz channel occupying
#          3.84 Mcps x (1 + 0.22) = 4.6848 MHz.  TS 25.101 §5.4.4, §6.8.1 via
#          wcdma_constants.
#   LTE    100 kHz raster (EARFCN), six channel bandwidths occupying
#          N_RB x 180 kHz.  TS 36.101 §5.7.3 and TS 36.211 §6.2.3 via
#          lte_constants.
#   NR     the *synchronization* raster (GSCN): 1.2 MHz with a 50 kHz vernier
#          below 3 GHz, 1.44 MHz above.  TS 38.101-1 §5.4.3 via arfcn.py.
#          See WHY GSCN AND NOT NR-ARFCN below.

# GSM: the channel width used for fitting a carrier into a block is the
# 200 kHz raster spacing itself. The GMSK spectrum is not brick-walled -- TS
# 45.005 §4.2.1's spectrum mask still has energy 400 kHz out -- but the
# occupancy detector's own resolution (1.875 kHz bins, Stage A) and the
# 200 kHz channel plan are what a hypothesis has to be consistent with.
GSM_CHANNEL_BANDWIDTH_HZ = CHANNEL_SPACING_HZ
GSM_OCCUPIED_BANDWIDTH_HZ = CHANNEL_SPACING_HZ

# NR: what is hypothesised is an **SSB**, not a carrier -- see below -- so the
# width that must fit inside a block is the SSB's own. TS 38.211 §7.4.3.1: the
# SS/PBCH block is 240 contiguous subcarriers wide, so its span is
# 240 x SCS = 3.6 MHz at 15 kHz SCS and 7.2 MHz at 30 kHz.
def ssb_span_hz(ssb_scs_khz: int) -> float:
    """Frequency span of one SS/PBCH block at ``ssb_scs_khz`` subcarrier spacing."""
    return float(SSB_N_SUBCARRIERS * ssb_scs_khz * 1_000)


# FR1 SSB subcarrier spacings, from the SS block patterns already transcribed
# in nr_constants (Case A = 15 kHz, Cases B and C = 30 kHz). Used *only* for a
# band whose TS 38.104 Table 5.4.3.3-1 row is TODO(spec) (no transcribed band
# is in that state since D80 resolved n38; the fallback remains for a future one): both are
# enumerated as separate hypotheses rather than one being assumed.
FR1_SSB_SCS_KHZ: tuple[int, ...] = (15, 30)


# WHY GSCN AND NOT NR-ARFCN
# -------------------------
# M11 Stage 0 implemented both rasters and the choice here is not arbitrary.
# This stage emits **GSCN**, i.e. an SSB position, for three reasons:
#
# 1. **The NR-ARFCN carrier centre cannot be enumerated legally.** The global
#    channel raster (TS 38.101-1 §5.4.2) is 5 kHz below 3 GHz, which is not a
#    channel plan -- it is 240 hypotheses per GSCN step. The per-band channel
#    raster that *is* a channel plan, Table 5.4.2.3-1, is not transcribed in
#    nr_constants and is TODO(spec) there. Enumerating the global raster would
#    be an unbounded list; inventing the per-band one would break rule 1.
# 2. **The carrier centre is not derivable from the SSB position anyway.** The
#    SSB sits at an operator-chosen offset from point A, carried in the MIB as
#    offsetToPointA and k_SSB. It is a *decoded* quantity, not a hypothesis.
# 3. **Stage C wants the SSB.** The classifier is a PSS correlation (M11 Stage
#    A), and the PSS lives in the SSB. Snapping an SSB candidate onto a carrier
#    raster would put the correlator up to 25 kHz off the sequence it is
#    looking for -- M12 Stage A2's failure in a different technology.
#
# So a NR hypothesis carries ``raster_kind = GSCN``, ``centre_hz = SS_REF``,
# and ``occupied_bandwidth_hz`` = the SSB span. **What Stage C needs from
# this**: the GSCN, the SSB SCS (which fixes the search's FFT geometry), the
# SS block pattern (Case A/B/C, which fixes the candidate symbol positions),
# and a capture rate at least the SSB span wide centred on SS_REF. **What
# Stage E needs**: nothing more from here -- the carrier centre and bandwidth
# come out of the decoded MIB, and a survey that guessed them would be
# asserting what it is supposed to be measuring.


class Technology(str, Enum):
    """Which technology's channel plan a hypothesis comes from."""

    GSM = "gsm"
    WCDMA = "wcdma"
    LTE = "lte"
    NR = "nr"


class RasterKind(str, Enum):
    """Which spec raster ``raster_index`` indexes."""

    GSM_ARFCN = "gsm_arfcn"     # TS 45.005 §2
    UARFCN = "uarfcn"           # TS 25.101 §5.4.4
    EARFCN = "earfcn"           # TS 36.101 §5.7.3
    GSCN = "gscn"               # TS 38.101-1 §5.4.3


# ---------------------------------------------------------------------------
# Blocks, stitched across tile boundaries
# ---------------------------------------------------------------------------
#
# docs/SURVEY.md §2.7 leaves exactly one structural job here: "a block cannot
# cross a tile boundary. Blocks are cut per tile over its trimmed 39.36 MHz,
# so a carrier straddling two tiles appears as two blocks. Stitching across
# the 20 % overlap is Stage B's job."
#
# The trimmed evaluation regions of adjacent tiles abut exactly (the tile step
# is one trimmed width), so the two halves of a split carrier abut to within
# one bin. The stitch gap is Stage A's own gap-closing figure, for the same
# reason it gives there: 37.5 kHz is narrower than any 3GPP inter-carrier
# guard band and wider than an OFDM DC notch, so it cannot join two carriers
# that a single tile would have kept apart.
DEFAULT_STITCH_GAP_HZ = DEFAULT_MERGE_GAP_HZ


@dataclass(frozen=True)
class SurveyBlock:
    """One occupied block in absolute frequency, possibly spanning tiles.

    ``low_hz``/``high_hz`` are the outer edges of the occupied run. There is
    deliberately no ``centre_hz`` property: a block centre is not a channel
    centre and nothing in this module is allowed to treat it as one.
    """

    low_hz: float
    high_hz: float
    peak_hz: float
    peak_over_floor_db: float
    n_bins: int
    tiles: tuple[int, ...] = ()

    @property
    def width_hz(self) -> float:
        return self.high_hz - self.low_hz

    @property
    def stitched(self) -> bool:
        """True if this block was assembled from more than one tile's blocks."""
        return len(self.tiles) > 1

    def overlap_hz(self, low_hz: float, high_hz: float) -> float:
        """Width of the intersection of this block with ``[low_hz, high_hz]``."""
        return max(0.0, min(self.high_hz, high_hz) - max(self.low_hz, low_hz))


def blocks_from_mask(mask: OccupancyMask) -> list[tuple[int, OccupiedBlock]]:
    """``(tile_index, block)`` pairs from one Stage A mask."""
    tile_index = int(mask.meta.get("tile_index", -1))
    return [(tile_index, block) for block in mask.blocks]


def blocks_from_jsonl(path: Path) -> list[tuple[int, OccupiedBlock]]:
    """Read a Stage A ``blocks.jsonl`` fixture into ``(tile_index, block)`` pairs.

    The file is one JSON object per block, as ``tools/survey_occupancy.py``
    writes it: the tile's index and centre, then every ``OccupiedBlock``
    field. Unknown keys are dropped rather than passed through, so a later
    tool adding a column does not break this reader.
    """
    fields = {"low_hz", "high_hz", "peak_hz", "peak_dbfs",
              "peak_over_floor_db", "n_bins"}
    out: list[tuple[int, OccupiedBlock]] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out.append((int(row["tile_index"]),
                    OccupiedBlock(**{k: row[k] for k in fields})))
    return out


def stitch_blocks(
    items: Iterable[tuple[int, OccupiedBlock]],
    *,
    gap_hz: float = DEFAULT_STITCH_GAP_HZ,
) -> list[SurveyBlock]:
    """Merge per-tile blocks into absolute-frequency blocks.

    Two jobs at once, and they are the same operation:

    * a carrier cut in half by a tile boundary becomes one block again;
    * the same carrier seen by two overlapping tiles becomes one block rather
      than two near-duplicates that would each generate the same hypotheses.

    Blocks whose spans overlap or come within ``gap_hz`` of each other are
    unioned. The peak kept is the strongest of the merged set; ``n_bins`` is
    summed, so for a block seen twice it over-counts -- it is a size hint for
    reporting, never an input to a hypothesis.
    """
    ordered = sorted(items, key=lambda pair: (pair[1].low_hz, pair[1].high_hz))
    merged: list[dict] = []
    for tile_index, block in ordered:
        if merged and block.low_hz <= merged[-1]["high_hz"] + gap_hz:
            cur = merged[-1]
            cur["high_hz"] = max(cur["high_hz"], block.high_hz)
            cur["n_bins"] += block.n_bins
            cur["tiles"].add(tile_index)
            if block.peak_over_floor_db > cur["peak_over_floor_db"]:
                cur["peak_hz"] = block.peak_hz
                cur["peak_over_floor_db"] = block.peak_over_floor_db
        else:
            merged.append({
                "low_hz": block.low_hz,
                "high_hz": block.high_hz,
                "peak_hz": block.peak_hz,
                "peak_over_floor_db": block.peak_over_floor_db,
                "n_bins": block.n_bins,
                "tiles": {tile_index},
            })

    return [
        SurveyBlock(
            low_hz=m["low_hz"],
            high_hz=m["high_hz"],
            peak_hz=m["peak_hz"],
            peak_over_floor_db=m["peak_over_floor_db"],
            n_bins=m["n_bins"],
            tiles=tuple(sorted(m["tiles"])),
        )
        for m in merged
    ]


# ---------------------------------------------------------------------------
# The hypothesis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelHypothesis:
    """One legal channel that could account for part of an occupied block.

    ``centre_hz`` is the exact frequency `arfcn.py` returns for
    ``raster_index`` in ``band``. It is never adjusted, snapped, averaged or
    interpolated after that call.
    """

    technology: Technology
    band: str
    raster_kind: RasterKind
    raster_index: int
    centre_hz: float
    channel_bandwidth_hz: float
    occupied_bandwidth_hz: float
    block_low_hz: float
    block_high_hz: float
    coverage: float          # fraction of the channel's occupied bw inside the block
    fill: float              # fraction of the block the channel's occupied bw covers
    contains_block_peak: bool  # does the channel's occupied span cover the block's peak
    tier: int                # bandwidth-prior tier, 0 = most likely for this width
    extra: dict = field(default_factory=dict)

    @property
    def low_hz(self) -> float:
        """Lower edge of the occupied span this channel would produce."""
        return self.centre_hz - self.occupied_bandwidth_hz / 2.0

    @property
    def high_hz(self) -> float:
        return self.centre_hz + self.occupied_bandwidth_hz / 2.0

    @property
    def key(self) -> tuple:
        """Identity of the channel itself, independent of which block found it."""
        return (self.technology.value, self.band,
                self.raster_kind.value, self.raster_index,
                self.channel_bandwidth_hz)
MIN_COVERAGE_FRACTION = 0.5


def _centre_window_hz(
    block: SurveyBlock, occupied_bw_hz: float, coverage: float,
) -> tuple[float, float] | None:
    """Range of centre frequencies satisfying the coverage rule, or None.

    Solving ``intersection([c - occ/2, c + occ/2], block) >= coverage * occ``
    for ``c`` gives ``[block.low + (coverage - 0.5) * occ,
    block.high - (coverage - 0.5) * occ]``, subject to the block being wide
    enough to contain ``coverage * occ`` at all.
    """
    if block.width_hz < coverage * occupied_bw_hz:
        return None
    slack = (coverage - 0.5) * occupied_bw_hz
    low, high = block.low_hz + slack, block.high_hz - slack
    return (low, high) if high >= low else None


# ---------------------------------------------------------------------------
# Enumerating a band's raster inside a window
# ---------------------------------------------------------------------------


def _lower_bound(
    to_hz: Callable[[int], float], n_min: int, n_max: int, target_hz: float,
) -> int:
    """Smallest index in ``[n_min, n_max + 1]`` whose frequency is >= target.

    Binary search over the *existing* conversion function. Requires only that
    the conversion be non-decreasing in the index, which every raster in
    `arfcn.py` is. Writing the inverse arithmetic here instead would be a
    second raster, which docs/ROADMAP.md M15 Stage B forbids.
    """
    lo, hi = n_min, n_max + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if to_hz(mid) >= target_hz:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _indices_in_window(
    to_hz: Callable[[int], float],
    n_min: int,
    n_max: int,
    low_hz: float,
    high_hz: float,
) -> range:
    """Every index in ``[n_min, n_max]`` whose frequency lies in ``[low, high]``."""
    if n_max < n_min or high_hz < low_hz:
        return range(0)
    start = _lower_bound(to_hz, n_min, n_max, low_hz)
    stop = _lower_bound(to_hz, n_min, n_max, high_hz)
    if stop <= n_max and to_hz(stop) == high_hz:
        stop += 1
    return range(start, stop)


# ---------------------------------------------------------------------------
# Per-technology enumerators
# ---------------------------------------------------------------------------


def _emit(
    block: SurveyBlock,
    technology: Technology,
    band: str,
    raster_kind: RasterKind,
    raster_index: int,
    centre_hz: float,
    channel_bw_hz: float,
    occupied_bw_hz: float,
    extra: dict | None = None,
) -> ChannelHypothesis:
    overlap = block.overlap_hz(
        centre_hz - occupied_bw_hz / 2.0, centre_hz + occupied_bw_hz / 2.0
    )
    return ChannelHypothesis(
        technology=technology,
        band=band,
        raster_kind=raster_kind,
        raster_index=raster_index,
        centre_hz=centre_hz,
        channel_bandwidth_hz=channel_bw_hz,
        occupied_bandwidth_hz=occupied_bw_hz,
        block_low_hz=block.low_hz,
        block_high_hz=block.high_hz,
        coverage=overlap / occupied_bw_hz,
        fill=min(1.0, occupied_bw_hz / block.width_hz) if block.width_hz else 0.0,
        contains_block_peak=(
            centre_hz - occupied_bw_hz / 2.0
            <= block.peak_hz
            <= centre_hz + occupied_bw_hz / 2.0
        ),
        tier=_tier(technology, block.width_hz),
        extra=dict(extra or {}),
    )


def _gsm_hypotheses(block: SurveyBlock, coverage: float) -> list[ChannelHypothesis]:
    window = _centre_window_hz(block, GSM_OCCUPIED_BANDWIDTH_HZ, coverage)
    if window is None:
        return []
    out: list[ChannelHypothesis] = []
    for row in GSM_ARFCN_BANDS:
        def to_hz(n: int, _name: str = row.name) -> float:
            return gsm_arfcn_to_hz(n, _name)

        for arfcn_index in _indices_in_window(
            to_hz, row.arfcn_low, row.arfcn_high, *window
        ):
            out.append(_emit(
                block, Technology.GSM, row.name, RasterKind.GSM_ARFCN,
                arfcn_index, to_hz(arfcn_index),
                GSM_CHANNEL_BANDWIDTH_HZ, GSM_OCCUPIED_BANDWIDTH_HZ,
            ))
    return out


def _wcdma_hypotheses(block: SurveyBlock, coverage: float) -> list[ChannelHypothesis]:
    window = _centre_window_hz(block, WCDMA_OCCUPIED_BANDWIDTH_HZ, coverage)
    if window is None:
        return []
    out: list[ChannelHypothesis] = []
    for band, row in sorted(UTRA_DL_BANDS.items()):
        def to_hz(n: int, _band: int = band) -> float:
            return arfcn.uarfcn_to_hz(n, _band)

        for uarfcn in _indices_in_window(
            to_hz, row.n_dl_min, row.n_dl_max, *window
        ):
            out.append(_emit(
                block, Technology.WCDMA, str(band), RasterKind.UARFCN,
                uarfcn, to_hz(uarfcn),
                NOMINAL_CHANNEL_BANDWIDTH_HZ, WCDMA_OCCUPIED_BANDWIDTH_HZ,
            ))
    return out


def _lte_hypotheses(block: SurveyBlock, coverage: float) -> list[ChannelHypothesis]:
    out: list[ChannelHypothesis] = []
    for channel_bw in sorted(LTE_BANDWIDTH_HZ_TO_PRB):
        occupied = lte_occupied_bandwidth_hz(channel_bw)
        window = _centre_window_hz(block, occupied, coverage)
        if window is None:
            continue
        for band, row in sorted(LTE_DL_BANDS.items()):
            def to_hz(n: int, _band: int = band) -> float:
                return arfcn.earfcn_to_hz(n, _band)

            for earfcn in _indices_in_window(
                to_hz, row.n_dl_min, row.n_dl_max, *window
            ):
                centre = to_hz(earfcn)
                if (centre - channel_bw / 2.0 < row.f_dl_low_hz
                        or centre + channel_bw / 2.0 > row.f_dl_high_hz):
                    continue
                out.append(_emit(
                    block, Technology.LTE, str(band), RasterKind.EARFCN,
                    earfcn, centre, channel_bw, occupied,
                    extra={"n_rb": LTE_BANDWIDTH_HZ_TO_PRB[channel_bw]},
                ))
    return out


def _nr_ss_raster_rows(band: int) -> list[tuple[int, str, list[arfcn.GscnEntry]]]:
    """``(ssb_scs_khz, ss_block_pattern, entries)`` for one NR band.

    Uses the transcribed TS 38.104 Table 5.4.3.3-1 row when there is one.
    A band whose row is TODO(spec) -- none of the transcribed bands since
    2026-10-09, when D80 resolved n38 -- falls back to
    ``enumerate_gscn``, the whole in-band raster, with *both* FR1 SSB
    subcarrier spacings enumerated as separate hypotheses. That is an
    explicitly wider hypothesis set, flagged as such in ``extra``, not a guess
    about which row the spec has.
    """
    row = NR_DL_BANDS[band]
    if row.ss_raster:
        return [
            (entry.ssb_scs_khz, entry.ss_block_pattern,
             [arfcn.GscnEntry(gscn=g, freq_hz=arfcn.gscn_to_hz(g))
              for g in entry.gscns()])
            for entry in row.ss_raster
        ]
    entries = arfcn.enumerate_gscn(band)
    return [(scs, "unknown", entries) for scs in FR1_SSB_SCS_KHZ]


def _nr_hypotheses(block: SurveyBlock, coverage: float) -> list[ChannelHypothesis]:
    out: list[ChannelHypothesis] = []
    for band, row in sorted(NR_DL_BANDS.items()):
        if row.f_dl_high_hz < block.low_hz or row.f_dl_low_hz > block.high_hz:
            continue
        for scs_khz, pattern, entries in _nr_ss_raster_rows(band):
            span = ssb_span_hz(scs_khz)
            window = _centre_window_hz(block, span, coverage)
            if window is None:
                continue
            low_hz, high_hz = window
            for entry in entries:
                if not low_hz <= entry.freq_hz <= high_hz:
                    continue
                out.append(_emit(
                    block, Technology.NR, f"n{band}", RasterKind.GSCN,
                    entry.gscn, entry.freq_hz, span, span,
                    extra={
                        "ssb_scs_khz": scs_khz,
                        "ss_block_pattern": pattern,
                        "is_ssb_position": True,
                        "provisional_ss_raster": not row.ss_raster,
                    },
                ))
    return out


# ---------------------------------------------------------------------------
# Bandwidth priors — a ranking, never a filter
# ---------------------------------------------------------------------------
#
#
# Nothing is discarded. `hypotheses_for_block` returns every tier, sorted;
# `top_n` is the only thing that ever truncates and the caller has to ask.

# A block up to two GSM channels wide. Wider than this and a 200 kHz carrier
# is a fragment of the block rather than an explanation of it.
GSM_BLOCK_MAX_HZ = 2.0 * GSM_CHANNEL_BANDWIDTH_HZ

# One 5 MHz WCDMA channel plus a guard band either side. Below this, a block
# is one carrier's worth of spectrum and WCDMA is the technology that has
# exactly one carrier of that width.
WCDMA_BLOCK_MAX_HZ = 6_000_000.0
_TIERS: tuple[tuple[float, dict[Technology, int]], ...] = (
    (GSM_BLOCK_MAX_HZ, {
        Technology.GSM: 0, Technology.WCDMA: 2,
        Technology.LTE: 2, Technology.NR: 2,
    }),
    (WCDMA_BLOCK_MAX_HZ, {
        Technology.WCDMA: 0, Technology.LTE: 1,
        Technology.NR: 1, Technology.GSM: 1,
    }),
    (float("inf"), {
        Technology.LTE: 1, Technology.NR: 1,
        Technology.WCDMA: 1, Technology.GSM: 1,
    }),
)


def _tier(technology: Technology, block_width_hz: float) -> int:
    for max_width_hz, tiers in _TIERS:
        if block_width_hz <= max_width_hz:
            return tiers[technology]
    raise AssertionError("unreachable: the last tier row is unbounded")


def rank_key(hypothesis: ChannelHypothesis) -> tuple:
    """Total order over hypotheses for one block, best first.

    ``(tier, peak, -coverage, -fill, centre, technology, band, index)``:

    None of these can move a centre. They are computed *from* a centre that
    `arfcn.py` already produced, and they only reorder a list whose membership
    was fixed by the raster. Ordering legal candidates by how well each lines
    up with the observed energy is not the same operation as deriving a centre
    from that energy, which is what design decision 2 forbids -- and
    `test_the_block_peak_is_never_a_candidate_centre_unless_it_is_on_raster`
    holds the line.

"""
    return (
        hypothesis.tier,
        not hypothesis.contains_block_peak,
        -hypothesis.coverage,
        -hypothesis.fill,
        hypothesis.centre_hz,
        hypothesis.technology.value,
        hypothesis.band,
        hypothesis.raster_index,
    )


# ---------------------------------------------------------------------------
# The public entry points
# ---------------------------------------------------------------------------


def hypotheses_for_block(
    block: SurveyBlock,
    *,
    coverage: float = MIN_COVERAGE_FRACTION,
    technologies: Sequence[Technology] | None = None,
) -> list[ChannelHypothesis]:
    """Every legal channel consistent with one block, ranked, none discarded.

    A wide block yields hypotheses **across its whole width at the raster
    step**, not one at its centre: a 40 MHz block in band 1 is several
    carriers and is enumerated as such (docs/ROADMAP.md M15 Stage B task 3).
    """
    wanted = set(technologies or list(Technology))
    out: list[ChannelHypothesis] = []
    if Technology.GSM in wanted:
        out += _gsm_hypotheses(block, coverage)
    if Technology.WCDMA in wanted:
        out += _wcdma_hypotheses(block, coverage)
    if Technology.LTE in wanted:
        out += _lte_hypotheses(block, coverage)
    if Technology.NR in wanted:
        out += _nr_hypotheses(block, coverage)
    out.sort(key=rank_key)
    logger.debug(
        "hypotheses_for_block: %.3f-%.3f MHz (%.3f MHz wide) -> %d candidates",
        block.low_hz / 1e6, block.high_hz / 1e6, block.width_hz / 1e6, len(out),
    )
    return out


def hypotheses_for_blocks(
    blocks: Iterable[SurveyBlock],
    *,
    coverage: float = MIN_COVERAGE_FRACTION,
    technologies: Sequence[Technology] | None = None,
) -> list[list[ChannelHypothesis]]:
    """`hypotheses_for_block` over a sweep, one ranked list per block."""
    return [
        hypotheses_for_block(b, coverage=coverage, technologies=technologies)
        for b in blocks
    ]


def top_n(hypotheses: Sequence[ChannelHypothesis], n: int) -> list[ChannelHypothesis]:
    """The ``n`` best-ranked hypotheses.

    The only truncation in this module, and the caller has to ask for it. A
    truncated list is a budget decision, not a finding: what was dropped is
    still legal and still possible.
    """
    return sorted(hypotheses, key=rank_key)[:n]


# ---------------------------------------------------------------------------
# Bounding the output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateBudget:
    """How many candidates a set of blocks produced, and in what shape.

    ``distinct_centres`` is the figure that decides affordability, not
    ``hypotheses``: several hypotheses at one frequency (a GSM ARFCN, an
    EARFCN and a UARFCN can all land on the same centre) are one place to
    point a detector, and a Stage C classifier run there tests all of them
    from the same samples.
    """

    blocks: int
    hypotheses: int
    distinct_centres: int
    distinct_channels: int
    by_technology: dict[str, int]
    max_per_block: int
    median_per_block: float

    def affordable_cost_s(self, wall_clock_budget_s: float) -> float:
        """Seconds per candidate that would fit ``wall_clock_budget_s``."""
        return wall_clock_budget_s / self.hypotheses if self.hypotheses else float("inf")

    def affordable_cost_per_centre_s(self, wall_clock_budget_s: float) -> float:
        """Seconds per *distinct centre* that would fit the same budget."""
        if not self.distinct_centres:
            return float("inf")
        return wall_clock_budget_s / self.distinct_centres


def candidate_budget(
    per_block: Sequence[Sequence[ChannelHypothesis]],
) -> CandidateBudget:
    """Count a sweep's candidates, per block and in total."""
    counts = [len(h) for h in per_block]
    flat = [h for block in per_block for h in block]
    by_technology: dict[str, int] = {}
    for h in flat:
        by_technology[h.technology.value] = by_technology.get(h.technology.value, 0) + 1
    return CandidateBudget(
        blocks=len(per_block),
        hypotheses=len(flat),
        distinct_centres=len({round(h.centre_hz) for h in flat}),
        distinct_channels=len({h.key for h in flat}),
        by_technology=dict(sorted(by_technology.items())),
        max_per_block=max(counts, default=0),
        median_per_block=float(statistics.median(counts)) if counts else 0.0,
    )
