# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage 0 — which spectrum the survey sweeps, and in what tiles.

Two jobs, kept separate:

1. **The band plan.** Which downlink spectrum is in scope. This is *derived*
   from the four per-RAT band tables this project already maintains --
   ``LTE_DL_BANDS``, ``NR_DL_BANDS``, ``GSM_ARFCN_BANDS`` and
   ``UTRA_DL_BANDS`` -- and never re-transcribed here. Adding a band to any
   of those tables widens the survey automatically; that is the point.
   docs/ROADMAP.md M15 is explicit that this module must not become a fifth
   source of truth for band edges.

2. **The tile plan.** Given the band plan and one tile's usable passband
   width, the ordered list of tile centres the sweep visits, with enough
   overlap that the union of tile passbands covers every in-scope range with
   no gap. ``tile_coverage_gaps()`` proves that rather than asserting it, and
   tests/test_survey_band_plan.py runs it over the real plan.

Nothing in this module detects, thresholds, or classifies anything. That is
Stage A onward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from cellscan.capture.registry import configured_device_capabilities, device_capabilities
from cellscan.model.gsm_constants import GSM_ARFCN_BANDS, GsmArfcnBand
from cellscan.model.lte_constants import LTE_DL_BANDS
from cellscan.model.nr_constants import NR_DL_BANDS
from cellscan.model.wcdma_constants import (
    NOMINAL_CHANNEL_BANDWIDTH_HZ,
    UTRA_DL_BANDS,
)

_CAPS = configured_device_capabilities()

# ---------------------------------------------------------------------------
# Capture geometry — confirmed against the OTA capture tool's own source, not recalled
# ---------------------------------------------------------------------------
#
# CLAUDE.md rule 8 / the Stage 0 prompt: every figure below was checked rather
# than assumed, and where the check disagreed with the recalled value the
# checked value is used and the disagreement is recorded.
SURVEY_SAMPLE_RATE_HZ = _CAPS.survey_sample_rate_hz if _CAPS is not None else None

# `--useful-bandwidth-fraction`, the raw-mode usable fraction of the applied
# sample rate. The recalled figure was 0.8; the real default is
# **0.80078125 = 49.2 / 61.44** --
# the OTA capture tool's CaptureConfig.cpp:155 (the cxxopts default_value)
# and :44 (`useful_bandwidth_fraction = 49.2 / 61.44`). The OTA capture tool rejects
# `--bandwidth` above `sample_rate * fraction` at validateConfig time, so this
# is a hard ceiling, not a convention.
USEFUL_BANDWIDTH_FRACTION = _CAPS.useful_bandwidth_fraction if _CAPS is not None else None

# One tile's declared usable passband: 49.2 MHz at 61.44 MS/s. Read back on
# the 2026-08-27 probe as `ota:useful_bandwidth_hz = 49200000.0`.
#
# Floored to a whole hertz, which is not cosmetic: 61.44e6 * (49.2 / 61.44)
# evaluates to 49200000.00000001 in binary floating point, and the OTA capture tool's
# validateConfig compares `--bandwidth` against its own product with `>`.
# Passing the unfloored value makes every capture in the sweep fail with
# exit 2 -- observed, 2026-08-27.
TILE_PASSBAND_HZ = float(
    math.floor(SURVEY_SAMPLE_RATE_HZ * USEFUL_BANDWIDTH_FRACTION)
) if _CAPS is not None else None

# Fraction of a tile's passband that must be shared with its neighbour.
#
TILE_OVERLAP_FRACTION = 0.20


class Rat(Enum):
    """Which per-RAT band table an in-scope range came from."""

    GSM = "gsm"
    WCDMA = "wcdma"
    LTE = "lte"
    NR = "nr"


@dataclass(frozen=True)
class DlRange:
    """One radio access technology's downlink range for one operating band.

"""

    rat: Rat
    band: str
    low_hz: int
    high_hz: int

    def __post_init__(self) -> None:
        if self.high_hz <= self.low_hz:
            raise ValueError(f"{self.rat.value} band {self.band}: empty range")

    @property
    def span_hz(self) -> int:
        return self.high_hz - self.low_hz


@dataclass(frozen=True)
class SweepSegment:
    """A contiguous run of in-scope spectrum, after merging overlapping ranges.

    Tiling happens per segment, not per band: band 41 wholly contains band 38
    and band 7, and LTE band 8, GSM-900 and UTRA band VIII all sit on top of
    each other. Tiling each band independently would re-capture the same
    spectrum several times over.
    """

    low_hz: int
    high_hz: int
    sources: tuple[DlRange, ...]

    @property
    def span_hz(self) -> int:
        return self.high_hz - self.low_hz


@dataclass(frozen=True)
class Tile:
    """One survey capture: a centre frequency and the passband it measures."""

    index: int
    centre_hz: int
    passband_hz: float
    segment_low_hz: int
    segment_high_hz: int

    @property
    def low_hz(self) -> float:
        return self.centre_hz - self.passband_hz / 2.0

    @property
    def high_hz(self) -> float:
        return self.centre_hz + self.passband_hz / 2.0


# ---------------------------------------------------------------------------
# The band plan
# ---------------------------------------------------------------------------


def _gsm_dl_edges(row: GsmArfcnBand) -> tuple[int, int]:
    """Outer edges of a GSM band's downlink, from its ARFCN row.

"""
    low_centre = row.uplink_at_arfcn_low_hz + row.duplex_spacing_hz
    high_centre = low_centre + row.chan_spacing_hz * (row.arfcn_high - row.arfcn_low)
    half = row.chan_spacing_hz / 2.0
    return int(low_centre - half), int(high_centre + half)


def _utra_dl_edges(band: int) -> tuple[int, int]:
    """Outer edges of a UTRA band's downlink, from its TS 25.101 Table 5.1 row.

    ``UtraDlBand.f_dl_low_hz``/``f_dl_high_hz`` are the *carrier frequency*
    range (Table 5.1's own column heading), i.e. the lowest and highest legal
    carrier centres -- 2112.4 and 2167.6 MHz for band I -- not the operating
    band edges. Half a nominal 5 MHz channel (TS 25.101 §5.4.4 / §6.8.1) is
    added at each end for the same reason as GSM.

    This is not cosmetic: it pushes band I's in-scope range to
    2109.9-2170.1 MHz, 100 kHz wider at each end than LTE band 1's
    2110-2170 MHz, and band VIII's to 924.9-960.1 MHz against LTE band 8's
    925-960 MHz. Those 100 kHz slivers are real spectrum a WCDMA carrier may
    legally occupy and the merge below keeps them.
    """
    row = UTRA_DL_BANDS[band]
    half = int(NOMINAL_CHANNEL_BANDWIDTH_HZ // 2)
    return row.f_dl_low_hz - half, row.f_dl_high_hz + half


def in_scope_ranges() -> list[DlRange]:
    """Every downlink range the survey covers, one entry per band-table row.

    The union of the four tables, exactly as the Stage 0 prompt requires. No
    band edge is written down in this module.

    Rows outside the capture backend's tuning range are dropped -- there is no way to
    capture them and a tile plan containing one would fail at the radio rather
    than here. ``NR_DL_BANDS`` is the only table that could produce one today
    and none of its populated rows does (see
    ``nr_constants.bands_within_device_range``); the filter is applied to all
    four so that adding such a row is caught here.
    """
    ranges: list[DlRange] = []

    for band, row in sorted(LTE_DL_BANDS.items()):
        ranges.append(DlRange(Rat.LTE, str(band), row.f_dl_low_hz, row.f_dl_high_hz))

    for band, row in sorted(NR_DL_BANDS.items()):
        ranges.append(DlRange(Rat.NR, f"n{band}", row.f_dl_low_hz, row.f_dl_high_hz))

    for row in GSM_ARFCN_BANDS:
        low, high = _gsm_dl_edges(row)
        ranges.append(DlRange(Rat.GSM, row.name, low, high))

    for band in sorted(UTRA_DL_BANDS):
        low, high = _utra_dl_edges(band)
        ranges.append(DlRange(Rat.WCDMA, str(band), low, high))

    _caps = device_capabilities()
    out_of_range = [
        r for r in ranges
        if r.low_hz < _caps.tune_low_hz or r.high_hz > _caps.tune_high_hz
    ]
    if out_of_range:
        raise ValueError(
            "band table rows outside the capture backend's tuning range "
            f"({_caps.tune_low_hz}-{_caps.tune_high_hz} Hz): "
            + ", ".join(f"{r.rat.value} {r.band}" for r in out_of_range)
        )

    return sorted(ranges, key=lambda r: (r.low_hz, r.high_hz, r.rat.value, r.band))


def sweep_segments() -> list[SweepSegment]:
    """`in_scope_ranges()` merged into maximal contiguous runs.

    Ranges that overlap *or touch* are merged: two ranges that abut exactly
    (LTE band 28 ends at 803 MHz where nothing starts, but LTE band 41 ends at
    2690 MHz exactly where band 7 does) must not produce a zero-width seam
    that the tile plan then has to bridge.
    """
    ranges = in_scope_ranges()
    if not ranges:
        return []

    merged: list[tuple[int, int, list[DlRange]]] = []
    for r in ranges:
        if merged and r.low_hz <= merged[-1][1]:
            low, high, sources = merged.pop()
            sources.append(r)
            merged.append((low, max(high, r.high_hz), sources))
        else:
            merged.append((r.low_hz, r.high_hz, [r]))

    return [
        SweepSegment(low_hz=low, high_hz=high, sources=tuple(sources))
        for low, high, sources in merged
    ]


# ---------------------------------------------------------------------------
# The tile plan
# ---------------------------------------------------------------------------


def _segment_tile_centres(
    segment: SweepSegment,
    passband_hz: float,
    overlap_fraction: float,
) -> list[int]:
    """Tile centres covering one segment, with at least the asked-for overlap.

    A segment narrower than one passband gets a single tile at its midpoint,
    which overhangs the segment at both ends -- deliberate, and cheaper than
    the alternative.

    Otherwise the tile count is the smallest that can span the segment at the
    nominal step ``passband * (1 - overlap_fraction)``, and the centres are
    then spread *evenly* between the two extreme positions. Even spreading can
    only shrink the realised step below the nominal one, so the realised
    overlap is always at least ``overlap_fraction``; it never leaves a wider
    seam in the middle than at the ends, which a fixed-step walk plus a
    tacked-on final tile would.

    Centres are rounded to whole hertz because the OTA capture tool reads
    `main/centerfreq` back and fails on a mismatch greater than 1 Hz
    (docs/CAPTURE_INTERFACE.md §4).
    """
    if not 0.0 <= overlap_fraction < 1.0:
        raise ValueError(f"overlap_fraction must be in [0, 1), got {overlap_fraction}")
    if passband_hz <= 0.0:
        raise ValueError(f"passband_hz must be positive, got {passband_hz}")

    first = segment.low_hz + passband_hz / 2.0
    last = segment.high_hz - passband_hz / 2.0

    if last <= first:
        return [round((segment.low_hz + segment.high_hz) / 2.0)]

    step = passband_hz * (1.0 - overlap_fraction)
    n = int(math.ceil((last - first) / step)) + 1
    return [round(first + (last - first) * i / (n - 1)) for i in range(n)]


def tile_plan(
    passband_hz: float = TILE_PASSBAND_HZ,
    overlap_fraction: float = TILE_OVERLAP_FRACTION,
) -> list[Tile]:
    """The ordered list of tiles the sweep captures, low frequency first.

    Ordered by frequency rather than by band so the sweep walks the spectrum
    monotonically; nothing depends on the order, but a monotonic walk makes a
    partially completed sweep easy to read.
    """
    tiles: list[Tile] = []
    for segment in sweep_segments():
        for centre in _segment_tile_centres(segment, passband_hz, overlap_fraction):
            tiles.append(
                Tile(
                    index=len(tiles),
                    centre_hz=centre,
                    passband_hz=passband_hz,
                    segment_low_hz=segment.low_hz,
                    segment_high_hz=segment.high_hz,
                )
            )
    return tiles


def tile_coverage_gaps(
    tiles: list[Tile] | None = None,
    passband_override_hz: float | None = None,
) -> list[tuple[Rat, str, float, float]]:
    """Spectrum that is in scope but covered by no tile passband.

    The whole of Gate 0 in one function: an empty list means the union of tile
    passbands covers every in-scope band's full 3GPP downlink range. Returns
    ``(rat, band, gap_low_hz, gap_high_hz)`` for each uncovered run so a
    failure names the band rather than just failing.

    Computed by subtracting the merged tile passbands from each individual
    ``DlRange`` -- per band, not per merged segment, so a segment-merge bug
    cannot hide a hole.

    ``passband_override_hz`` re-measures the *same* tile centres against a
    different passband width. It exists so a test can prove this function is
    capable of reporting a gap at all: narrow the passband and the seams the
    plan relies on must open up.
    """
    if tiles is None:
        tiles = tile_plan()

    covered: list[tuple[float, float]] = []
    for tile in sorted(tiles, key=lambda t: t.centre_hz):
        half = (passband_override_hz or tile.passband_hz) / 2.0
        low_hz, high_hz = tile.centre_hz - half, tile.centre_hz + half
        if covered and low_hz <= covered[-1][1]:
            low, high = covered.pop()
            covered.append((low, max(high, high_hz)))
        else:
            covered.append((low_hz, high_hz))

    gaps: list[tuple[Rat, str, float, float]] = []
    for r in in_scope_ranges():
        cursor = float(r.low_hz)
        for low, high in covered:
            if high <= cursor:
                continue
            if low >= r.high_hz:
                break
            if low > cursor:
                gaps.append((r.rat, r.band, cursor, min(low, float(r.high_hz))))
            cursor = max(cursor, high)
            if cursor >= r.high_hz:
                break
        if cursor < r.high_hz:
            gaps.append((r.rat, r.band, cursor, float(r.high_hz)))
    return gaps
