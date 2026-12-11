# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage A — occupancy mask and contiguous-block segmentation.

Given a tile's PSD and a noise floor from `cellscan.survey.noise_floor`, this
module answers one question per bin -- *is there something here?* -- and then
groups the yesses into contiguous blocks with a lower edge, an upper edge and
a peak.

Instrument artefacts are excluded **by construction** where their position is
known a priori (the DC/LO bin at tile centre) and reported as known false
detections where it is not. See `artefact_mask`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from cellscan.capture.registry import configured_device_capabilities
from cellscan.model.lte_constants import LTE_BANDWIDTH_HZ_TO_PRB
from cellscan.survey.band_plan import TILE_OVERLAP_FRACTION, TILE_PASSBAND_HZ
from cellscan.survey.noise_floor import NoiseFloor

_CAPS = configured_device_capabilities()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Instrument artefacts
# ---------------------------------------------------------------------------
#
# DC / LO leakage appears at the tile centre. It is receiver feedthrough,
# not a carrier, so its known position is excluded from occupancy reporting.
#
DC_EXCLUSION_HALFWIDTH_HZ = 30_000.0

#
TILE_TRIM_HZ = (
    TILE_PASSBAND_HZ * TILE_OVERLAP_FRACTION / 2.0
    if TILE_PASSBAND_HZ is not None else None
)

DEFAULT_MARGIN_DB = 6.0

MEASURED_FALSE_ALARM_RATE_PER_BIN: float | None = None

MEASURED_FALSE_ALARM_RATE_PER_BIN_MAX_TRACE: float | None = None

# Gaps up to this width inside an otherwise contiguous run are closed before
# blocks are cut. 37.5 kHz = 20 bins at the survey's 1875.0 Hz resolution:
# wide enough to bridge a single-bin dropout or an OFDM DC notch, and far
# narrower than any 3GPP inter-carrier guard band, so it cannot fuse two
# carriers that the mask actually separated.
DEFAULT_MERGE_GAP_HZ = 37_500.0

# Blocks narrower than this are still returned. Nothing is silently dropped
# (CLAUDE.md rule 8); callers filter, and Stage A's own false-alarm count is
# per bin, which no width filter can flatter.
DEFAULT_MIN_WIDTH_HZ = 0.0
DEFAULT_DILATE_HZ = max(LTE_BANDWIDTH_HZ_TO_PRB) / 2.0


@dataclass(frozen=True)
class OccupiedBlock:
    """One contiguous run of occupied bins.

    Edges are the outer edges of the first and last occupied bin, i.e. the
    bin centres widened by half a resolution cell each way, so a one-bin block
    has a width of one resolution cell rather than zero.
    """

    low_hz: float
    high_hz: float
    peak_hz: float
    peak_dbfs: float
    peak_over_floor_db: float
    n_bins: int

    @property
    def width_hz(self) -> float:
        return self.high_hz - self.low_hz

    @property
    def centre_hz(self) -> float:
        """Geometric centre of the block. **Not** a channel centre.

        Deliberately not called `channel_centre_hz`: a block that merged two
        adjacent carriers has a centre that is not on any legal raster. Stage
        B hypothesises channel centres; this is only the block's midpoint.
        """
        return 0.5 * (self.low_hz + self.high_hz)


@dataclass(frozen=True)
class OccupancyMask:
    """A tile's per-bin occupancy decision, plus everything that produced it."""

    freq_hz: np.ndarray          # float64, ascending, absolute
    occupied: np.ndarray         # bool, one per bin
    threshold_dbfs: np.ndarray   # float64, floor + margin, one per bin
    floor_dbfs: np.ndarray       # float64, one per bin
    excluded: np.ndarray         # bool, artefact bins masked by construction
    method: str
    margin_db: float
    blocks: tuple[OccupiedBlock, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_bins(self) -> int:
        return int(self.freq_hz.size)

    @property
    def n_occupied(self) -> int:
        return int(np.count_nonzero(self.occupied))

    @property
    def n_evaluated(self) -> int:
        """Bins that could have fired: total minus those excluded a priori."""
        return self.n_bins - int(np.count_nonzero(self.excluded))

    @property
    def occupied_fraction(self) -> float:
        return self.n_occupied / self.n_evaluated if self.n_evaluated else 0.0


# ---------------------------------------------------------------------------
# Artefact exclusion
# ---------------------------------------------------------------------------


def artefact_mask(
    freq_hz: np.ndarray,
    centre_hz: float,
    *,
    dc_halfwidth_hz: float = DC_EXCLUSION_HALFWIDTH_HZ,
) -> np.ndarray:
    """Bins excluded a priori because the instrument, not the air, put them there.

"""
    freq = np.asarray(freq_hz, dtype=np.float64)
    return np.abs(freq - float(centre_hz)) <= float(dc_halfwidth_hz)


def trim_mask(
    freq_hz: np.ndarray,
    centre_hz: float,
    *,
    trim_hz: float = TILE_TRIM_HZ,
) -> np.ndarray:
    """Bins in the tile's outer skirt, excluded by construction.

    See `TILE_TRIM_HZ`. Returns True for bins that are *outside* the
    trustworthy inner band.
    """
    freq = np.asarray(freq_hz, dtype=np.float64)
    half = TILE_PASSBAND_HZ / 2.0 - float(trim_hz)
    return np.abs(freq - float(centre_hz)) > half


def evaluation_mask(
    freq_hz: np.ndarray,
    centre_hz: float,
    *,
    dc_halfwidth_hz: float = DC_EXCLUSION_HALFWIDTH_HZ,
    trim_hz: float = TILE_TRIM_HZ,
) -> np.ndarray:
    """Every bin excluded a priori: the DC/LO spur and the outer skirt.

"""
    return artefact_mask(freq_hz, centre_hz, dc_halfwidth_hz=dc_halfwidth_hz) | \
        trim_mask(freq_hz, centre_hz, trim_hz=trim_hz)


CLOCK_SPUR_FUNDAMENTAL_HZ = _CAPS.clock_spur_fundamental_hz if _CAPS is not None else None

# How close a detection has to be to count as one. Two PSD bins at the
# survey's 1875.0 Hz resolution.
CLOCK_SPUR_TOLERANCE_HZ = 3_750.0


def is_clock_spur(
    freq_hz: float,
    *,
    fundamental_hz: float | None = CLOCK_SPUR_FUNDAMENTAL_HZ,
    tolerance_hz: float = CLOCK_SPUR_TOLERANCE_HZ,
) -> bool:
    """True if ``freq_hz`` sits on a harmonic of the receiver's sample clock.

    Advisory only. Nothing in Stage A suppresses a detection on this basis;
    it is what lets a later stage, or a human, say *that one is the radio, not
    the air* without having to re-derive the harmonic table.
    """
    if not fundamental_hz:
        return False  # backend declares no known sample-clock spur
    n = round(float(freq_hz) / fundamental_hz)
    return abs(float(freq_hz) - n * fundamental_hz) <= tolerance_hz


def image_frequency_hz(freq_hz: float, centre_hz: float) -> float:
    """Where a signal at ``freq_hz`` would place a quadrature image.

    A complex receiver's IQ gain/phase imbalance reflects energy about the LO,
    so a carrier ``d`` Hz above centre puts an image ``d`` Hz below it. Used
    to *test* candidate detections against known-strong carriers in the same
    tile, never to suppress a detection silently.
    """
    return 2.0 * float(centre_hz) - float(freq_hz)


# ---------------------------------------------------------------------------
# The mask
# ---------------------------------------------------------------------------


def occupancy_mask(
    freq_hz: np.ndarray,
    psd_dbfs: np.ndarray,
    floor: NoiseFloor,
    *,
    margin_db: float = DEFAULT_MARGIN_DB,
    centre_hz: float | None = None,
    exclude: np.ndarray | None = None,
    merge_gap_hz: float = DEFAULT_MERGE_GAP_HZ,
    min_width_hz: float = DEFAULT_MIN_WIDTH_HZ,
    meta: dict[str, Any] | None = None,
) -> OccupancyMask:
    """Threshold a tile at ``floor + margin_db`` and cut it into blocks.

    ``exclude`` overrides the built-in artefact mask; pass ``centre_hz``
    instead to get the default DC/LO exclusion. An excluded bin is forced
    un-occupied and is left out of ``n_evaluated``, so it can neither raise
    nor flatter the false-alarm rate.

    Pure function of arrays -- no file access, no hardware -- so it can be run
    against a fixture, against a synthetic tile, or against the terminated
    control by exactly the same call.
    """
    freq = np.asarray(freq_hz, dtype=np.float64)
    psd = np.asarray(psd_dbfs, dtype=np.float64)
    if freq.shape != psd.shape or freq.ndim != 1:
        raise ValueError("freq_hz and psd_dbfs must be the same 1-D shape")

    if exclude is None:
        if centre_hz is None:
            excluded = np.zeros(freq.size, dtype=bool)
        else:
            excluded = artefact_mask(freq, centre_hz)
    else:
        excluded = np.asarray(exclude, dtype=bool)
        if excluded.shape != freq.shape:
            raise ValueError("exclude must be the same shape as freq_hz")

    threshold = floor.as_array(freq.size) + float(margin_db)
    occupied = (psd > threshold) & ~excluded

    resolution_hz = _resolution_hz(freq)
    occupied = _close_gaps(occupied, excluded, merge_gap_hz, resolution_hz)

    blocks = segment_blocks(
        freq, occupied, psd, floor.as_array(freq.size),
        min_width_hz=min_width_hz, resolution_hz=resolution_hz,
    )

    full_meta = {
        "floor_method": floor.method,
        "floor_params": dict(floor.params),
        "margin_db": float(margin_db),
        "merge_gap_hz": float(merge_gap_hz),
        "min_width_hz": float(min_width_hz),
        "resolution_hz": resolution_hz,
        "centre_hz": None if centre_hz is None else float(centre_hz),
    }
    full_meta.update(meta or {})

    return OccupancyMask(
        freq_hz=freq,
        occupied=occupied,
        threshold_dbfs=threshold,
        floor_dbfs=floor.as_array(freq.size).copy(),
        excluded=excluded,
        method=floor.method,
        margin_db=float(margin_db),
        blocks=tuple(blocks),
        meta=full_meta,
    )


def _resolution_hz(freq_hz: np.ndarray) -> float:
    if freq_hz.size < 2:
        raise ValueError("need at least two bins to know the resolution")
    return float(np.median(np.diff(freq_hz)))


def _close_gaps(
    occupied: np.ndarray,
    excluded: np.ndarray,
    merge_gap_hz: float,
    resolution_hz: float,
) -> np.ndarray:
    """Fill runs of un-occupied bins shorter than ``merge_gap_hz``.

    An excluded bin is transparent: a gap that is only excluded bins (the DC
    notch cut out of the middle of a wide carrier) closes, so excluding the LO
    spur does not split a real block in two.
    """
    gap_bins = int(np.floor(merge_gap_hz / resolution_hz))
    if gap_bins <= 0:
        return occupied
    out = occupied.copy()
    idx = np.flatnonzero(occupied)
    if idx.size < 2:
        return out
    for left, right in zip(idx[:-1], idx[1:]):
        span = right - left - 1
        if 0 < span <= gap_bins:
            out[left + 1:right] = True
    # Bins excluded a priori are never *reported* as occupied.
    out &= ~excluded
    return out


def segment_blocks(
    freq_hz: np.ndarray,
    occupied: np.ndarray,
    psd_dbfs: np.ndarray,
    floor_dbfs: np.ndarray,
    *,
    min_width_hz: float = DEFAULT_MIN_WIDTH_HZ,
    resolution_hz: float | None = None,
) -> list[OccupiedBlock]:
    """Cut a boolean mask into contiguous occupied blocks.

    A run broken only by bins that were excluded a priori is still one run --
    the caller has already closed those gaps in `occupancy_mask` -- so this is
    a plain run-length pass over the mask it is handed.
    """
    freq = np.asarray(freq_hz, dtype=np.float64)
    psd = np.asarray(psd_dbfs, dtype=np.float64)
    floor = np.broadcast_to(np.asarray(floor_dbfs, dtype=np.float64), freq.shape)
    mask = np.asarray(occupied, dtype=bool)
    if resolution_hz is None:
        resolution_hz = _resolution_hz(freq)
    half = 0.5 * resolution_hz

    blocks: list[OccupiedBlock] = []
    for start, stop in _runs(mask):
        peak_offset = int(np.argmax(psd[start:stop]))
        peak = start + peak_offset
        low = float(freq[start] - half)
        high = float(freq[stop - 1] + half)
        if (high - low) < min_width_hz:
            continue
        blocks.append(
            OccupiedBlock(
                low_hz=low,
                high_hz=high,
                peak_hz=float(freq[peak]),
                peak_dbfs=float(psd[peak]),
                peak_over_floor_db=float(psd[peak] - floor[peak]),
                n_bins=int(stop - start),
            )
        )
    return blocks


def dilate_blocks(
    blocks: Sequence[OccupiedBlock], dilate_hz: float
) -> list[OccupiedBlock]:
    """Widen each block's edges by ``dilate_hz`` on both sides.

    Adjacent blocks that overlap once widened are merged into one, keeping
    the stronger peak -- otherwise a dilated pair would silently double-count
    the same span in `n_bins`-derived statistics. `peak_over_floor_db` and
    `n_bins` are otherwise untouched: dilation only ever grows a block's
    reported span for Stage B's raster fit, it never re-measures anything.
    A non-positive `dilate_hz` returns `blocks` unchanged (as a new list).
    """
    if dilate_hz <= 0:
        return list(blocks)
    widened = [
        OccupiedBlock(
            low_hz=b.low_hz - dilate_hz, high_hz=b.high_hz + dilate_hz,
            peak_hz=b.peak_hz, peak_dbfs=b.peak_dbfs,
            peak_over_floor_db=b.peak_over_floor_db, n_bins=b.n_bins,
        )
        for b in sorted(blocks, key=lambda b: b.low_hz)
    ]
    merged: list[OccupiedBlock] = []
    for b in widened:
        if merged and b.low_hz <= merged[-1].high_hz:
            prev = merged[-1]
            stronger = b if b.peak_dbfs > prev.peak_dbfs else prev
            merged[-1] = OccupiedBlock(
                low_hz=prev.low_hz, high_hz=max(prev.high_hz, b.high_hz),
                peak_hz=stronger.peak_hz, peak_dbfs=stronger.peak_dbfs,
                peak_over_floor_db=stronger.peak_over_floor_db,
                n_bins=prev.n_bins + b.n_bins,
            )
        else:
            merged.append(b)
    return merged


def _runs(mask: np.ndarray) -> Iterable[tuple[int, int]]:
    """Yield ``(start, stop)`` half-open index pairs of every True run."""
    if mask.size == 0:
        return
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for start, stop in zip(edges[0::2], edges[1::2]):
        yield int(start), int(stop)


# ---------------------------------------------------------------------------
# False-alarm accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FalseAlarmCount:
    """What the identical detector path did on a control with no signal in it."""

    detections: int
    bins_evaluated: int
    blocks: int
    tiles: int

    @property
    def per_bin_rate(self) -> float:
        return self.detections / self.bins_evaluated if self.bins_evaluated else 0.0


def count_false_alarms(masks: Sequence[OccupancyMask]) -> FalseAlarmCount:
    """Every detection in a control sweep is a false alarm, by construction."""
    return FalseAlarmCount(
        detections=sum(m.n_occupied for m in masks),
        bins_evaluated=sum(m.n_evaluated for m in masks),
        blocks=sum(len(m.blocks) for m in masks),
        tiles=len(masks),
    )


# ---------------------------------------------------------------------------
# On-disk form — a committed mask fixture
# ---------------------------------------------------------------------------
#
# Same shape of file as Stage 0's PSDs and readable the same way: numpy
# alone, offline, no cellscan import and no hardware. Boolean arrays are
# stored as uint8 because `np.savez_compressed` handles them better and the
# reader is one `.astype(bool)`.


def write_occupancy_mask(path: Path, mask: OccupancyMask) -> Path:
    """Write one tile's occupancy mask. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(mask.meta)
    meta["method"] = mask.method
    meta["margin_db"] = mask.margin_db
    meta["blocks"] = [asdict(b) for b in mask.blocks]
    np.savez_compressed(
        path,
        freq_hz=mask.freq_hz.astype(np.float64),
        occupied=mask.occupied.astype(np.uint8),
        threshold_dbfs=np.asarray(mask.threshold_dbfs, dtype=np.float32),
        floor_dbfs=np.asarray(mask.floor_dbfs, dtype=np.float32),
        excluded=mask.excluded.astype(np.uint8),
        meta=np.array(json.dumps(meta, sort_keys=True)),
    )
    return path


def read_occupancy_mask(path: Path) -> OccupancyMask:
    """Read back what `write_occupancy_mask` wrote."""
    with np.load(Path(path), allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"]))
        blocks = tuple(OccupiedBlock(**b) for b in meta.pop("blocks", []))
        method = meta.pop("method")
        margin_db = float(meta.pop("margin_db"))
        return OccupancyMask(
            freq_hz=npz["freq_hz"],
            occupied=npz["occupied"].astype(bool),
            threshold_dbfs=npz["threshold_dbfs"].astype(np.float64),
            floor_dbfs=npz["floor_dbfs"].astype(np.float64),
            excluded=npz["excluded"].astype(bool),
            method=method,
            margin_db=margin_db,
            blocks=blocks,
            meta=meta,
        )
