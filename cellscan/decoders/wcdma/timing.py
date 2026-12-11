# SPDX-License-Identifier: AGPL-3.0-or-later
"""Frame-boundary timing tracking for long P-CCPCH windows (M13 Stage E).

Stage E cannot avoid it. SIB1 is scheduled at `rep64` -- 640 ms per
repetition -- so a single occurrence of it does not fit inside the window
Stage C is valid over.

**What this module does not do.** It does not close a loop, and it does not
track anything faster than a clock offset. It measures where the frame
boundary actually is at a handful of anchor points across the capture, fits a
straight line through those measurements, and reports the residual so a
caller can see whether a straight line was the right model. A drift that is
not linear shows up as a large residual rather than as a silently wrong
answer. There is no phase-locked loop, no bandwidth to tune and no state
carried between calls, which keeps the whole thing testable off a synthetic
capture with a known, imposed drift.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from cellscan.model.wcdma_constants import CHIPS_PER_FRAME

logger = logging.getLogger("cellscan.decoders.wcdma.timing")

__all__ = [
    "FrameTiming",
    "estimate_frame_timing",
    "frame_starts",
    "to_chips_tracked",
]

DEFAULT_ANCHOR_STRIDE_FRAMES = 25
"""Interval between timing anchors in frames."""

DEFAULT_ANCHOR_BLOCK_FRAMES = 4
"""Frames used per timing anchor."""

DEFAULT_SEARCH_RADIUS_SAMPLES = 8
"""Samples searched on either side of the predicted boundary."""

MAX_RESIDUAL_SAMPLES = 2.0
"""Maximum RMS residual for accepting the linear timing model."""


@dataclass(frozen=True)
class FrameTiming:
    """A linear frame-boundary model, and the measurements behind it."""

    frame_start_sample: int
    """The boundary at frame 0, as supplied -- never re-derived here."""
    n_frames: int
    samples_per_frame: int

    drift_samples_per_frame: float
    """Slope of the fitted line. Positive means the boundary arrives later
    than a nominal chip clock predicts."""
    intercept_samples: float
    """Fitted offset at frame 0. Non-zero mostly reflects the half-sample
    resolution of the boundary Stage C handed in, not a real disagreement."""

    ppm: float
    """`drift_samples_per_frame` as a fractional clock error, in parts per
    million: one frame is 38400 chips, so a whole sample per frame at two
    samples per chip is 13 ppm."""

    anchor_frames: tuple[int, ...]
    anchor_offsets: tuple[int, ...]
    anchor_margins_db: tuple[float, ...]
    """Best-offset CPICH power over the mean over the searched offsets. A
    flat search -- nothing to lock to -- lands near 0 dB."""

    residual_rms_samples: float
    fit_ok: bool
    """False when the residual exceeds :data:`MAX_RESIDUAL_SAMPLES`, or when
    fewer than three anchors were measurable. A caller must not extract a
    long window on a failed fit; it must fall back to Stage C's untracked
    behaviour and say so."""

    def offset_at(self, frame_index: np.ndarray | int) -> np.ndarray:
        """The fitted boundary correction, in samples, at a frame index."""
        index = np.asarray(frame_index, dtype=np.float64)
        return self.intercept_samples + self.drift_samples_per_frame * index


def _anchor_offset(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    start_sample: int,
    block_frames: int,
    primary_scrambling_code_index: int,
    predicted: int,
    radius: int,
) -> tuple[int | None, float]:
    """Best integer sample offset near `predicted`, by CPICH power.

    Candidate offsets whose block would fall outside the capture are
    skipped, not fatal -- the first anchor of a window that starts at sample
    zero has half its search range behind the file. Returns
    `(None, -inf)` only when no candidate at all fits, which does end the
    anchor sequence.
    """
    from cellscan.decoders.wcdma.cpich import cpich_power

    needed = block_frames * CHIPS_PER_FRAME * samples_per_chip
    offsets: list[int] = []
    powers: list[float] = []
    for offset in range(predicted - radius, predicted + radius + 1):
        begin = start_sample + offset
        if begin < 0 or begin + needed > samples.size:
            continue
        block = _derotated(samples, sample_rate_hz, cfo_hz, begin, needed)
        chips = block.reshape(-1, samples_per_chip).sum(axis=1)
        offsets.append(offset)
        powers.append(cpich_power(chips, primary_scrambling_code_index, block_frames))
    if not offsets:
        return None, float("-inf")

    best = int(np.argmax(powers))
    mean_power = float(np.mean(powers))
    margin = (
        10.0 * np.log10(powers[best] / mean_power) if mean_power > 0.0 else float("-inf")
    )
    return offsets[best], margin


def _derotated(
    samples: np.ndarray, sample_rate_hz: float, cfo_hz: float, start: int, count: int
) -> np.ndarray:
    """One slice of the capture with Stage A's CFO removed.

    The phase ramp uses the **absolute** sample index, so slices taken at
    different points in the capture stay phase-coherent with each other --
    which is what lets a channel estimate span a boundary between two
    separately-assembled frames. `cpich.derotate` does the same arithmetic to
    a whole array; doing it per slice is what keeps a 3 s capture from being
    rotated (and doubled in memory) in one go.
    """
    block = samples[start : start + count]
    if not cfo_hz:
        return block.astype(np.complex64)
    k = np.arange(start, start + count, dtype=np.float64)
    return (block * np.exp(-2j * np.pi * cfo_hz * k / sample_rate_hz)).astype(
        np.complex64
    )


def estimate_frame_timing(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    frame_start_sample: int,
    n_frames: int,
    primary_scrambling_code_index: int,
    anchor_stride_frames: int = DEFAULT_ANCHOR_STRIDE_FRAMES,
    anchor_block_frames: int = DEFAULT_ANCHOR_BLOCK_FRAMES,
    search_radius_samples: int = DEFAULT_SEARCH_RADIUS_SAMPLES,
) -> FrameTiming:
    """Measure the frame boundary at anchors across the window, fit a line.

"""
    samples_per_frame = CHIPS_PER_FRAME * samples_per_chip
    anchor_frames: list[int] = []
    offsets: list[int] = []
    margins: list[float] = []

    predicted = 0
    for frame in range(0, n_frames, anchor_stride_frames):
        if frame + anchor_block_frames > n_frames:
            break
        offset, margin = _anchor_offset(
            samples,
            samples_per_chip,
            sample_rate_hz,
            cfo_hz,
            frame_start_sample + frame * samples_per_frame,
            anchor_block_frames,
            primary_scrambling_code_index,
            predicted,
            search_radius_samples,
        )
        if offset is None:
            break
        anchor_frames.append(frame)
        offsets.append(offset)
        margins.append(margin)
        predicted = offset

    if len(anchor_frames) >= 2:
        x = np.asarray(anchor_frames, dtype=np.float64)
        y = np.asarray(offsets, dtype=np.float64)
        slope, intercept = np.polyfit(x, y, 1)
        residual = float(np.sqrt(np.mean((y - (slope * x + intercept)) ** 2)))
    else:
        slope, intercept, residual = 0.0, 0.0, float("inf")

    fit_ok = len(anchor_frames) >= 3 and residual <= MAX_RESIDUAL_SAMPLES
    ppm = float(slope) / samples_per_frame * 1e6

    logger.debug(
        "timing psc=%d anchors=%d slope=%.4f samples/frame (%.3f ppm) residual=%.2f",
        primary_scrambling_code_index, len(anchor_frames), slope, ppm, residual,
    )

    return FrameTiming(
        frame_start_sample=int(frame_start_sample),
        n_frames=int(n_frames),
        samples_per_frame=int(samples_per_frame),
        drift_samples_per_frame=float(slope),
        intercept_samples=float(intercept),
        ppm=ppm,
        anchor_frames=tuple(anchor_frames),
        anchor_offsets=tuple(offsets),
        anchor_margins_db=tuple(margins),
        residual_rms_samples=residual,
        fit_ok=bool(fit_ok),
    )


def frame_starts(timing: FrameTiming, n_frames: int | None = None) -> np.ndarray:
    """Per-frame start samples from the fitted line, rounded to a sample."""
    count = timing.n_frames if n_frames is None else n_frames
    index = np.arange(count)
    nominal = timing.frame_start_sample + index * timing.samples_per_frame
    return nominal + np.rint(timing.offset_at(index)).astype(np.int64)


def to_chips_tracked(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    starts: np.ndarray,
    sample_phase: int = 0,
) -> np.ndarray:
    """`pccpch.to_chips`, one frame at a time, at a per-frame frame start.

    The result is indistinguishable in shape and meaning from
    `pccpch.to_chips` over the same number of frames -- 38400 chips per frame,
    each chip the sum of the `samples_per_chip` samples covering it -- and is
    consumed by `pccpch.extract_from_chips`. What differs is that frame *i*
    is taken from `starts[i]` rather than from a single boundary plus *i*
    nominal frame lengths, which is the whole point.

    Every frame is descrambled from its own boundary downstream, and the
    scrambling code repeats every frame (TS 25.213 §5.1.4), so re-anchoring
    each frame independently is not an approximation: the chip index within
    the frame is all any of the code sequences depend on.
    """
    if not 0 <= sample_phase < samples_per_chip:
        raise ValueError(
            f"sample_phase must be 0..{samples_per_chip - 1}, got {sample_phase}"
        )
    needed = CHIPS_PER_FRAME * samples_per_chip
    out = np.empty(len(starts) * CHIPS_PER_FRAME, dtype=np.complex64)
    for i, start in enumerate(starts):
        begin = int(start) + sample_phase
        if begin < 0 or begin + needed > samples.size:
            raise ValueError(
                f"frame {i} starts at sample {begin} and needs {needed}, "
                f"capture has {samples.size - begin} available"
            )
        block = _derotated(samples, sample_rate_hz, cfo_hz, begin, needed)
        out[i * CHIPS_PER_FRAME : (i + 1) * CHIPS_PER_FRAME] = block.reshape(
            CHIPS_PER_FRAME, samples_per_chip
        ).sum(axis=1)
    return out
