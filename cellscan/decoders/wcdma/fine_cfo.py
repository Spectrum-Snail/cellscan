# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-cell fine carrier-offset estimate from the known CPICH (docs/ARCHITECTURE.md D87).

Why this exists. Stage A picks one carrier-offset value from a 2 kHz grid and every
later stage derotates by that single value (``timing.to_chips_tracked``). The channel
estimator in ``pccpch.estimate_channel`` then averages the pilot over a 40-symbol
window (2.667 ms) as if the channel were constant. A residual offset ``r`` left over
after the grid rotates the pilot inside that window and multiplies the channel
estimate by a gain of about ``sinc(r * 2.667 ms)``. That gain is negative for
``|r|`` between 375 and 750 Hz and between 1125 and 1500 Hz, which inverts every
soft bit and fails the BCH CRC on every transport block
(docs/CAPTURE_INTERFACE_UHD.md section 14). Stage A's grid pick cannot prevent it:
its correlation is over 256 chips and is flat to within about 1.5 dB over +-4 kHz, so
the pick is close to arbitrary within about +-2 kHz.

What it does. For one detected cell it measures the leftover rotation of the
despread CPICH symbols, the pilot being known (TS 25.211 section 5.3.3.1), in two
steps, and returns the offset to add to the grid value:

1. a coarse estimate from the phase between *adjacent* CPICH symbols (66.7 us
   apart, unambiguous to about +-7.5 kHz), and
2. a fine estimate from symbols four apart (266.7 us, the antenna 2 sign period,
   unambiguous to about +-1.9 kHz) after removing the coarse value.

Only symbol pairs that carry the *same* antenna 2 sign are used, so a second
transmit antenna (STTD) cannot bias the phase; the SCH-overlapped symbol 0 of each
slot is excluded. Same code path for every PSC; no argmax over cells (rule 11).

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from cellscan.decoders.wcdma import pccpch, timing
from cellscan.model.wcdma_constants import (
    CHIP_RATE_CPS,
    CHIPS_PER_FRAME,
    CPICH_ANTENNA2_PATTERN_PERIOD_SYMBOLS,
    CPICH_SPREADING_FACTOR,
)

logger = logging.getLogger("cellscan.decoders.wcdma.fine_cfo")

# One CPICH symbol, SF 256 at the 3.84 Mcps chip rate (TS 25.211 section 5.3.3.1,
# TS 25.213 section 5.1): 66.67 us.
CPICH_SYMBOL_S = CPICH_SPREADING_FACTOR / CHIP_RATE_CPS

# Coarse step: adjacent symbols. Unambiguous to 1 / (2 * 66.67 us) = +-7.5 kHz, which
# covers several ppm of receiver oscillator error at the in-scope carriers
# across typical receiver oscillator offsets.
COARSE_LAG_SYMBOLS = 1
# Fine step: four symbols, the antenna 2 sign period (TS 25.211 Figure 14), so the
# pairs are identical for both antennas. Unambiguous to about +-1.9 kHz, far more
# than the error left by the coarse step.
FINE_LAG_SYMBOLS = CPICH_ANTENNA2_PATTERN_PERIOD_SYMBOLS

# Frames of CPICH used for the frequency estimate. A longer window can
# improve averaging at the cost of latency.
ESTIMATE_FRAMES = 60
# Fewer frames than this cannot give a usable timing fit and pilot average.
MIN_FRAMES = 8
# Fewer usable symbol pairs than this: refuse rather than average noise.
MIN_PAIRS = 200
# Coherence of the pair products, |sum| / sum |.|, 1 for a pure rotation and about
# 1 / sqrt(n_pairs) (under 0.05 at MIN_PAIRS) for noise alone. PROVISIONAL: a floor
# well above the noise value, chosen without reference to any capture's pass or fail.
MIN_COHERENCE = 0.2


@dataclass(frozen=True)
class FineCfo:
    """Outcome of one cell's estimate. ``estimate_hz`` is None when none was produced."""

    estimate_hz: float | None
    coarse_hz: float | None = None
    fine_hz: float | None = None
    coherence: float | None = None
    n_pairs: int = 0
    reason: str | None = None  # why no estimate, when estimate_hz is None


def _pair_sum(u: np.ndarray, keep: np.ndarray, signs: np.ndarray, lag: int) -> tuple[complex, float, int]:
    """Sum of u[n+lag]*conj(u[n]) over pairs of usable, equal-sign symbols."""
    idx = np.arange(u.size - lag)
    ok = keep[idx] & keep[idx + lag] & (signs[idx] == signs[idx + lag])
    prod = u[idx + lag] * np.conj(u[idx])
    total = complex(np.sum(prod[ok]))
    scale = float(np.sum(np.abs(prod[ok])))
    return total, scale, int(np.count_nonzero(ok))


def _rate_hz(total: complex, lag: int) -> float:
    return float(np.angle(total) / (2.0 * np.pi * lag * CPICH_SYMBOL_S))


def estimate(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    grid_cfo_hz: float,
    frame_start: int,
    sample_phase: int,
    primary_scrambling_code: int,
    n_frames_available: int,
) -> FineCfo:
    """Leftover offset (Hz) of one cell relative to ``grid_cfo_hz``; see the module doc."""
    n_frames = min(ESTIMATE_FRAMES, int(n_frames_available))
    if n_frames < MIN_FRAMES:
        return FineCfo(None, reason=f"too_few_frames:{n_frames}")
    frame_samples = CHIPS_PER_FRAME * samples_per_chip
    try:
        track = timing.estimate_frame_timing(
            samples, samples_per_chip, sample_rate_hz, grid_cfo_hz,
            frame_start, n_frames, primary_scrambling_code,
        )
        starts = timing.frame_starts(track, n_frames)
        usable = int(np.searchsorted(starts + frame_samples + samples_per_chip, samples.size))
        starts = starts[:usable]
        if len(starts) < MIN_FRAMES:
            return FineCfo(None, reason=f"too_few_usable_frames:{len(starts)}")
        chips = timing.to_chips_tracked(
            samples, samples_per_chip, sample_rate_hz, grid_cfo_hz, starts, sample_phase
        )
        cpich, _ = pccpch.despread(chips, primary_scrambling_code, len(starts))
    except ValueError as exc:
        return FineCfo(None, reason=f"window_unusable:{exc}")

    n = len(starts)
    u = np.asarray(cpich, dtype=np.complex128)
    keep = ~pccpch.sch_symbol_mask(n)
    signs = pccpch.cpich_antenna2_signs(n)

    total, scale, n_pairs = _pair_sum(u, keep, signs, COARSE_LAG_SYMBOLS)
    if n_pairs < MIN_PAIRS or scale <= 0.0:
        return FineCfo(None, n_pairs=n_pairs, reason="too_few_pairs_or_no_energy")
    coarse = _rate_hz(total, COARSE_LAG_SYMBOLS)
    coarse_coherence = abs(total) / scale

    k = np.arange(u.size, dtype=np.float64)
    u2 = u * np.exp(-2j * np.pi * coarse * k * CPICH_SYMBOL_S)
    total2, scale2, n_pairs2 = _pair_sum(u2, keep, signs, FINE_LAG_SYMBOLS)
    if n_pairs2 < MIN_PAIRS or scale2 <= 0.0:
        return FineCfo(None, coarse_hz=coarse, n_pairs=n_pairs2, reason="too_few_pairs_or_no_energy")
    fine = _rate_hz(total2, FINE_LAG_SYMBOLS)
    coherence = abs(total2) / scale2
    if not np.isfinite(coarse + fine + coherence):
        return FineCfo(None, coarse_hz=coarse, reason="non_finite")
    if min(coherence, coarse_coherence) < MIN_COHERENCE:
        return FineCfo(
            None, coarse_hz=coarse, fine_hz=fine, coherence=float(coherence),
            n_pairs=n_pairs2, reason=f"low_coherence:{min(coherence, coarse_coherence):.3f}",
        )
    return FineCfo(
        coarse + fine, coarse_hz=coarse, fine_hz=fine, coherence=float(coherence), n_pairs=n_pairs2
    )
