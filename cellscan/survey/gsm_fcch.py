# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — the GSM FCCH tone detector.

The cheapest of the four classifiers, and the only one whose signature is not
a sequence. TS 45.002 §5.2.4's own note is the whole detector:

    "This burst is equivalent to unmodulated carrier with a +1 625/24 kHz
     frequency offset, above the nominal carrier frequency"

so a BCCH carrier puts a **pure tone 67.708 kHz above its centre, for 543 us,
five times in every 51-frame multiframe** — every 46.15 ms, four times, and
then 50.77 ms once. Nothing else in a GSM downlink does that, and nothing in
an LTE, NR or WCDMA downlink does it at all.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from cellscan.survey.detection_thresholds import threshold_for
from cellscan.survey.hypotheses import Technology
from cellscan.model.gsm_constants import (
    CHANNEL_SPACING_HZ,
    FCCH_BURST_DURATION_S,
    FCCH_OFFSET_HZ,
    FCCH_REPEAT_S,
)

logger = logging.getLogger("cellscan.survey.gsm_fcch")

# Surrogate tone offsets are drawn uniformly from +/- this, which is one
# channel width either side of centre -- wide enough that a surrogate can land
# on a neighbouring carrier's energy (making it a harder competitor, which is
# the point) and narrow enough to stay inside the sub-band the detector reads.
SURROGATE_OFFSET_SPAN_HZ = CHANNEL_SPACING_HZ

SURROGATE_GUARD_HZ = 10_000.0

N_SURROGATES = 8
SURROGATE_SEED = 20260827

THRESHOLD = threshold_for(Technology.GSM)
PEAK_TO_FLOOR_GATE_DB = THRESHOLD.peak_to_floor_db
SURROGATE_MARGIN_GATE_DB = THRESHOLD.surrogate_margin_db

# Sub-band the detector reads around a candidate centre. It must hold the
# FCCH offset and every surrogate offset with room for the matched filter's
# own bandwidth (1/543 us = 1.8 kHz), and be narrow enough that a neighbouring
# carrier 200 kHz away is attenuated rather than integrated.
SUBBAND_HZ = 400_000.0

BURST_RELATIVE_THRESHOLD = 10.0 ** (-6.0 / 20.0)


@dataclass(frozen=True)
class FcchResult:

    centre_hz: float
    peak_to_floor_db: float
    surrogate_best_db: float
    surrogate_margin_db: float
    peak_time_s: float
    n_bursts: int
    median_burst_spacing_ms: float | None
    detected: bool


def surrogate_offsets_hz(rng: np.random.Generator) -> np.ndarray:
    """Eight tone offsets that are not the FCCH's, drawn once from a seed."""
    out: list[float] = []
    forbidden = (FCCH_OFFSET_HZ, -FCCH_OFFSET_HZ, 0.0)
    while len(out) < N_SURROGATES:
        f = float(rng.uniform(-SURROGATE_OFFSET_SPAN_HZ, SURROGATE_OFFSET_SPAN_HZ))
        if all(abs(f - g) >= SURROGATE_GUARD_HZ for g in forbidden):
            out.append(f)
    return np.asarray(out)


def tone_matched_filter(
    iq: np.ndarray, sample_rate_hz: float, offset_hz: float
) -> np.ndarray:
    """|coherent sum over one burst length| of `iq` mixed down by `offset_hz`.

    A tone at `offset_hz` lasting `FCCH_BURST_DURATION_S` is, after mixing, a
    constant; the matched filter for a constant over L samples is a boxcar of
    length L. Implemented as a cumulative sum, so the whole sliding filter
    costs one pass regardless of L -- which is what makes running it nine
    times per candidate (the FCCH offset plus eight surrogates) cheap enough
    to be the classifier the survey can always afford.
    """
    length = int(round(sample_rate_hz * FCCH_BURST_DURATION_S))
    if length < 2 or length > len(iq):
        raise ValueError(
            f"a {FCCH_BURST_DURATION_S * 1e6:.0f} us burst is {length} samples "
            f"at {sample_rate_hz} Hz; the window holds {len(iq)}"
        )
    t = np.arange(len(iq), dtype=np.float64) / sample_rate_hz
    mixed = np.asarray(iq, dtype=np.complex128) * np.exp(-2j * np.pi * offset_hz * t)
    acc = np.cumsum(np.concatenate([[0.0 + 0.0j], mixed]))
    return np.abs(acc[length:] - acc[:-length]) / length


def _peak_to_floor_db(magnitude: np.ndarray) -> tuple[float, int]:
    """Peak over median-power floor, in dB, and where the peak is.

    The same scoring as the LTE and NR PSS correlators, so the four
    classifiers' scores are on one scale. Adjacent outputs of a boxcar filter
    are correlated over its own length, which biases neither the peak nor the
    median: the burst occupies 543 us of a window hundreds of times longer.
    """
    power = magnitude.astype(np.float64) ** 2
    peak_idx = int(np.argmax(power))
    floor = float(np.median(power))
    if floor <= 0.0:
        return float("inf"), peak_idx
    return float(10.0 * np.log10(power[peak_idx] / floor)), peak_idx


def _burst_train(
    magnitude: np.ndarray, sample_rate_hz: float, threshold: float
) -> tuple[int, float | None]:
    """(burst count, median spacing in ms) of maxima above `threshold`.

    The minimum separation is **twice** the burst length, not one, and that is
    not a tuning knob. A boxcar matched filter of length L responds to an
    L-sample burst with a triangle 2L wide, so two maxima closer than 2L are
    one arrival's own skirt. With a separation of L the detector reported
    nine bursts and a 32.7 ms median spacing for a synthetic train of five at
    46.15 ms -- each burst counted twice, and a confidently wrong rhythm.
    """
    min_sep = int(round(2.0 * sample_rate_hz * FCCH_BURST_DURATION_S))
    above = np.flatnonzero(magnitude > threshold)
    if above.size == 0:
        return 0, None
    order = above[np.argsort(magnitude[above])[::-1]]
    accepted: list[int] = []
    for pos in order.tolist():
        if all(abs(pos - a) >= min_sep for a in accepted):
            accepted.append(pos)
    if len(accepted) < 2:
        return len(accepted), None
    spacings = np.diff(np.sort(np.asarray(accepted))) / sample_rate_hz
    return len(accepted), float(np.median(spacings) * 1e3)


def analyse(iq: np.ndarray, sample_rate_hz: float, centre_hz: float) -> FcchResult:
    """Measure one candidate centre. `iq` must already be its own sub-band.

    The FCCH score and the surrogate maximum come from the identical filter
    at different offsets -- same window, same length, same floor estimator --
    so the margin measures the offset and nothing else.
    """
    fcch = tone_matched_filter(iq, sample_rate_hz, FCCH_OFFSET_HZ)
    score, peak_idx = _peak_to_floor_db(fcch)

    rng = np.random.default_rng(SURROGATE_SEED)
    surrogate_best = -np.inf
    for offset in surrogate_offsets_hz(rng):
        s, _ = _peak_to_floor_db(tone_matched_filter(iq, sample_rate_hz, offset))
        surrogate_best = max(surrogate_best, s)

    # A "burst" has to clear two bars: the same 10 dB over the floor the peak
    # gate uses, *and* -6 dB from the strongest burst in the window. The second
    # is what makes the rhythm measurable rather than merely plausible -- every
    # FCCH burst carries the same power, so a maximum 20 dB below the loudest
    # one is a noise peak, and at 10 dB SNR there are enough of those in
    # 100 000 samples to pull the median spacing from 46.15 ms to 32.7 ms.
    floor = float(np.median(fcch.astype(np.float64) ** 2))
    threshold = max(
        float(np.sqrt(floor * 10.0 ** (PEAK_TO_FLOOR_GATE_DB / 10.0))),
        float(fcch.max()) * BURST_RELATIVE_THRESHOLD,
    )
    n_bursts, spacing_ms = _burst_train(fcch, sample_rate_hz, threshold)

    margin = score - float(surrogate_best)
    logger.debug(
        "FCCH at %.3f MHz: score %.2f dB, margin %.2f dB, %d bursts",
        centre_hz / 1e6, score, margin, n_bursts,
    )
    return FcchResult(
        centre_hz=float(centre_hz),
        peak_to_floor_db=round(score, 2),
        surrogate_best_db=round(float(surrogate_best), 2),
        surrogate_margin_db=round(margin, 2),
        peak_time_s=peak_idx / sample_rate_hz,
        n_bursts=n_bursts,
        median_burst_spacing_ms=spacing_ms,
        detected=(
            score >= PEAK_TO_FLOOR_GATE_DB and margin >= SURROGATE_MARGIN_GATE_DB
        ),
    )


def synthesise_fcch(
    n_samples: int,
    sample_rate_hz: float,
    offset_hz: float,
    *,
    snr_db: float,
    cfo_hz: float = 0.0,
    start_fraction: float = 0.137,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """An FCCH burst train in AWGN, at a stated in-band SNR.

    "In-band" here means the matched filter's own bandwidth, 1 /
    `FCCH_BURST_DURATION_S` = 1.84 kHz, and the signal power is the burst
    power times its duty cycle -- the same convention
    `cellscan.survey.lte_pss.synthesise_pss_train` and
    `tools/nr_spike.py::synthesise_ssb_capture` use, so the three
    sensitivities in docs/SURVEY.md §4 are on one scale.
    """
    rng = rng or np.random.default_rng(SURROGATE_SEED)
    n = int(n_samples)
    burst_len = int(round(sample_rate_hz * FCCH_BURST_DURATION_S))
    step = int(round(sample_rate_hz * FCCH_REPEAT_S))
    start = int(round(start_fraction * step))

    signal = np.zeros(n, dtype=np.complex128)
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    tone = np.exp(2j * np.pi * (offset_hz + FCCH_OFFSET_HZ + cfo_hz) * t)
    n_bursts = 0
    for pos in range(start, n - burst_len, step):
        signal[pos : pos + burst_len] = tone[pos : pos + burst_len]
        n_bursts += 1

    duty = n_bursts * burst_len / n
    occupied_fraction = (1.0 / FCCH_BURST_DURATION_S) / sample_rate_hz
    signal_power = duty  # the tone has unit power while it is on
    noise_power_total = (
        signal_power / (10.0 ** (snr_db / 10.0)) / occupied_fraction
    )
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(
        noise_power_total / 2.0
    )
    return (signal + noise).astype(np.complex64)
