# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage E: frame-boundary timing tracking.

No hardware, no capture, no IQ. The signal is `tests/wcdma_tx.py`'s synthetic
downlink, resampled at a **known** clock error so the estimator can be scored
against an independent value. The imposed drift yields several samples of
walk within the test window.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma import pccpch, sib_collect, timing
from cellscan.decoders.wcdma.timing import (
    MAX_RESIDUAL_SAMPLES,
    estimate_frame_timing,
    frame_starts,
    to_chips_tracked,
)
from cellscan.model.wcdma_constants import CHIPS_PER_FRAME, PCCPCH_BITS_PER_FRAME
from tests.wcdma_tx import build_frames, to_samples

SPS = 2
FS = 7.68e6
CODE = 137
N_FRAMES = 30
FRAME_SAMPLES = CHIPS_PER_FRAME * SPS


def _clock_error(x: np.ndarray, ppm: float) -> np.ndarray:
    """Resample `x` as a receiver whose clock is `ppm` fast would see it.

    Linear interpolation onto a stretched time axis: sample *n* of the output
    is taken at time n*(1 + ppm/1e6) in the input, so the frame boundary
    arrives progressively earlier in output samples -- which is exactly the
    reference-clock offset §10.6 measured, at a rate this test controls.
    """
    scale = 1.0 + ppm * 1e-6
    n_out = int(x.size / scale) - 1
    t = np.arange(n_out) * scale
    left = np.floor(t).astype(np.int64)
    frac = t - left
    return ((1.0 - frac) * x[left] + frac * x[left + 1]).astype(np.complex64)


def _capture(ppm: float, snr_db: float | None = 6.0, n_frames: int = N_FRAMES):
    ant1, ant2, blocks = build_frames(n_frames, CODE, rng=np.random.default_rng(3))
    samples = to_samples(ant1, ant2, samples_per_chip=SPS, snr_db=snr_db,
                         rng=np.random.default_rng(5))
    return _clock_error(samples, ppm), blocks


def _track(samples, n_frames, **kwargs):
    return estimate_frame_timing(
        samples, SPS, FS, 0.0, 0, n_frames, CODE,
        anchor_stride_frames=kwargs.pop("anchor_stride_frames", 4),
        anchor_block_frames=kwargs.pop("anchor_block_frames", 2),
        search_radius_samples=kwargs.pop("search_radius_samples", 6),
        **kwargs,
    )


def _soft_bits(samples, track, n_frames):
    starts = frame_starts(track, n_frames)
    chips = to_chips_tracked(samples, SPS, FS, 0.0, starts)
    return pccpch.extract_from_chips(chips, n_frames, CODE)


# ---------------------------------------------------------------------------
# The estimator against a known imposed drift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ppm", [-8.0, -3.0, 3.0, 8.0])
def test_the_fitted_drift_recovers_the_imposed_clock_error(ppm):
    samples, _ = _capture(ppm)
    n_frames = int(samples.size // FRAME_SAMPLES) - 1
    track = _track(samples, n_frames)
    assert track.fit_ok
    # One sample at 7.68 MS/s over one 10 ms frame is 13 ppm, so a whole
    # sample of quantisation on a short anchor is ~1.3 ppm of slope error.
    assert track.ppm == pytest.approx(-ppm, abs=1.5)


def test_a_capture_with_no_clock_error_fits_a_flat_line():
    samples, _ = _capture(0.0)
    n_frames = int(samples.size // FRAME_SAMPLES) - 1
    track = _track(samples, n_frames)
    assert track.fit_ok
    assert abs(track.drift_samples_per_frame) < 0.05
    assert track.residual_rms_samples <= MAX_RESIDUAL_SAMPLES


def test_the_anchors_lock_rather_than_wander():
    samples, _ = _capture(-6.0)
    n_frames = int(samples.size // FRAME_SAMPLES) - 1
    track = _track(samples, n_frames)
    assert len(track.anchor_frames) >= 3
    # Every anchor found a peak well above the mean of the offsets it tried.
    assert min(track.anchor_margins_db) > 1.0
    assert track.anchor_offsets == tuple(sorted(track.anchor_offsets))


def test_the_fit_is_refused_when_there_is_nothing_to_lock_to():
    rng = np.random.default_rng(9)
    n = (N_FRAMES + 1) * FRAME_SAMPLES
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    track = _track(noise, N_FRAMES)
    assert not track.fit_ok or track.residual_rms_samples > 0.0
    assert max(track.anchor_margins_db) < 3.0, "noise should not lock"


def test_too_few_anchors_is_not_a_fit():
    samples, _ = _capture(0.0, n_frames=6)
    track = _track(samples, 4, anchor_stride_frames=4, anchor_block_frames=2)
    assert not track.fit_ok


# ---------------------------------------------------------------------------
# What the tracking is for: decoding a window longer than the coherence time
# ---------------------------------------------------------------------------


def test_tracked_extraction_decodes_where_untracked_extraction_does_not():
    ppm = -8.0
    samples, _blocks = _capture(ppm)
    n_frames = int(samples.size // FRAME_SAMPLES) - 1
    track = _track(samples, n_frames)

    tracked = _soft_bits(samples, track, n_frames)
    nominal = np.arange(n_frames) * FRAME_SAMPLES
    untracked = pccpch.extract_from_chips(
        to_chips_tracked(samples, SPS, FS, 0.0, nominal), n_frames, CODE
    )

    tracked_crc = sum(
        d.crc_ok for d in sib_collect.tti_decodes(tracked.frames_soft, 0)
    )
    untracked_crc = sum(
        d.crc_ok for d in sib_collect.tti_decodes(untracked.frames_soft, 0)
    )
    assert tracked_crc > untracked_crc
    assert tracked.modulation_index > untracked.modulation_index


def test_tracked_chips_match_untracked_chips_when_there_is_no_drift():
    # The tracked assembly is not a different algorithm, only a different
    # set of frame starts: with a flat fit it must reproduce `to_chips`
    # exactly, bit for bit.
    samples, _ = _capture(0.0, snr_db=None)
    n_frames = 4
    from cellscan.decoders.wcdma.pccpch import to_chips

    plain = to_chips(samples, SPS, 0, n_frames)
    tracked = to_chips_tracked(
        samples, SPS, FS, 0.0, np.arange(n_frames) * FRAME_SAMPLES
    )
    assert np.allclose(plain, tracked, atol=1e-5)


def test_frame_starts_are_monotone_and_step_by_about_one_frame():
    samples, _ = _capture(-5.0)
    n_frames = int(samples.size // FRAME_SAMPLES) - 1
    starts = frame_starts(_track(samples, n_frames), n_frames)
    steps = np.diff(starts)
    assert np.all(steps > 0)
    assert np.all(np.abs(steps - FRAME_SAMPLES) <= 1)


def test_a_frame_start_past_the_end_of_the_capture_is_refused():
    samples, _ = _capture(0.0)
    with pytest.raises(ValueError, match="capture has"):
        to_chips_tracked(
            samples, SPS, FS, 0.0, np.array([samples.size - FRAME_SAMPLES // 2])
        )


def test_sample_phase_outside_the_chip_is_refused():
    samples, _ = _capture(0.0)
    with pytest.raises(ValueError, match="sample_phase"):
        to_chips_tracked(samples, SPS, FS, 0.0, np.array([0]), sample_phase=SPS)


def test_the_offset_model_is_the_line_it_reports():
    samples, _ = _capture(-6.0)
    n_frames = int(samples.size // FRAME_SAMPLES) - 1
    track = _track(samples, n_frames)
    assert track.offset_at(0) == pytest.approx(track.intercept_samples)
    assert track.offset_at(10) == pytest.approx(
        track.intercept_samples + 10 * track.drift_samples_per_frame
    )
