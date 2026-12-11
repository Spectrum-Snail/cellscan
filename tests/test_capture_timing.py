# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from cellscan.capture.timing import CaptureTiming, MIN_ELAPSED_FRACTION, timing_rejection_reason


def test_known_stale_capture_is_rejected():
    reason = timing_rejection_reason(CaptureTiming(0.25, 0.017, 960_000, 960_000))
    assert reason is not None
    assert "too quickly" in reason


def test_clean_capture_with_observed_overhead_is_accepted():
    assert timing_rejection_reason(CaptureTiming(0.25, 0.286, 960_000, 960_000)) is None


def test_boundary_is_accepted():
    dwell = 0.25
    assert timing_rejection_reason(
        CaptureTiming(dwell, MIN_ELAPSED_FRACTION * dwell, 1, 1)
    ) is None


def test_sample_count_is_not_a_timing_failure():
    assert timing_rejection_reason(CaptureTiming(1.0, 1.0, 10, 9)) is None
