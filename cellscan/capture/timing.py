# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capture-integrity timing checks.

The OTA capture path is a real-time stream.  A completed capture whose wall
clock duration is a small fraction of its requested dwell is therefore not a
fast successful acquisition: it is evidence that samples came from a queue
which was already populated before the requested tune.

The lower bound allows scheduling overhead while rejecting implausibly
short captures that may have drained queued samples.
"""

from __future__ import annotations

from dataclasses import dataclass

# Evidence-based bound; see module docstring and docs/CAPTURE_INTERFACE.md §17.
MIN_ELAPSED_FRACTION = 0.75


@dataclass(frozen=True)
class CaptureTiming:
    requested_dwell_s: float
    elapsed_s: float
    requested_sample_count: int
    returned_sample_count: int


def timing_rejection_reason(timing: CaptureTiming) -> str | None:
    """Return a diagnostic reason, or ``None`` when timing is plausible.

    Sample-count mismatch is deliberately not folded into this check: it is a
    separate stream/data-integrity failure and already has its own gate.
    """
    if timing.requested_dwell_s <= 0.0:
        return "capture timing has a non-positive requested dwell"
    if timing.elapsed_s < 0.0:
        return "capture timing has a negative elapsed duration"
    minimum_elapsed_s = MIN_ELAPSED_FRACTION * timing.requested_dwell_s
    if timing.elapsed_s < minimum_elapsed_s:
        return (
            "capture completed too quickly: elapsed {:.6f}s < {:.0%} of "
            "requested dwell {:.6f}s".format(
                timing.elapsed_s, MIN_ELAPSED_FRACTION, timing.requested_dwell_s
            )
        )
    return None

