# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared capture acceptance gate for live and one-shot captures.

Rules are resolved from the capabilities of the backend that produced the
recording (``result.capture_backend``), never from the process's configured
backend, so an environment variable cannot relax the gate for a OTA capture.
"""

from __future__ import annotations

from cellscan.capture.base import CaptureResult
from cellscan.capture.capabilities import DeviceCapabilities
from cellscan.capture.registry import device_capabilities
from cellscan.capture.timing import CaptureTiming, timing_rejection_reason


def _capabilities_or_reason(result: CaptureResult) -> tuple[DeviceCapabilities | None, str | None]:
    try:
        return device_capabilities(result.capture_backend), None
    except ValueError:
        return None, (
            f"ota:capture_backend {result.capture_backend!r} is not a known capture backend"
        )


def _unknown_counter_reasons(
    result: CaptureResult, caps: DeviceCapabilities
) -> list[str]:
    """Reasons for drop/stream fields: non-zero always rejects; None (unknown)
    passes only for a recording backend and fails closed on every live one."""
    reasons: list[str] = []
    if result.dropped_sample_count is None:
        if not caps.is_recording:
            reasons.append("ota:dropped_sample_count is unknown")
    elif result.dropped_sample_count:
        reasons.append(f"ota:dropped_sample_count is {result.dropped_sample_count}")
    if result.stream_unstable is None:
        if not caps.is_recording:
            reasons.append("ota:stream_unstable is unknown")
    elif result.stream_unstable:
        reasons.append("ota:stream_unstable is true")
    return reasons


def rejection_reasons(result: CaptureResult, receiver_mode: str) -> list[str]:
    """docs/ARCHITECTURE.md §3's independent duty ("never trust one layer's
    assertion"), shared by one-shot captures, persistent sessions, and the
    live GUI so each applies exactly the same gate.
    """
    caps, unknown = _capabilities_or_reason(result)
    if caps is None:
        return [unknown] if unknown else []
    reasons = []
    if not result.rate_verified:
        reasons.append("ota:actual_rate_verified is false")
    required = caps.required_receiver_mode
    if required is not None and receiver_mode != required:
        reasons.append(f"ota:receiver_mode is {receiver_mode!r}, not {required!r}")
    if not result.quality_passed:
        reasons.append("ota:quality_passed is false")
    # Drop count then stream flag, in the original order.
    reasons.extend(_unknown_counter_reasons(result, caps))
    if caps.is_recording:
        return reasons
    if (
        result.capture_elapsed_s is None
        or result.requested_dwell_s is None
        or result.capture_start_utc is None
        or result.capture_completion_utc is None
        or result.requested_sample_count is None
        or result.timing_valid is None
    ):
        reasons.append("capture timing metadata is missing")
    else:
        timing_reason = timing_rejection_reason(CaptureTiming(
            requested_dwell_s=result.requested_dwell_s,
            elapsed_s=result.capture_elapsed_s,
            requested_sample_count=result.requested_sample_count or result.sample_count,
            returned_sample_count=result.sample_count,
        ))
        if timing_reason is not None:
            reasons.append(f"capture_timing: {timing_reason}")
        if not result.timing_valid:
            reasons.append(
                "capture_timing: the OTA capture tool marked the timing invalid"
                + (f" ({result.timing_rejection_reason})" if result.timing_rejection_reason else "")
            )
    return reasons


def decode_rejection_reason(result: CaptureResult) -> str | None:
    """Return the first failing capture gate reason, or None if valid.

    Deliberately checks only the SigMF capture integrity flags
    (rate verification, quality, dropped samples, stream stability),
    omitting receiver mode and capture timing checks.
    """
    caps, unknown = _capabilities_or_reason(result)
    if caps is None:
        return unknown
    if not result.rate_verified:
        return "ota:actual_rate_verified is false"
    if not result.quality_passed:
        return "ota:quality_passed is false"
    counters = _unknown_counter_reasons(result, caps)
    return counters[0] if counters else None
