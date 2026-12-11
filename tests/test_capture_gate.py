# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/capture/gate.py decode_rejection_reason."""

from __future__ import annotations

from pathlib import Path

from cellscan.capture.base import CaptureResult
import pytest

from cellscan.capture.gate import decode_rejection_reason, rejection_reasons


def _make_capture_result(
    *,
    rate_verified: bool = True,
    quality_passed: bool = True,
    dropped_sample_count: int | None = 0,
    stream_unstable: bool | None = False,
    capture_backend: str = "ota",
    timing: bool = False,
) -> CaptureResult:
    """Build a CaptureResult directly for testing rejection reasons."""
    return CaptureResult(
        data_path=Path("/fake/capture.sigmf-data"),
        meta_path=Path("/fake/capture.sigmf-meta"),
        requested_rate_hz=1.92e6,
        actual_rate_hz=1.92e6,
        rate_verified=rate_verified,
        decimation="1 / 32",
        actual_centre_hz=800e6,
        sample_count=192000,
        quality_passed=quality_passed,
        dropped_sample_count=dropped_sample_count,
        stream_unstable=stream_unstable,
        reference_level_readback_dbm=-10.0,
        reference_level_verified=True,
        capture_backend=capture_backend,
        **(
            dict(
                requested_dwell_s=1.0, capture_start_utc="a", capture_completion_utc="b",
                capture_elapsed_s=1.0, requested_sample_count=192000, timing_valid=True,
            ) if timing else {}
        ),
    )


@pytest.mark.requires_ota_backend
def test_decode_rejection_reason_rate_unverified() -> None:
    result = _make_capture_result(rate_verified=False)
    assert decode_rejection_reason(result) == "ota:actual_rate_verified is false"


@pytest.mark.requires_ota_backend
def test_decode_rejection_reason_quality_failed() -> None:
    result = _make_capture_result(quality_passed=False)
    assert decode_rejection_reason(result) == "ota:quality_passed is false"


@pytest.mark.requires_ota_backend
def test_decode_rejection_reason_dropped_samples() -> None:
    result = _make_capture_result(dropped_sample_count=42)
    assert decode_rejection_reason(result) == "ota:dropped_sample_count is 42"


@pytest.mark.requires_ota_backend
def test_decode_rejection_reason_stream_unstable() -> None:
    result = _make_capture_result(stream_unstable=True)
    assert decode_rejection_reason(result) == "ota:stream_unstable is true"


@pytest.mark.requires_ota_backend
def test_decode_rejection_reason_order_when_several_fail() -> None:
    # 1. Rate verification fails first even if all subsequent checks also fail
    result_all_fail = _make_capture_result(
        rate_verified=False,
        quality_passed=False,
        dropped_sample_count=10,
        stream_unstable=True,
    )
    assert decode_rejection_reason(result_all_fail) == "ota:actual_rate_verified is false"

    # 2. Quality check takes precedence once rate is verified
    result_quality_fail = _make_capture_result(
        rate_verified=True,
        quality_passed=False,
        dropped_sample_count=10,
        stream_unstable=True,
    )
    assert decode_rejection_reason(result_quality_fail) == "ota:quality_passed is false"

    # 3. Dropped sample count takes precedence over stream instability
    result_dropped_fail = _make_capture_result(
        rate_verified=True,
        quality_passed=True,
        dropped_sample_count=10,
        stream_unstable=True,
    )
    assert decode_rejection_reason(result_dropped_fail) == "ota:dropped_sample_count is 10"


@pytest.mark.requires_ota_backend
def test_decode_rejection_reason_passing_result() -> None:
    result = _make_capture_result()
    assert decode_rejection_reason(result) is None


# --- backend-aware gate (phase 2) -------------------------------------------


@pytest.mark.requires_ota_backend
def test_ota_unknown_drops_rejected_by_both_functions() -> None:
    result = _make_capture_result(dropped_sample_count=None, timing=True)
    assert "ota:dropped_sample_count is unknown" in rejection_reasons(result, "raw")
    assert decode_rejection_reason(result) == "ota:dropped_sample_count is unknown"


@pytest.mark.requires_ota_backend
def test_ota_unknown_stream_rejected_by_both_functions() -> None:
    result = _make_capture_result(stream_unstable=None, timing=True)
    assert "ota:stream_unstable is unknown" in rejection_reasons(result, "raw")
    assert decode_rejection_reason(result) == "ota:stream_unstable is unknown"


def test_file_unknown_counters_pass_both_functions() -> None:
    result = _make_capture_result(
        dropped_sample_count=None, stream_unstable=None, capture_backend="file"
    )
    assert rejection_reasons(result, "anything") == []
    assert decode_rejection_reason(result) is None


@pytest.mark.parametrize("kwargs", [
    {"dropped_sample_count": 3},
    {"rate_verified": False},
    {"quality_passed": False},
    {"stream_unstable": True},
])
def test_file_hard_failures_rejected(kwargs) -> None:
    result = _make_capture_result(capture_backend="file", **kwargs)
    assert rejection_reasons(result, "anything")
    assert decode_rejection_reason(result) is not None


def test_file_needs_no_timing_and_no_receiver_mode() -> None:
    result = _make_capture_result(capture_backend="file")
    assert rejection_reasons(result, "not-raw") == []


@pytest.mark.requires_ota_backend
def test_ota_reason_text_and_order_unchanged() -> None:
    result = _make_capture_result(
        rate_verified=False, quality_passed=False, dropped_sample_count=7,
        stream_unstable=True,
    )
    assert rejection_reasons(result, "iq") == [
        "ota:actual_rate_verified is false",
        "ota:receiver_mode is 'iq', not 'raw'",
        "ota:quality_passed is false",
        "ota:dropped_sample_count is 7",
        "ota:stream_unstable is true",
        "capture timing metadata is missing",
    ]


@pytest.mark.requires_ota_backend
def test_ota_raw_still_required_and_clean_passes() -> None:
    result = _make_capture_result(timing=True)
    assert rejection_reasons(result, "raw") == []
    assert rejection_reasons(result, "iq") == ["ota:receiver_mode is 'iq', not 'raw'"]


def test_unknown_backend_is_a_rejection_not_a_crash() -> None:
    result = _make_capture_result(capture_backend="nonexistent")
    assert len(rejection_reasons(result, "raw")) == 1
    assert "nonexistent" in rejection_reasons(result, "raw")[0]
    assert "nonexistent" in (decode_rejection_reason(result) or "")


@pytest.mark.requires_ota_backend
def test_env_backend_does_not_relax_ota_result(monkeypatch) -> None:
    monkeypatch.setenv("CELLSCAN_CAPTURE_BACKEND", "file")
    result = _make_capture_result(dropped_sample_count=None, stream_unstable=None)
    assert "ota:dropped_sample_count is unknown" in rejection_reasons(result, "raw")
    assert "capture timing metadata is missing" in rejection_reasons(result, "raw")
    assert decode_rejection_reason(result) == "ota:dropped_sample_count is unknown"
