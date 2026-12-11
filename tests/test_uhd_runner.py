# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for cellscan/capture/uhd_runner.py and UHD registry integration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from cellscan.capture import registry
from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.uhd_capabilities import CAPABILITIES as UHD_CAPS
from cellscan.capture.uhd_runner import UhdCaptureError, UhdCapturer


def _create_mock_sigmf(
    stem: Path,
    rate_hz: float,
    centre_hz: float,
    sample_count: int,
    dropped_samples: int = 0,
    stream_unstable: bool = False,
    quality_passed: bool = True,
    rate_verified: bool = True,
    receiver_mode: str = "uhd_rx",
    dwell_s: float = 1.0,
) -> None:
    data_path = stem.with_suffix(".sigmf-data")
    meta_path = stem.with_suffix(".sigmf-meta")
    data_path.parent.mkdir(parents=True, exist_ok=True)

    # 8 bytes per complex64
    data_path.write_bytes(b"\x00" * (sample_count * 8))

    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": rate_hz,
            "core:version": "0.0.2",
            "ota:capture_backend": "uhd",
            "ota:receiver_mode": receiver_mode,
            "ota:device_model": "USRP N210",
            "ota:sample_count": sample_count,
            "ota:requested_sample_rate_hz": rate_hz,
            "ota:actual_sample_rate_hz": rate_hz,
            "ota:actual_rate_verified": rate_verified,
            "ota:actual_rate_evidence": "test evidence",
            "ota:selected_decimation": "4",
            "ota:reference_level_readback_dbm": 0.0,
            "ota:reference_level_verified": True,
            "ota:requested_dwell_s": dwell_s,
            "ota:capture_start_utc": "2026-11-01T12:00:00.000000Z",
            "ota:capture_completion_utc": "2026-11-01T12:00:01.000000Z",
            "ota:capture_elapsed_s": 1.0,
            "ota:requested_sample_count": sample_count,
            "ota:capture_timing_valid": True,
        },
        "captures": [
            {
                "core:sample_start": 0,
                "core:frequency": centre_hz,
                "core:datetime": "2026-11-01T12:00:00.000000Z",
            }
        ],
        "annotations": [
            {
                "core:sample_start": 0,
                "core:sample_count": sample_count,
                "ota:quality_passed": quality_passed,
                "ota:clipping_ratio": 0.0,
                "ota:rms_dbfs": -30.0,
                "ota:peak_dbfs": -10.0,
                "ota:dropped_sample_count": dropped_samples,
                "ota:stream_unstable": stream_unstable,
            }
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2))


def _make_request(
    tmp_path: Path,
    technology: str = "lte",
    sample_rate_hz: float = 25_000_000.0,
    duration_s: float = 0.01,
    centre_freq_hz: float = 1_850_000_000.0,
    capture_id: str = "cap01",
) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=centre_freq_hz,
        bandwidth_hz=10_000_000.0,
        sample_rate_hz=sample_rate_hz,
        duration_s=duration_s,
        gain_db=20.0,
        band="3",
        antenna="RX2",
        environment="lab",
        session_id="sess01",
        location_id="loc01",
        capture_id=capture_id,
        output_root=tmp_path,
        technology=technology,
    )


def test_rate_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_commands: list[list[str]] = []

    def mock_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_commands.append(cmd)
        stem_idx = cmd.index("--output-stem") + 1
        stem = Path(cmd[stem_idx])
        rate_idx = cmd.index("--rate") + 1
        rate = float(cmd[rate_idx])
        duration_idx = cmd.index("--duration") + 1
        duration = float(cmd[duration_idx])
        sample_count = int(round(rate * duration))

        _create_mock_sigmf(stem, rate, 1.85e9, sample_count)
        res_json = stem.with_suffix(".result.json")
        res_json.write_text(json.dumps({"status": "success"}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", mock_run)

    capturer = UhdCapturer()

    # GSM -> 12.5 MS/s hardware rate
    req_gsm = _make_request(tmp_path, technology="gsm", sample_rate_hz=1_920_000.0, capture_id="gsm_test")
    capturer.capture(req_gsm)
    assert "--rate" in captured_commands[0]
    rate_val = captured_commands[0][captured_commands[0].index("--rate") + 1]
    assert rate_val == "12500000"

    # WCDMA -> 12.5 MS/s hardware rate
    req_wcdma = _make_request(tmp_path, technology="wcdma", sample_rate_hz=7_680_000.0, capture_id="wcdma_test")
    capturer.capture(req_wcdma)
    rate_val = captured_commands[1][captured_commands[1].index("--rate") + 1]
    assert rate_val == "12500000"

    # LTE -> 25 MS/s hardware rate
    req_lte = _make_request(tmp_path, technology="lte", sample_rate_hz=25_000_000.0, capture_id="lte_test")
    capturer.capture(req_lte)
    rate_val = captured_commands[2][captured_commands[2].index("--rate") + 1]
    assert rate_val == "25000000"


def test_rounding_of_the_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_commands: list[list[str]] = []

    def mock_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_commands.append(cmd)
        stem_idx = cmd.index("--output-stem") + 1
        stem = Path(cmd[stem_idx])
        rate_idx = cmd.index("--rate") + 1
        rate = float(cmd[rate_idx])
        duration_idx = cmd.index("--duration") + 1
        duration = float(cmd[duration_idx])
        sample_count = int(round(rate * duration))

        _create_mock_sigmf(stem, rate, 1.85e9, sample_count)
        res_json = stem.with_suffix(".result.json")
        res_json.write_text(json.dumps({"status": "success"}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", mock_run)

    capturer = UhdCapturer()

    # 15.36 MS/s from 25 MS/s -> ratio 384 / 625, down = 625.
    # If duration_s is 0.00001 s (10 microseconds):
    # min_hw_samples = ceil(0.00001 * 25e6) = 250 samples.
    # 250 is rounded up to next multiple of 625 -> 625 samples!
    # hw_duration_s = 625 / 25e6 = 0.000025 s.
    req = _make_request(tmp_path, technology="lte", sample_rate_hz=15_360_000.0, duration_s=0.00001, capture_id="round_test")
    capturer.capture(req)

    cmd = captured_commands[0]
    dur_idx = cmd.index("--duration") + 1
    hw_dur = float(cmd[dur_idx])
    assert abs(hw_dur - 0.000025) < 1e-9

    dwell_idx = cmd.index("--dwell-s") + 1
    dwell_val = float(cmd[dwell_idx])
    assert abs(dwell_val - 0.00001) < 1e-9


def test_gate_rejection_before_resampling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def mock_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        stem = Path(cmd[cmd.index("--output-stem") + 1])
        rate = float(cmd[cmd.index("--rate") + 1])
        # Generate capture with dropped samples
        _create_mock_sigmf(stem, rate, 1.85e9, 1000, dropped_samples=10, stream_unstable=True)
        stem.with_suffix(".result.json").write_text(json.dumps({"status": "success"}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", mock_run)

    mock_resample = MagicMock(side_effect=AssertionError("resample_recording should not have been called!"))
    monkeypatch.setattr("cellscan.capture.uhd_runner.resample_recording", mock_resample)

    capturer = UhdCapturer()
    req = _make_request(tmp_path, technology="lte", sample_rate_hz=15_360_000.0, capture_id="reject_test")

    with pytest.raises(CaptureRejected) as exc_info:
        capturer.capture(req)

    assert "hardware capture rejected" in str(exc_info.value)
    mock_resample.assert_not_called()


def test_nonzero_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def mock_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="USRP connection refused")

    monkeypatch.setattr(subprocess, "run", mock_run)

    capturer = UhdCapturer()
    req = _make_request(tmp_path, capture_id="fail_test")

    with pytest.raises(CaptureError) as exc_info:
        capturer.capture(req)

    assert "uhd_capture exited with status 1" in str(exc_info.value)


def test_registry_and_capabilities() -> None:
    # 1. Device capabilities
    caps = registry.device_capabilities("uhd")
    assert caps is UHD_CAPS
    assert caps.name == "uhd"
    assert caps.legal_sample_rates_hz == (25_000_000.0, 12_500_000.0)
    assert caps.tune_low_hz == 10_000_000
    assert caps.tune_high_hz == 6_000_000_000
    assert caps.required_receiver_mode == "uhd_rx"
    assert caps.is_recording is False
    assert caps.useful_bandwidth_fraction == 0.8
    assert caps.survey_sample_rate_hz == 25_000_000.0
    assert caps.gain_db() == 20.0

    # 2. Open capturer
    capturer = registry.open_capturer("uhd")
    assert isinstance(capturer, UhdCapturer)

    # 3. Session class is lazy and distinct from the one-shot path.
    from cellscan.capture.uhd_session import UhdSession
    assert registry._capturer_class("uhd", session=True) is UhdSession

    # 4. File session rejection preservation
    with pytest.raises(ValueError) as exc_file:
        registry.open_session("file")
    assert "capture backend 'file' has no session: survey from files is not supported" in str(exc_file.value)
