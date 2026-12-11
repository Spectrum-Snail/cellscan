# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for tools/survey_sweep.py's gain-backoff capture (M16 task 3,
docs/CAPTURE_INTERFACE.md §13).

No hardware: a fake `Capturer` writes the `.sigmf-meta`/`.sigmf-data` a real
capture would have and returns a matching `CaptureResult` (or raises
`CaptureRejected`, matching `cellscan.capture.ota_runner`'s own contract),
exactly the shape `tools/survey_sweep.py::_run` expects from any `Capturer`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cellscan.capture.base import CaptureRequest, CaptureResult
from tools.survey_sweep import (
    DWELL_S,
    GAIN_BACKOFF_LADDER_DB,
    SURVEY_LABEL,
    capture_with_gain_backoff,
)
from cellscan.survey.band_plan import Tile


# The scripted capturer models OTA metadata and its gain-backoff ladder.
pytestmark = pytest.mark.requires_ota_backend


def _tile(index: int = 0, centre_hz: int = 946_400_000) -> Tile:
    return Tile(index=index, centre_hz=centre_hz, passband_hz=49_200_000.0,
                segment_low_hz=centre_hz - 30_000_000, segment_high_hz=centre_hz + 30_000_000)


def _write_meta(output_root: Path, capture_id: str, *, clipping_ratio: float,
                 quality_passed: bool, reference_level_verified: bool = True) -> tuple[Path, Path]:
    base = output_root / "raw_iq" / SURVEY_LABEL / capture_id
    base.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 61_440_000.0,
            "ota:actual_sample_rate_hz": 61_440_000.0,
            "ota:requested_sample_rate_hz": 61_440_000.0,
            "ota:actual_rate_verified": True,
            "ota:selected_decimation": "Full",
            "ota:receiver_mode": "raw",
            "ota:sample_count": 100,
            "ota:reference_level_readback_dbm": -55.0,
            "ota:reference_level_verified": reference_level_verified,
        },
        "captures": [{"core:datetime": "2026-09-03T18:00:00Z", "core:frequency": 946_400_000.0}],
        "annotations": [{
            "ota:quality_passed": quality_passed,
            "ota:dropped_sample_count": 0,
            "ota:stream_unstable": False,
            "ota:clipping_ratio": clipping_ratio,
            "ota:rms_dbfs": -60.0,
            "ota:peak_dbfs": -50.0,
        }],
    }
    meta_path = base.with_suffix(".sigmf-meta")
    data_path = base.with_suffix(".sigmf-data")
    meta_path.write_text(json.dumps(meta))
    data_path.write_bytes(b"\x00" * 800)
    return data_path, meta_path


def _capture_result(data_path: Path, meta_path: Path, *, quality_passed: bool) -> CaptureResult:
    return CaptureResult(
        data_path=data_path, meta_path=meta_path,
        requested_rate_hz=61_440_000.0, actual_rate_hz=61_440_000.0, rate_verified=True,
        decimation="Full", actual_centre_hz=946_400_000.0, sample_count=100,
        quality_passed=quality_passed, dropped_sample_count=0, stream_unstable=False,
        reference_level_readback_dbm=-55.0, reference_level_verified=True,
    )


class _ScriptedCapturer:
    """Returns clipping_ratio/quality_passed by (attempt index) or (gain_db),
    whichever the test supplies, writing real files each time."""

    def __init__(self, output_root: Path, clip_by_index: list[float], quality_by_index: list[bool] | None = None):
        self.output_root = output_root
        self.clip_by_index = clip_by_index
        self.quality_by_index = quality_by_index or [c == 0.0 for c in clip_by_index]
        self.calls: list[CaptureRequest] = []

    def capture(self, request: CaptureRequest) -> CaptureResult:
        i = len(self.calls)
        self.calls.append(request)
        clip = self.clip_by_index[i]
        passed = self.quality_by_index[i]
        data_path, meta_path = _write_meta(
            self.output_root, request.capture_id, clipping_ratio=clip, quality_passed=passed
        )
        result = _capture_result(data_path, meta_path, quality_passed=passed)
        if not passed:
            from cellscan.capture.ota_runner import CaptureRejected

            raise CaptureRejected(f"{meta_path}: capture rejected -- ota:quality_passed is false", result)
        return result


def test_ceiling_attempt_clean_keeps_it_no_further_captures(tmp_path):
    capturer = _ScriptedCapturer(tmp_path, clip_by_index=[0.0])
    data_path, meta_path, rejection, gain, records, peak_bytes = capture_with_gain_backoff(
        capturer, _tile(), tmp_path, "SWEEP_TEST"
    )
    assert gain == GAIN_BACKOFF_LADDER_DB[0]
    assert len(capturer.calls) == 1
    assert rejection is None
    assert len(records) == 1
    assert data_path.exists()  # the kept attempt's IQ is NOT deleted by capture_with_gain_backoff


def test_ceiling_clips_backs_off_one_rung(tmp_path):
    capturer = _ScriptedCapturer(tmp_path, clip_by_index=[0.01, 0.0])
    data_path, meta_path, rejection, gain, records, peak_bytes = capture_with_gain_backoff(
        capturer, _tile(), tmp_path, "SWEEP_TEST"
    )
    assert gain == GAIN_BACKOFF_LADDER_DB[1]
    assert len(capturer.calls) == 2
    assert len(records) == 2
    # the clipped first attempt's IQ was deleted before trying the next rung
    assert not (tmp_path / "raw_iq" / SURVEY_LABEL / capturer.calls[0].capture_id).with_suffix(".sigmf-data").exists()
    assert data_path.exists()


def test_ladder_exhausted_keeps_last_attempt_as_quality_rejection(tmp_path):
    capturer = _ScriptedCapturer(tmp_path, clip_by_index=[0.01, 0.01, 0.01], quality_by_index=[True, True, True])
    data_path, meta_path, rejection, gain, records, peak_bytes = capture_with_gain_backoff(
        capturer, _tile(), tmp_path, "SWEEP_TEST"
    )
    assert gain == GAIN_BACKOFF_LADDER_DB[-1]
    assert len(capturer.calls) == len(GAIN_BACKOFF_LADDER_DB)
    assert data_path.exists()  # last attempt is always kept, clipped or not


def test_first_capture_id_has_no_backoff_suffix_later_ones_do(tmp_path):
    capturer = _ScriptedCapturer(tmp_path, clip_by_index=[0.01, 0.0])
    capture_with_gain_backoff(capturer, _tile(index=7), tmp_path, "SWEEP_TEST")
    assert capturer.calls[0].capture_id == "SWEEP_TEST_t007"
    assert capturer.calls[1].capture_id == f"SWEEP_TEST_t007_backoff_g{int(GAIN_BACKOFF_LADDER_DB[1])}"


def test_every_attempt_uses_the_real_dwell_not_a_short_probe(tmp_path):
    capturer = _ScriptedCapturer(tmp_path, clip_by_index=[0.01, 0.0])
    capture_with_gain_backoff(capturer, _tile(), tmp_path, "SWEEP_TEST")
    assert all(req.duration_s == DWELL_S for req in capturer.calls)


def test_quality_gate_rejection_on_a_clean_capture_still_returned_not_raised(tmp_path):
    """A capture can be quality-gate-rejected (e.g. dropped samples) despite
    clipping_ratio == 0 -- capture_with_gain_backoff's own decision is about
    clipping specifically, and CaptureRejected still bubbles the meta/data
    paths back through _run rather than raising past this function."""
    capturer = _ScriptedCapturer(tmp_path, clip_by_index=[0.0], quality_by_index=[False])
    data_path, meta_path, rejection, gain, records, peak_bytes = capture_with_gain_backoff(
        capturer, _tile(), tmp_path, "SWEEP_TEST"
    )
    assert rejection is not None
    assert gain == GAIN_BACKOFF_LADDER_DB[0]
    assert data_path.exists()
