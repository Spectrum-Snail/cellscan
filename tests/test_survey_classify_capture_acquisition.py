# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage C's persistent real-dwell gain-backoff acquisition."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

from cellscan.capture.base import CaptureRequest, CaptureResult
import pytest
from cellscan.survey.targeted import TargetedCapture
import tools.survey_classify_capture as stage_c
from tools.survey_classify_capture import DWELL_S, manifest_is_complete, take_capture


def _target(index: int = 0, rate: float = 1_920_000.0) -> TargetedCapture:
    return TargetedCapture(index=index, block_low_hz=945_000_000.0,
                           block_high_hz=947_000_000.0, tune_hz=947_000_000.0,
                           sample_rate_hz=rate, passband_hz=1_536_000.0)


class _Capturer:
    def __init__(self, root: Path, clips: list[float], passed: list[bool] | None = None) -> None:
        self.root, self.clips = root, clips
        self.passed = passed or [True] * len(clips)
        self.calls: list[CaptureRequest] = []

    def capture(self, request: CaptureRequest) -> CaptureResult:
        i = len(self.calls)
        self.calls.append(request)
        base = self.root / "raw_iq" / "ambiguous" / request.capture_id
        base.parent.mkdir(parents=True, exist_ok=True)
        data, meta = base.with_suffix(".sigmf-data"), base.with_suffix(".sigmf-meta")
        data.write_bytes(b"iq")
        meta.write_text(json.dumps({"global": {"ota:reference_level_verified": True,
                                                   "ota:reference_level_readback_dbm": -request.gain_db},
                                    "annotations": [{"ota:clipping_ratio": self.clips[i],
                                                     "ota:quality_passed": self.passed[i],
                                                     "ota:dropped_sample_count": 0}]}))
        result = CaptureResult(data, meta, request.sample_rate_hz, request.sample_rate_hz,
                               True, "1 / 32", request.centre_freq_hz, 1, self.passed[i],
                               0, False, -request.gain_db, True)
        if not self.passed[i]:
            from cellscan.capture.ota_runner import CaptureRejected

            raise CaptureRejected("quality rejected", result)
        return result


@pytest.mark.requires_ota_backend
def test_clean_real_dwell_is_retained_without_second_capture(tmp_path):
    capturer = _Capturer(tmp_path, [0.0])
    outcome = take_capture(capturer, _target(), tmp_path, "S", "block")
    assert len(capturer.calls) == 1
    assert capturer.calls[0].duration_s == DWELL_S
    assert outcome.data_path and Path(outcome.data_path).exists()
    assert outcome.gain_db == 55.0


@pytest.mark.requires_ota_backend
def test_clipped_attempt_is_deleted_before_backoff_and_final_iq_survives(tmp_path):
    capturer = _Capturer(tmp_path, [0.2, 0.1, 0.0])
    outcome = take_capture(capturer, _target(), tmp_path, "S", "block")
    assert [call.gain_db for call in capturer.calls] == [55.0, 45.0, 30.0]
    assert all(call.duration_s == DWELL_S for call in capturer.calls)
    assert not (tmp_path / "raw_iq" / "ambiguous" / "S_b000.sigmf-data").exists()
    assert not (tmp_path / "raw_iq" / "ambiguous" / "S_b000_backoff_g45.sigmf-data").exists()
    assert outcome.data_path and Path(outcome.data_path).exists()
    assert outcome.capture_id.endswith("backoff_g30")
    assert len(outcome.gain_probe) == 3


@pytest.mark.requires_ota_backend
def test_clean_quality_rejection_is_a_recorded_retained_outcome(tmp_path):
    capturer = _Capturer(tmp_path, [0.0], [False])
    outcome = take_capture(capturer, _target(), tmp_path, "S", "block")
    assert outcome.quality_passed is False
    assert outcome.rejection_reason == "quality rejected"
    assert outcome.data_path and Path(outcome.data_path).exists()


def test_partial_manifest_is_not_complete(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"completion_status": "in_progress", "captures": []}))
    assert not manifest_is_complete(path)
    path.write_text(json.dumps({"completion_status": "completed", "captures": []}))
    assert manifest_is_complete(path)


def test_main_uses_one_persistent_process_and_marks_manifest_complete(tmp_path, monkeypatch):
    plan = [(_target(0, 1_920_000.0), "block"), (_target(1, 30_720_000.0), "block")]
    sessions = []

    class FakePersistent:
        def __init__(self, **kwargs):
            self.worker = _Capturer(kwargs["output_root"], [0.0, 0.0])
            self.closed = False
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def capture(self, request):
            return self.worker.capture(request)

    monkeypatch.setattr(stage_c, "build_plan", lambda _masks, _control=None: (plan, []))
    monkeypatch.setattr(stage_c, "open_session", FakePersistent)
    assert stage_c.main(["--output-dir", str(tmp_path), "--session-id", "S"]) == 0
    assert len(sessions) == 1 and sessions[0].closed
    assert [c.sample_rate_hz for c in sessions[0].worker.calls] == [1_920_000.0, 30_720_000.0]
    assert manifest_is_complete(tmp_path / "manifest.json")


@pytest.mark.requires_ota_backend
def test_dead_persistent_process_closes_and_leaves_in_progress_manifest(tmp_path, monkeypatch):
    sessions = []

    class DeadPersistent:
        def __init__(self, **kwargs):
            self.closed = False
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def capture(self, request):
            from cellscan.capture.ota_runner import OtaCaptureError

            raise OtaCaptureError("persistent session already exited (code 1)")

    monkeypatch.setattr(stage_c, "build_plan", lambda _masks, _control=None: ([(_target(), "block")], []))
    monkeypatch.setattr(stage_c, "open_session", DeadPersistent)
    assert stage_c.main(["--output-dir", str(tmp_path), "--session-id", "S"]) == 2
    assert len(sessions) == 1 and sessions[0].closed
    assert not manifest_is_complete(tmp_path / "manifest.json")


def test_build_plan_adds_only_an_explicit_empty_control(tmp_path, monkeypatch):
    from cellscan.survey.targeted import plan_capture

    # Supply a synthetic rate profile so the planner runs without hardware.
    monkeypatch.setattr(stage_c, "plan_capture", partial(
        plan_capture, ladder_hz=(20e6,), hardware_passband_hz=None,
    ))
    (tmp_path / "blocks.jsonl").write_text("", encoding="utf-8")
    plan, skipped = stage_c.build_plan(tmp_path)
    assert plan == []
    assert skipped == []

    control_hz = 915e6
    plan, skipped = stage_c.build_plan(tmp_path, empty_control_hz=control_hz)
    assert skipped == []
    assert len(plan) == 1
    capture, role = plan[0]
    assert role == "control_empty"
    assert capture.index == 0
    assert capture.block_low_hz == control_hz - stage_c.CONTROL_BLOCK_HZ / 2
    assert capture.block_high_hz == control_hz + stage_c.CONTROL_BLOCK_HZ / 2
