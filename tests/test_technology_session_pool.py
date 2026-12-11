# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for tools/survey_dispatch_capture.py::TechnologySessionPool (M16
task 2). No hardware: subprocess.Popen is monkeypatched with the same fake
--stdin-session responder used in tests/test_persistent_runner.py.

The pool holds at most one session open at a time (2026-09-10 fix -- see
test_switching_technology_closes_the_previous_session_before_opening_the_next
for why: the OTA backend's receiver is single-owner, CLAUDE.md §4, and an earlier version of
this class kept one session per technology open simultaneously).
"""

from __future__ import annotations

import json
import subprocess

import pytest
from pathlib import Path

from cellscan.capture.base import CaptureRequest
from tools.survey_dispatch_capture import TechnologySessionPool

# These tests fake the private OTA stdin-session protocol.
pytestmark = pytest.mark.requires_ota_backend

WELL_FORMED_META = {
    "global": {
        "core:datatype": "cf32_le",
        "core:sample_rate": 1920000.0,
        "ota:actual_sample_rate_hz": 1920000.0,
        "ota:requested_sample_rate_hz": 1920000.0,
        "ota:actual_rate_verified": True,
        "ota:selected_decimation": "1 / 32",
        "ota:receiver_mode": "raw",
        "ota:sample_count": 100,
        "ota:requested_dwell_s": 0.25,
        "ota:capture_start_utc": "2026-09-03T18:00:00Z",
        "ota:capture_completion_utc": "2026-09-03T18:00:00Z",
        "ota:capture_elapsed_s": 0.25,
        "ota:requested_sample_count": 100,
        "ota:return_sample_count": 100,
        "ota:capture_timing_valid": True,
        "ota:capture_timing_rejection_reason": "",
    },
    "captures": [{"core:datetime": "2026-09-03T18:00:00Z", "core:frequency": 946400000.0}],
    "annotations": [{
        "ota:quality_passed": True, "ota:dropped_sample_count": 0, "ota:stream_unstable": False,
    }],
}


class _FakeStdin:
    def __init__(self, proc):
        self._proc = proc
        self.closed = False

    def write(self, data):
        if self.closed:
            raise OSError("stdin is closed")
        self._proc._handle_line(data.rstrip("\n"))

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _FakeStdout:
    def __init__(self):
        self._lines: list[str] = []

    def readline(self):
        return self._lines.pop(0) if self._lines else ""

    def _push(self, obj):
        self._lines.append(json.dumps(obj) + "\n")


class _FakePopen:
    def __init__(self, technology: str, output_root: Path):
        self.stdin = _FakeStdin(self)
        self.stdout = _FakeStdout()
        self.returncode = None
        self._technology = technology
        self._output_root = output_root

    def _handle_line(self, line):
        request = json.loads(line)
        base = self._output_root / "raw_iq" / self._technology / request["capture_id"]
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".sigmf-meta").write_text(json.dumps(WELL_FORMED_META))
        base.with_suffix(".sigmf-data").write_bytes(b"\x00" * 800)
        self.stdout._push({"capture_id": request["capture_id"], "status": "ok", "error": None})

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.returncode = -9


def _request(capture_id: str, technology: str, output_root: Path) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=946_400_000.0, bandwidth_hz=200_000.0, sample_rate_hz=1_920_000.0,
        duration_s=0.25, gain_db=55.0, band="unknown", antenna="unknown", environment="indoor",
        session_id="sess_test", location_id="survey", capture_id=capture_id,
        output_root=output_root, technology=technology,
    )


def test_consecutive_same_technology_captures_reuse_one_session(tmp_path, monkeypatch):
    popen_calls: list[str] = []

    def fake_popen(command, **kwargs):
        label = command[command.index("--label") + 1]
        popen_calls.append(label)
        return _FakePopen(label, tmp_path)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    pool = TechnologySessionPool(binary_path=Path("/fake/capture-tool"), session_id="sess_test",
                                  output_root=tmp_path)

    pool.capture(_request("cap_gsm_1", "gsm", tmp_path))
    pool.capture(_request("cap_gsm_2", "gsm", tmp_path))
    pool.capture(_request("cap_gsm_3", "gsm", tmp_path))
    pool.close_all()

    assert popen_calls == ["gsm"]


def test_switching_technology_closes_the_previous_session_before_opening_the_next(
    tmp_path, monkeypatch
):
    """Found 2026-09-10, hardware-reproduced: the OTA backend's receiver is a single-owner
    device (CLAUDE.md §4). Two concurrently-open `--stdin-session` processes
    against real hardware showed the one opened first captures normally
    throughout, while the one opened second gets `main/reflevel` write
    failures and every `captureBurst()` times out completely empty --
    exactly the `"receiver returned an incorrect sample count"` error a live
    `cellscan survey` hit for every WCDMA candidate in
    `SWEEP_TEST_A` (dispatched after another technology's session
    was already open). This test is the regression guard: interleaving
    technologies must never leave two sessions open at once, so gsm/lte/gsm
    opens three sessions, not two, and the first gsm session is fully closed
    before lte's is opened.
    """
    fakes: list[_FakePopen] = []
    popen_calls: list[str] = []

    def fake_popen(command, **kwargs):
        label = command[command.index("--label") + 1]
        popen_calls.append(label)
        fake = _FakePopen(label, tmp_path)
        fakes.append(fake)
        return fake

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    pool = TechnologySessionPool(binary_path=Path("/fake/capture-tool"), session_id="sess_test",
                                  output_root=tmp_path)

    pool.capture(_request("cap_gsm_1", "gsm", tmp_path))
    gsm_session = fakes[-1]
    assert gsm_session.stdin.closed is False

    pool.capture(_request("cap_lte_1", "lte", tmp_path))
    # The gsm session must already be closed by the time lte's opens --
    # never two sessions open at once against a single-owner device.
    assert gsm_session.stdin.closed is True
    lte_session = fakes[-1]
    assert lte_session.stdin.closed is False

    pool.capture(_request("cap_gsm_2", "gsm", tmp_path))
    assert lte_session.stdin.closed is True

    pool.close_all()
    assert popen_calls == ["gsm", "lte", "gsm"]
    assert all(f.stdin.closed is True for f in fakes)


def test_close_all_closes_the_open_session(tmp_path, monkeypatch):
    fakes: list[_FakePopen] = []

    def fake_popen(command, **kwargs):
        label = command[command.index("--label") + 1]
        fake = _FakePopen(label, tmp_path)
        fakes.append(fake)
        return fake

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    pool = TechnologySessionPool(binary_path=Path("/fake/capture-tool"), session_id="sess_test",
                                  output_root=tmp_path)
    pool.capture(_request("cap_gsm_1", "gsm", tmp_path))
    assert len(fakes) == 1
    assert fakes[0].stdin.closed is False

    pool.close_all()
    assert fakes[0].stdin.closed is True


def test_capture_result_correct_for_each_technology(tmp_path, monkeypatch):
    def fake_popen(command, **kwargs):
        label = command[command.index("--label") + 1]
        return _FakePopen(label, tmp_path)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    pool = TechnologySessionPool(binary_path=Path("/fake/capture-tool"), session_id="sess_test",
                                  output_root=tmp_path)
    result = pool.capture(_request("cap_wcdma_1", "wcdma", tmp_path))
    assert result.quality_passed is True
    assert result.meta_path == tmp_path / "raw_iq" / "wcdma" / "cap_wcdma_1.sigmf-meta"
    pool.close_all()
