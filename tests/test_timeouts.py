# SPDX-License-Identifier: AGPL-3.0-or-later
"""M35 phase 2 (D85): CELLSCAN_TIMEOUT_SCALE reaches every decoder/helper
subprocess timeout, and is numerically the identity at the default."""

from __future__ import annotations

import logging
import queue
import subprocess
from pathlib import Path

import pytest

import numpy.testing  # noqa: F401  -- import before subprocess.run is patched

from cellscan import timeouts


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(timeouts.ENV_TIMEOUT_SCALE, raising=False)
    timeouts._warned_values.clear()


def test_default_is_identity():
    assert timeouts.timeout_scale() == 1.0
    assert timeouts.scaled(120.0) == 120.0


def test_scale_applies(monkeypatch):
    monkeypatch.setenv(timeouts.ENV_TIMEOUT_SCALE, "2.5")
    assert timeouts.scaled(60.0) == 150.0


@pytest.mark.parametrize("bad", ["0.5", "abc", "nan", "inf", "-1", "0"])
def test_invalid_falls_back_to_one_with_single_warning(monkeypatch, caplog, bad):
    monkeypatch.setenv(timeouts.ENV_TIMEOUT_SCALE, bad)
    with caplog.at_level(logging.WARNING):
        assert timeouts.scaled(10.0) == 10.0
        assert timeouts.scaled(10.0) == 10.0
    assert caplog.text.count("using 1.0") == 1


class _Recorder:
    """Stands in for subprocess.run; records `timeout` and times out."""

    def __init__(self):
        self.timeouts: list[float] = []

    def __call__(self, cmd, *args, timeout=None, **kwargs):
        self.timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd, timeout)


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "x.cf32"
    path.write_bytes(b"\0" * 64)
    return path


def _grgsm(tmp_path):
    from cellscan.decoders.gsm import grgsm_runner as m
    with pytest.raises(m.GrgsmDecodeError):
        m.run_grgsm_decode(_file(tmp_path), 9e8, 1e6, binary="/bin/true")
    return m, m.DEFAULT_TIMEOUT_S, m


def _ssb(tmp_path):
    from cellscan.decoders.nr import ssb_file_test_runner as m
    with pytest.raises(m.SsbFileTestError):
        m.run_ssb_file_test(_file(tmp_path), sample_rate_hz=15.36e6, centre_freq_hz=2.6e9,
                            ssb_freq_hz=2.6e9, nof_samples=8, binary=Path("/bin/true"))
    return m, m.DEFAULT_TIMEOUT_S, m


def _native(tmp_path):
    from cellscan.decoders.nr import native_windows as m
    path = tmp_path / "n.cf32"
    path.write_bytes(b"\0" * 8 * 15_360_000)
    with pytest.raises(m.NativeWindowsError):
        m.run_native_windowed(path, sample_rate_hz=15.36e6, centre_freq_hz=2.6e9,
                              ssb_freq_hz=2.6e9, binary=Path("/bin/true"))
    return m, None, m


def _sib1_file(tmp_path):
    from cellscan.decoders.nr import sib1_file_runner as m
    m.run_sib1_file(_file(tmp_path), sample_rate_hz=15.36e6, capture_centre_hz=2.6e9,
                    ssb_freq_hz=2.6e9, ssb_scs_khz=30, pattern="C", duplex="tdd",
                    binary=Path("/bin/true"))
    return m, m.DEFAULT_TOOL_TIMEOUT_S, m


def _sib1_asn1(tmp_path):
    from cellscan.decoders.nr import sib1_file_runner as m
    m.run_sib1_asn1("00", binary=Path("/bin/true"))
    return m, m.DEFAULT_ASN1_TIMEOUT_S, m


def _cellsearch(tmp_path):
    from cellscan.survey import lte_cellsearch as m
    with pytest.raises(m.HelperError):
        m.run_helper(_file(tmp_path), binary=Path("/bin/true"))
    return m, m.HELPER_TIMEOUT_S, m


def _sib1_tool(tmp_path):
    from cellscan.decoders.lte import sib1_tool as m
    m._run_tool_process(["true"], tmp_path, m.DEFAULT_TIMEOUT_S)
    return m, m.DEFAULT_TIMEOUT_S, m


def _sib1_warmup(tmp_path):
    from cellscan.decoders.lte import sib1_tool as m
    m._run_tool_process(["true"], tmp_path, m.WARMUP_TIMEOUT_S)
    return m, m.WARMUP_TIMEOUT_S, m


SUBPROCESS_SITES = [
    (_grgsm, 120.0), (_ssb, 120.0), (_sib1_file, 120.0), (_sib1_asn1, 30.0),
    (_cellsearch, 30.0), (_sib1_tool, 60.0), (_sib1_warmup, 120.0), (_native, None),
]


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("site,expected", SUBPROCESS_SITES, ids=lambda v: getattr(v, "__name__", str(v)))
def test_subprocess_timeout_sites(monkeypatch, tmp_path, site, expected, scale):
    recorder = _Recorder()
    monkeypatch.setattr(subprocess, "run", recorder)
    if scale != 1.0:
        monkeypatch.setenv(timeouts.ENV_TIMEOUT_SCALE, str(scale))
    module, default, _ = site(tmp_path)
    assert default == expected or expected is None
    assert len(recorder.timeouts) >= 1
    got = recorder.timeouts[0]
    if expected is None:  # native: base 120 s + 10 s per window
        from cellscan.decoders.nr.native_windows import NATIVE_PER_WINDOW_TIMEOUT_S
        windows = round((got / scale - 120.0) / NATIVE_PER_WINDOW_TIMEOUT_S)
        assert windows >= 1
        assert got == pytest.approx((120.0 + NATIVE_PER_WINDOW_TIMEOUT_S * windows) * scale)
    else:
        assert got == pytest.approx(expected * scale)


class _FakeQueue:
    seen: list[float] = []

    def __init__(self):
        pass

    def put(self, item):
        pass

    def get(self, timeout=None):
        _FakeQueue.seen.append(timeout)
        raise queue.Empty


class _FakeProc:
    class stdout:  # noqa: N801
        @staticmethod
        def readline():
            return ""


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_srsue_deadline_scaled(monkeypatch, scale):
    from cellscan.decoders.lte import srsue_runner as m
    _FakeQueue.seen = []
    monkeypatch.setattr(m.queue, "Queue", _FakeQueue)
    monkeypatch.setattr(m.time, "monotonic", lambda: 0.0)
    if scale != 1.0:
        monkeypatch.setenv(timeouts.ENV_TIMEOUT_SCALE, str(scale))
    text, reason = m._stream_until_decoded(_FakeProc(), m.DEFAULT_TIMEOUT_S, ["x"])
    assert reason == m.STOP_REASON_TIMEOUT
    assert m.DEFAULT_TIMEOUT_S == 120.0
    assert _FakeQueue.seen == [pytest.approx(120.0 * scale)]


def test_retry_timeout_is_absolute_then_scaled(monkeypatch):
    from cellscan.decoders.lte import plugin, srsue_runner as m
    _FakeQueue.seen = []
    monkeypatch.setattr(m.queue, "Queue", _FakeQueue)
    monkeypatch.setattr(m.time, "monotonic", lambda: 0.0)
    monkeypatch.setenv(timeouts.ENV_TIMEOUT_SCALE, "2")
    m._stream_until_decoded(_FakeProc(), 45.0, ["x"])  # an operator's --lte-srsue-retry-timeout-s 45
    assert plugin.DEFAULT_RETRY_TIMEOUT_S == 60.0
    assert _FakeQueue.seen == [pytest.approx(90.0)]


def test_unscaled_constants_unchanged():
    from cellscan.decoders.lte import sib1_tool
    from cellscan.survey import lte_localize
    assert sib1_tool.DEFAULT_TIMEOUT_S == 60.0 and sib1_tool.WARMUP_TIMEOUT_S == 120.0
    assert lte_localize.MEMBER_TIMEOUT_S == 15.0


def test_set_scale_for_process_tree(monkeypatch):
    monkeypatch.delenv(timeouts.ENV_TIMEOUT_SCALE, raising=False)
    timeouts.set_scale_for_process_tree(3.0)
    try:
        assert timeouts.scaled(10.0) == 30.0
    finally:
        import os
        os.environ.pop(timeouts.ENV_TIMEOUT_SCALE, None)
