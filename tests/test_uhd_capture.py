# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for tools/uhd_capture.py using a mock UHD module."""

from __future__ import annotations

import argparse
import enum
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from cellscan.capture.sigmf import read_capture_result
from tools.uhd_capture import run_capture


class _MockStreamMode(enum.Enum):
    start_cont = 1
    stop_cont = 2


class _MockRXMetadataErrorCode(enum.Enum):
    none = 0
    timeout = 1
    overflow = 2


class _MockTimeSpec:
    def __init__(self, sec: float = 0.0) -> None:
        self.sec = float(sec)

    def to_ticks(self, rate: float) -> int:
        return int(round(self.sec * rate))

    def __add__(self, other: _MockTimeSpec) -> _MockTimeSpec:
        return _MockTimeSpec(self.sec + other.sec)

    def __sub__(self, other: _MockTimeSpec) -> _MockTimeSpec:
        return _MockTimeSpec(self.sec - other.sec)


class _MockTuneResult:
    def __init__(self, freq: float) -> None:
        self.actual_rf_freq = freq + 3052.5
        self.actual_dsp_freq = 3052.5


class _MockSensor:
    def __init__(self, value: bool) -> None:
        self._val = value

    def to_bool(self) -> bool:
        return self._val


class _MockStreamer:
    def __init__(self, spp: int = 25) -> None:
        self.spp = spp
        self.packets_to_send: list[tuple[np.ndarray, _MockTimeSpec, bool, _MockRXMetadataErrorCode]] = []
        self.packet_idx = 0
        self.stopped = False

    def get_max_num_samps(self) -> int:
        return self.spp

    def issue_stream_cmd(self, cmd: Any) -> None:
        if cmd.mode == _MockStreamMode.stop_cont:
            self.stopped = True

    def recv(self, chunk: np.ndarray, md: Any, timeout: float) -> int:
        if self.stopped:
            return 0
        if self.packet_idx >= len(self.packets_to_send):
            return 0

        data, time_spec, oos, err = self.packets_to_send[self.packet_idx]
        self.packet_idx += 1

        md.time_spec = time_spec
        md.out_of_sequence = oos
        md.error_code = err

        k = min(len(data), chunk.shape[1])
        chunk[0, :k] = data[:k]
        return k


class _MockMultiUSRP:
    def __init__(self, args: str = "") -> None:
        self.args = args
        self.rate = 25_000_000.0
        self.freq = 1_845_000_000.0
        self.gain = 20.0
        self.antenna = "RX2"
        self.lo_locked = True
        self.master_clock = 100_000_000.0
        self.streamer = _MockStreamer()

    def set_rx_antenna(self, ant: str, chan: int) -> None:
        self.antenna = ant

    def set_rx_rate(self, rate: float, chan: int) -> None:
        self.rate = rate

    def get_rx_rate(self, chan: int) -> float:
        return self.rate

    def set_rx_freq(self, req: Any, chan: int) -> _MockTuneResult:
        self.freq = req.target_freq
        return _MockTuneResult(self.freq)

    def get_rx_freq(self, chan: int) -> float:
        return self.freq

    def set_rx_gain(self, gain: float, chan: int) -> None:
        self.gain = gain

    def get_rx_gain(self, chan: int) -> float:
        return self.gain

    def get_rx_sensor(self, name: str, chan: int) -> _MockSensor:
        if name == "lo_locked":
            return _MockSensor(self.lo_locked)
        return _MockSensor(True)

    def get_master_clock_rate(self) -> float:
        return self.master_clock

    def set_time_now(self, spec: _MockTimeSpec) -> None:
        pass

    def get_time_now(self) -> _MockTimeSpec:
        return _MockTimeSpec(0.0)

    def get_mboard_name(self) -> str:
        return "USRP N210"

    def get_rx_stream(self, args: Any) -> _MockStreamer:
        return self.streamer


@pytest.fixture(autouse=True)
def inject_fake_uhd(monkeypatch: pytest.MonkeyPatch) -> _MockMultiUSRP:
    """Inject mock uhd module into sys.modules."""
    fake_uhd = types.ModuleType("uhd")
    fake_usrp = types.ModuleType("uhd.usrp")
    fake_types = types.ModuleType("uhd.types")

    mock_device = _MockMultiUSRP()

    class FakeTuneRequest:
        def __init__(self, target_freq: float) -> None:
            self.target_freq = target_freq

    class FakeStreamArgs:
        def __init__(self, cpu: str, otw: str) -> None:
            self.cpu = cpu
            self.otw = otw
            self.channels = [0]

    class FakeStreamCMD:
        def __init__(self, mode: _MockStreamMode) -> None:
            self.mode = mode
            self.stream_now = False
            self.time_spec = _MockTimeSpec(0.0)

    class FakeRXMetadata:
        def __init__(self) -> None:
            self.error_code = _MockRXMetadataErrorCode.none
            self.out_of_sequence = False
            self.time_spec = _MockTimeSpec(0.0)

    fake_usrp.MultiUSRP = lambda args="": mock_device  # type: ignore[attr-defined]
    fake_usrp.StreamArgs = FakeStreamArgs  # type: ignore[attr-defined]

    fake_types.TuneRequest = FakeTuneRequest  # type: ignore[attr-defined]
    fake_types.TimeSpec = _MockTimeSpec  # type: ignore[attr-defined]
    fake_types.StreamCMD = FakeStreamCMD  # type: ignore[attr-defined]
    fake_types.StreamMode = _MockStreamMode  # type: ignore[attr-defined]
    fake_types.RXMetadata = FakeRXMetadata  # type: ignore[attr-defined]
    fake_types.RXMetadataErrorCode = _MockRXMetadataErrorCode  # type: ignore[attr-defined]

    fake_uhd.usrp = fake_usrp  # type: ignore[attr-defined]
    fake_uhd.types = fake_types  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "uhd", fake_uhd)
    monkeypatch.setitem(sys.modules, "uhd.usrp", fake_usrp)
    monkeypatch.setitem(sys.modules, "uhd.types", fake_types)
    return mock_device


def _make_args(
    tmp_path: Path,
    stem_name: str,
    rate: float = 25_000_000.0,
    duration: float = 4e-6,
    gain: float = 20.0,
    centre_freq: float = 1_845_000_000.0,
    antenna: str = "RX2",
    dwell_s: float | None = None,
) -> argparse.Namespace:
    stem = tmp_path / stem_name
    result_json = tmp_path / f"{stem_name}.result.json"
    return argparse.Namespace(
        args="",
        centre_freq=centre_freq,
        rate=rate,
        gain=gain,
        duration=duration,
        antenna=antenna,
        output_stem=stem,
        result_json=result_json,
        technology="lte",
        dwell_s=dwell_s,
    )


def test_clean_run(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    # 25 MS/s * 4e-6 s = 100 samples requested. spp = 25 -> 4 packets.
    st = inject_fake_uhd.streamer
    st.spp = 25
    decimation = 4  # 100 MHz / 25 MHz
    st.packets_to_send = [
        (np.full(25, 0.2 + 0.2j, dtype=np.complex64), _MockTimeSpec(0.000 + i * 25 * decimation / 1e8), False, _MockRXMetadataErrorCode.none)
        for i in range(4)
    ]

    args = _make_args(tmp_path, "clean_test")
    ret = run_capture(args)
    assert ret == 0

    assert args.result_json.is_file()
    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    assert meta_path.is_file()
    data_path = args.output_stem.with_suffix(".sigmf-data")
    assert data_path.is_file()
    assert data_path.stat().st_size == 100 * 8

    res = read_capture_result(meta_path)
    assert res.sample_count == 100
    assert res.dropped_sample_count == 0
    assert res.stream_unstable is False
    assert res.rate_verified is True
    assert res.quality_passed is True


def test_out_of_sequence_loss(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    st = inject_fake_uhd.streamer
    st.spp = 25
    decimation = 4
    # Packet 1 jumps by 100 master ticks (25 samples lost) and flags out_of_sequence
    st.packets_to_send = [
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(0.0), False, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec((100 + 100) / 1e8), True, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec((200 + 100) / 1e8), False, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec((300 + 100) / 1e8), False, _MockRXMetadataErrorCode.none),
    ]

    args = _make_args(tmp_path, "oos_test")
    ret = run_capture(args)
    assert ret == 0

    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    res = read_capture_result(meta_path)
    assert res.stream_unstable is True
    assert res.dropped_sample_count is not None and res.dropped_sample_count > 0
    assert res.rate_verified is False


def test_overflow(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    st = inject_fake_uhd.streamer
    st.spp = 25
    decimation = 4
    st.packets_to_send = [
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(0.0), False, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(100 / 1e8), False, _MockRXMetadataErrorCode.overflow),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(200 / 1e8), False, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(300 / 1e8), False, _MockRXMetadataErrorCode.none),
    ]

    args = _make_args(tmp_path, "overflow_test")
    ret = run_capture(args)
    assert ret == 0

    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    res = read_capture_result(meta_path)
    assert res.stream_unstable is True
    assert res.dropped_sample_count is not None and res.dropped_sample_count >= 1


def test_timeout(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    st = inject_fake_uhd.streamer
    st.spp = 25
    st.packets_to_send = [
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(0.0), False, _MockRXMetadataErrorCode.timeout),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(100 / 1e8), False, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(200 / 1e8), False, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(300 / 1e8), False, _MockRXMetadataErrorCode.none),
    ]

    args = _make_args(tmp_path, "timeout_test")
    ret = run_capture(args)
    assert ret == 0

    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    res = read_capture_result(meta_path)
    assert res.stream_unstable is True
    assert res.dropped_sample_count is not None and res.dropped_sample_count >= 1


def test_unlocked_lo(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    inject_fake_uhd.lo_locked = False
    args = _make_args(tmp_path, "unlocked_lo_test")
    ret = run_capture(args)
    assert ret != 0

    # No capture accepted
    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    data_path = args.output_stem.with_suffix(".sigmf-data")
    assert not meta_path.exists()
    assert not data_path.exists()
    assert not args.result_json.exists()


def test_whitelist_refusal(tmp_path: Path) -> None:
    # 33.33 MS/s must be refused
    args_33 = _make_args(tmp_path, "refuse_33", rate=33_333_333.33)
    ret_33 = run_capture(args_33)
    assert ret_33 != 0

    # 20 MS/s must be refused
    args_20 = _make_args(tmp_path, "refuse_20", rate=20_000_000.0)
    ret_20 = run_capture(args_20)
    assert ret_20 != 0


def test_overshoot_trimming(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    # 100 samples requested, but streamer sends 5 packets of 25 = 125 samples
    st = inject_fake_uhd.streamer
    st.spp = 25
    decimation = 4
    st.packets_to_send = [
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(i * 100 / 1e8), False, _MockRXMetadataErrorCode.none)
        for i in range(5)
    ]

    args = _make_args(tmp_path, "overshoot_test")
    ret = run_capture(args)
    assert ret == 0

    data_path = args.output_stem.with_suffix(".sigmf-data")
    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    assert data_path.stat().st_size == 100 * 8
    res = read_capture_result(meta_path)
    assert res.sample_count == 100


def test_shortfall(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    # 100 samples requested, but only 2 packets of 25 = 50 samples received
    st = inject_fake_uhd.streamer
    st.spp = 25
    st.packets_to_send = [
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(0.0), False, _MockRXMetadataErrorCode.none),
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(100 / 1e8), False, _MockRXMetadataErrorCode.none),
    ]

    args = _make_args(tmp_path, "shortfall_test")
    ret = run_capture(args)
    assert ret == 0

    data_path = args.output_stem.with_suffix(".sigmf-data")
    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    assert data_path.stat().st_size == 50 * 8
    # read_capture_result raises InterruptedCaptureError on a short capture,
    # so read the metadata the tool writes directly.
    meta = json.loads(meta_path.read_text())
    annotation = meta["annotations"][0]
    assert annotation["core:sample_count"] == 50
    assert annotation["ota:stream_unstable"] is True
    # Shortfall must not be hidden
    assert annotation["ota:dropped_sample_count"] >= 50


def test_sample_tick_pattern_not_counted_as_loss(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP) -> None:
    # Packets with exact master ticks (zero net shift), but start on residue 2
    # which contract section 4 notes produces alternating +/-1 sample ticks.
    st = inject_fake_uhd.streamer
    st.spp = 25
    decimation = 4
    # master ticks: 2, 102, 202, 302
    st.packets_to_send = [
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec((2 + i * 100) / 1e8), False, _MockRXMetadataErrorCode.none)
        for i in range(4)
    ]

    args = _make_args(tmp_path, "residue2_test")
    ret = run_capture(args)
    assert ret == 0

    meta_path = args.output_stem.with_suffix(".sigmf-meta")
    res = read_capture_result(meta_path)
    # Master tick net shift is 0, so dropped samples must be 0 and rate verified
    assert res.dropped_sample_count == 0
    assert res.stream_unstable is False
    assert res.rate_verified is True


def test_full_writer_queue(tmp_path: Path, inject_fake_uhd: _MockMultiUSRP, monkeypatch: pytest.MonkeyPatch) -> None:
    # Set BUFFER_SAMPLE_COUNT to 25 and QUEUE_CAPACITY to 1 to easily trigger queue full
    monkeypatch.setattr("tools.uhd_capture.BUFFER_SAMPLE_COUNT", 25)
    monkeypatch.setattr("tools.uhd_capture.QUEUE_CAPACITY", 1)

    st = inject_fake_uhd.streamer
    st.spp = 25
    st.packets_to_send = [
        (np.full(25, 0.1 + 0.1j, dtype=np.complex64), _MockTimeSpec(i * 100 / 1e8), False, _MockRXMetadataErrorCode.none)
        for i in range(10)
    ]

    # Block writer worker by mocking open
    orig_open = open
    def slow_open(file, mode="r", *a, **kw):
        if str(file).endswith(".sigmf-data") and "xb" in mode:
            import time
            time.sleep(0.3)
        return orig_open(file, mode, *a, **kw)

    monkeypatch.setattr("builtins.open", slow_open)

    # 10 packets of 25 = 250 samples at 25 MS/s -> 250 / 25e6 = 1e-5 s
    args = _make_args(tmp_path, "queue_full_test", duration=1e-5)
    ret = run_capture(args)
    # Even if queue drops occurred, tool runs and records them
    assert ret == 0


def test_refusal_to_overwrite(tmp_path: Path) -> None:
    existing_data = tmp_path / "exist.sigmf-data"
    existing_data.write_bytes(b"dummy")

    args = _make_args(tmp_path, "exist")
    ret = run_capture(args)
    assert ret != 0


@pytest.mark.parametrize("stream_error", [False, True])
def test_session_two_rates_zero_iq_and_receive_only(tmp_path, inject_fake_uhd, monkeypatch, stream_error):
    import io
    import os
    from tools import uhd_capture as tool

    device = inject_fake_uhd
    stream = device.streamer
    stream.spp = 250_000
    opens = []
    rates = []
    starts = []
    drains = []
    original_rate = device.set_rx_rate
    original_factory = sys.modules['uhd'].usrp.MultiUSRP

    def factory(args):
        opens.append(args)
        return original_factory(args)

    def rate(value, channel):
        rates.append(value)
        original_rate(value, channel)

    def forbidden(name):
        if 'tx' in name.lower() or 'send' in name.lower():
            raise AssertionError(f'transmit attribute touched: {name}')
        raise AttributeError(name)

    monkeypatch.setattr(_MockMultiUSRP, '__getattr__', lambda self, name: forbidden(name), raising=False)
    monkeypatch.setattr(_MockStreamer, '__getattr__', lambda self, name: forbidden(name), raising=False)
    monkeypatch.setattr(sys.modules['uhd'].usrp, 'MultiUSRP', factory)
    monkeypatch.setattr(device, 'set_rx_rate', rate)
    state = {'count': 0, 'capture': 0}

    def issue(cmd):
        stream.stopped = cmd.mode == _MockStreamMode.stop_cont
        if not stream.stopped:
            state['count'] = 0
            state['capture'] += 1
            starts.append(cmd.time_spec.sec)

    def recv(chunk, md, timeout):
        if stream.stopped:
            drains.append(timeout)
            return 0
        n = chunk.shape[1]
        chunk[:] = 0 if state['capture'] == 2 else .1 + .1j
        md.time_spec = _MockTimeSpec(state['count'] / device.rate)
        md.error_code = (_MockRXMetadataErrorCode.overflow if stream_error and state['capture'] == 2
                         else _MockRXMetadataErrorCode.none)
        md.out_of_sequence = False
        state['count'] += n
        return n

    monkeypatch.setattr(stream, 'issue_stream_cmd', issue)
    monkeypatch.setattr(stream, 'recv', recv)
    requests = [dict(centre_freq_hz=940e6, rate_hz=25e6, gain_db=20,
                     duration_s=.000004, dwell_s=.000004,
                     output_stem=str(tmp_path / 'first'), technology='lte'),
                dict(centre_freq_hz=950e6, rate_hz=12.5e6, gain_db=10,
                     duration_s=.000008, dwell_s=.000008,
                     output_stem=str(tmp_path / 'second'), technology='lte')]
    monkeypatch.setattr(sys, 'stdin', io.StringIO(''.join(json.dumps(r) + '\n' for r in requests)))
    read_fd, write_fd = os.pipe()
    assert tool.main(['--session', '--result-fd', str(write_fd)]) == 0
    with os.fdopen(read_fd) as result_file:
        responses = [json.loads(line) for line in result_file]
    assert len(opens) == 1
    assert responses[0]['ready'] is True
    assert len(responses) == 3
    if stream_error:
        assert responses[1]['ok'] is False
        assert 'stream error' in responses[1]['error']
        assert not (tmp_path / 'first.sigmf-data').exists()
    else:
        assert responses[1]['quality_passed'] is False
        assert responses[1]['sample_count'] == 100
    assert responses[2]['quality_passed'] is True
    assert responses[2]['sample_count'] == 100
    assert responses[2]['dropped_sample_count'] == 0
    assert rates == [12.5e6]  # warm-up and first request retain the initial rate
    assert starts == [.05, .05, .05]
    assert drains == [.1, .1, .1]
    assert stream.stopped
    assert len(list(tmp_path.glob('*.sigmf-data'))) == (1 if stream_error else 2)
    for name in (('second',) if stream_error else ('first','second')):
        meta = json.loads((tmp_path / f'{name}.sigmf-meta').read_text())
        assert meta['global']['uhd:session'] is True
    if not stream_error:
        assert json.loads((tmp_path / 'first.sigmf-meta').read_text())['annotations'][0]['ota:rms_dbfs'] == -120


@pytest.mark.parametrize('amplitude,expected', [(0,False), (1e-6,False), (1.01e-5,True)])
def test_rms_quality_floor(tmp_path, inject_fake_uhd, amplitude, expected):
    stream = inject_fake_uhd.streamer
    stream.packets_to_send = [
        (np.full(25, amplitude, dtype=np.complex64), _MockTimeSpec(i * 100 / 1e8),
         False, _MockRXMetadataErrorCode.none) for i in range(4)]
    args = _make_args(tmp_path, 'rms')
    assert run_capture(args) == 0
    meta = json.loads(args.output_stem.with_suffix('.sigmf-meta').read_text())
    assert meta['annotations'][0]['ota:quality_passed'] is expected
