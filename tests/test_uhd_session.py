# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent UHD lifecycle and gates, using only a local fake child."""
from dataclasses import replace
import json
import sys
from pathlib import Path

import pytest

from cellscan.capture import uhd_session as module
from cellscan.capture.base import CaptureError, CaptureRejected
from tests.test_uhd_runner import _create_mock_sigmf, _make_request


@pytest.fixture
def fake_child(tmp_path, monkeypatch):
    template = tmp_path / "template"
    _create_mock_sigmf(template, 25e6, 1.85e9, 1)
    template_meta = json.loads(template.with_suffix(".sigmf-meta").read_text())
    template.with_suffix(".sigmf-data").unlink()
    template.with_suffix(".sigmf-meta").unlink()
    script = tmp_path / "child.py"
    script.write_text('''import json, os, signal, sys, time
from pathlib import Path
fd, mode = int(sys.argv[1]), sys.argv[2]
with open(sys.argv[3], 'a') as f: f.write('open\\n')
results = os.fdopen(fd, 'w', buffering=1)
if mode == 'ignore_close': signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == 'startup_crash': sys.exit(3)
if mode == 'no_ready': time.sleep(10)
results.write(json.dumps({'ready': True}) + '\\n')
for line in sys.stdin:
    r = json.loads(line)
    print('D' * 10000, flush=True)
    if mode == 'deadline': time.sleep(10)
    if mode == 'crash': sys.exit(4)
    if mode == 'malformed':
        results.write('not json\\n'); continue
    if mode == 'bad_payload':
        results.write('[]\\n'); continue
    if r['gain_db'] == 99:
        results.write(json.dumps({'ok': False, 'error': 'LO unlocked'}) + '\\n'); continue
    meta = json.loads(sys.argv[4])
    n = round(r['duration_s'] * r['rate_hz'])
    g = meta['global']
    g.update({'core:sample_rate': r['rate_hz'], 'ota:actual_sample_rate_hz': r['rate_hz'],
              'ota:requested_sample_rate_hz': r['rate_hz'], 'ota:sample_count': n,
              'ota:requested_sample_count': n, 'ota:requested_dwell_s': r['dwell_s']})
    meta['captures'][0]['core:frequency'] = r['centre_freq_hz']
    a = meta['annotations'][0]
    a['core:sample_count'] = n
    if mode in ('zero', 'clipping', 'low'):
        a['ota:quality_passed'] = False
        a['ota:clipping_ratio'] = .1 if mode == 'clipping' else 0
        a['ota:rms_dbfs'] = -10 if mode == 'clipping' else (-120 if mode == 'zero' else -101)
    stem = r['output_stem']
    Path(stem + '.sigmf-data').write_bytes(b'\\0' * (n * 8))
    Path(stem + '.sigmf-meta').write_text(json.dumps(meta))
    results.write(json.dumps({'status': 'success'}) + '\\n')
if mode == 'ignore_close': time.sleep(10)
''')
    def configure(mode="normal"):
        monkeypatch.setattr(module, "_child_command", lambda fd, args, antenna: [
            sys.executable, str(script), str(fd), mode, str(tmp_path / "opens"), json.dumps(template_meta)])
    configure()
    return configure


def session_for(request):
    return module.UhdSession(binary_path=Path("/ignored"), **{
        field: getattr(request, field) for field in (
            "technology", "session_id", "location_id", "band", "antenna", "environment",
            "output_root", "sample_rate_hz", "bandwidth_hz", "gain_db", "duration_s")})


def request_for(tmp_path, **changes):
    return replace(_make_request(tmp_path, duration_s=.00001), **changes)


def test_handshake_reuse_noise_and_direct_close(tmp_path, fake_child):
    request = request_for(tmp_path)
    session = session_for(request)
    session.__enter__()  # Stage E intentionally ignores this return.
    assert session.ready["ready"] is True
    first = session.capture(request)
    second = session.capture(replace(request, capture_id="second", centre_freq_hz=940e6,
                                     sample_rate_hz=1.92e6, gain_db=10, duration_s=.0001))
    assert first.actual_rate_hz == 25e6
    assert second.actual_rate_hz == 1.92e6
    assert second.actual_centre_hz == 940e6
    assert second.requested_dwell_s == .0001
    assert second.capture_elapsed_s == 1
    assert (tmp_path / "opens").read_text() == "open\n"
    session.close()
    session.close()
    assert session._proc.poll() == 0
    with pytest.raises(CaptureError, match="already exited"):
        session.capture(request)


@pytest.mark.parametrize("field,value", [("technology","gsm"), ("band","4"), ("antenna","RX1"),
    ("environment","other"), ("session_id","other"), ("location_id","other"), ("output_root",Path("/tmp")),
    ("capture_id","../escape"), ("capture_id","..")])
def test_session_fields(tmp_path, fake_child, field, value):
    request = request_for(tmp_path)
    with session_for(request) as session:
        with pytest.raises(CaptureError):
            session.capture(replace(request, **{field:value}))


@pytest.mark.parametrize("mode,reason", [("deadline","deadline"), ("malformed","malformed"),
                                        ("crash","EOF"), ("bad_payload","malformed")])
def test_protocol_failures_kill_child(tmp_path, fake_child, monkeypatch, mode, reason):
    fake_child(mode)
    monkeypatch.setattr(module, "_RESULT_TIMEOUT_MARGIN_S", .05)
    request = request_for(tmp_path)
    with session_for(request) as session:
        with pytest.raises(CaptureError, match=f'exited unexpectedly.*{reason}'):
            session.capture(request)
        assert session._proc.poll() is not None
        with pytest.raises(CaptureError, match="already exited"):
            session.capture(request)


@pytest.mark.parametrize("mode", ["startup_crash","no_ready","missing_binary"])
def test_start_failure(tmp_path, fake_child, monkeypatch, mode):
    fake_child(mode)
    monkeypatch.setattr(module, "_SESSION_STARTUP_TIMEOUT_S", .05)
    if mode == "missing_binary":
        monkeypatch.setattr(module, "_child_command", lambda *args: ["/nonexistent/uhd-child"])
    with pytest.raises(CaptureError, match="could not start"):
        session_for(request_for(tmp_path)).__enter__()


def test_per_request_error_keeps_session_usable(tmp_path, fake_child):
    request = request_for(tmp_path)
    with session_for(request) as session:
        with pytest.raises(CaptureError, match="LO unlocked"):
            session.capture(replace(request, gain_db=99))
        assert session.capture(request).quality_passed


def test_broken_stdin(tmp_path, fake_child):
    request = request_for(tmp_path)
    with session_for(request) as session:
        session._proc.stdin.close()
        with pytest.raises(CaptureError, match="exited unexpectedly.*stdin is closed/broken"):
            session.capture(request)


@pytest.mark.parametrize("mode", ["zero","low"])
def test_hardware_rejection_no_resample_no_files(tmp_path, fake_child, monkeypatch, mode):
    fake_child(mode)
    def forbidden(*args):
        pytest.fail("invalid hardware must never be resampled")
    monkeypatch.setattr(module, "resample_recording", forbidden)
    request = request_for(tmp_path, sample_rate_hz=1.92e6)
    with session_for(request) as session:
        with pytest.raises(CaptureError, match="quality_passed"):
            session.capture(request)
    assert not list((tmp_path / "raw_iq").rglob("*.sigmf-*"))


def test_clipping_rejection_carries_derived_rate(tmp_path, fake_child):
    fake_child("clipping")
    request = request_for(tmp_path, sample_rate_hz=1.92e6)
    with session_for(request) as session:
        with pytest.raises(CaptureRejected) as error:
            session.capture(request)
    result = error.value.result
    assert result.actual_rate_hz == 1.92e6
    assert result.data_path.stat().st_size == result.sample_count * 8
    assert json.loads(result.meta_path.read_text())["annotations"][0]["ota:clipping_ratio"] == .1
    assert len(list((tmp_path / "raw_iq").rglob("*.sigmf-data"))) == 1


@pytest.mark.parametrize("keep", [False,True])
def test_source_retention(tmp_path, fake_child, monkeypatch, keep):
    monkeypatch.setenv("CELLSCAN_UHD_KEEP_SOURCE", "1" if keep else "0")
    request = request_for(tmp_path, sample_rate_hz=1.92e6)
    with session_for(request) as session:
        result = session.capture(request)
    assert result.actual_rate_hz == 1.92e6
    assert len(list((tmp_path / "raw_iq").rglob("*.sigmf-data"))) == (2 if keep else 1)


@pytest.mark.parametrize("keep", [False, True])
def test_resample_failure_cleanup(tmp_path, fake_child, monkeypatch, keep):
    monkeypatch.setenv("CELLSCAN_UHD_KEEP_SOURCE", "1" if keep else "0")
    def fail(meta, up, down):
        meta.with_name(f'{meta.stem}_rs{up}on{down}.sigmf-data').write_bytes(b'partial')
        raise RuntimeError("resample fault")
    monkeypatch.setattr(module, "resample_recording", fail)
    request = request_for(tmp_path, sample_rate_hz=1.92e6)
    with session_for(request) as session:
        with pytest.raises(CaptureError, match="resample fault"):
            session.capture(request)
    assert len(list((tmp_path / "raw_iq").rglob("*.sigmf-data"))) == (1 if keep else 0)


def test_antenna_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSCAN_UHD_ANTENNA", "RX1")
    monkeypatch.setenv("CELLSCAN_UHD_ARGS", "fake-device")
    session = session_for(request_for(tmp_path, antenna="unknown"))
    assert session.rx_antenna == "RX1"
    assert session.device_args == "fake-device"
    session.close()
    session.close()


def test_close_escalates_to_kill(tmp_path, fake_child, monkeypatch):
    fake_child("ignore_close")
    monkeypatch.setattr(module, "_CLOSE_TIMEOUT_S", .05)
    session = session_for(request_for(tmp_path))
    session.__enter__()
    session.close()
    assert session._proc.poll() is not None
    session.close()
