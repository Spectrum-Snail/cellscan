# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/capture/sigmf_import.py (hardware-free, synthetic IQ)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cellscan.capture import sigmf_import
from cellscan.capture.sigmf import read_capture_result, read_receiver_mode
from cellscan.capture.sigmf_import import ImportRefused, import_recording

RATE = 1_920_000.0
CENTRE = 1_845_000_000.0
DT = "2026-01-02T03:04:05Z"


def _cf32(n: int = 1000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.1 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def _ci16(n: int = 1000, seed: int = 0, amp: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(-amp, amp, size=2 * n).astype("<i2")


def _write(
    d: Path, name: str = "rec", *, datatype: str = "cf32_le", samples: Any = None,
    global_extra: dict | None = None, capture_extra: dict | None = None,
    drop_keys: tuple[str, ...] = (), annotations: list | None = None,
    captures: list | None = None,
) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    if samples is None:
        samples = _cf32() if datatype == "cf32_le" else _ci16()
    data = d / f"{name}.sigmf-data"
    data.write_bytes(np.asarray(samples).tobytes())
    glob = {"core:datatype": datatype, "core:sample_rate": RATE, "core:version": "1.0.0",
            "core:hw": "test radio"}
    glob.update(global_extra or {})
    cap = {"core:sample_start": 0, "core:frequency": CENTRE, "core:datetime": DT}
    cap.update(capture_extra or {})
    for k in drop_keys:
        glob.pop(k, None)
        cap.pop(k, None)
    meta = {"global": glob, "captures": captures if captures is not None else [cap],
            "annotations": annotations or []}
    mp = d / f"{name}.sigmf-meta"
    mp.write_text(json.dumps(meta))
    return mp


def _snapshot(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


def _ann(res) -> dict:
    return json.loads(res.meta_path.read_text())["annotations"][0]


def _glob(res) -> dict:
    return json.loads(res.meta_path.read_text())["global"]


def _samples(res) -> np.ndarray:
    return np.fromfile(res.data_path, dtype="<f4")


def test_cf32_copied_exactly(tmp_path):
    iq = _cf32(500)
    src = _write(tmp_path / "s", samples=iq)
    res = import_recording(src, tmp_path / "o")
    assert res.sample_count == 500
    assert np.array_equal(_samples(res).view(np.complex64), iq)
    assert _glob(res)["core:datatype"] == "cf32_le"


def test_ci16_scaled(tmp_path):
    raw = _ci16(500)
    src = _write(tmp_path / "s", datatype="ci16_le", samples=raw)
    res = import_recording(src, tmp_path / "o")
    out = _samples(res)
    assert out.size == raw.size and res.sample_count == 500
    np.testing.assert_allclose(out, raw.astype(np.float32) / 32768.0, rtol=0, atol=0)


@pytest.mark.parametrize("datatype", ["cf32_le", "ci16_le"])
def test_chunked_equals_whole(tmp_path, monkeypatch, datatype):
    src = _write(tmp_path / "s", datatype=datatype, samples=_cf32(1003) if datatype == "cf32_le" else _ci16(1003))
    whole = import_recording(src, tmp_path / "whole")
    monkeypatch.setattr(sigmf_import, "CHUNK_SAMPLES", 100)  # 1003 crosses 10 boundaries
    chunked = import_recording(src, tmp_path / "chunked")
    assert whole.data_path.read_bytes() == chunked.data_path.read_bytes()
    a, b = _ann(whole), _ann(chunked)
    assert a["ota:rms_dbfs"] == pytest.approx(b["ota:rms_dbfs"])
    assert a["ota:peak_dbfs"] == pytest.approx(b["ota:peak_dbfs"])
    assert _glob(whole)["cellscan:import"]["source_data_sha256"] == \
        _glob(chunked)["cellscan:import"]["source_data_sha256"]


def test_source_unchanged(tmp_path):
    src = _write(tmp_path / "s")
    before = _snapshot(tmp_path / "s")
    import_recording(src, tmp_path / "o")
    import_recording(tmp_path / "s" / "rec.sigmf-data", tmp_path / "o2")
    assert _snapshot(tmp_path / "s") == before


def _refused(tmp_path, src, match, **kw):
    out = tmp_path / "out"
    with pytest.raises(ImportRefused, match=match):
        import_recording(src, out, **kw)
    assert not out.exists() or list(out.iterdir()) == []


def test_refuse_datatype(tmp_path):
    src = _write(tmp_path / "s", datatype="cf32_le", global_extra={"core:datatype": "cu8"})
    _refused(tmp_path, src, "cf32_le, ci16_le")


def test_refuse_channels(tmp_path):
    _refused(tmp_path, _write(tmp_path / "s", global_extra={"core:num_channels": 2}), "one channel")


def test_refuse_dataset_and_metadata_only(tmp_path):
    _refused(tmp_path, _write(tmp_path / "a", global_extra={"core:dataset": "x.bin"}), "core:dataset")
    _refused(tmp_path, _write(tmp_path / "b", global_extra={"core:metadata_only": True}), "metadata_only")


def test_refuse_trailing_bytes(tmp_path):
    _refused(tmp_path, _write(tmp_path / "s", global_extra={"core:trailing_bytes": 4}), "trailing_bytes")


def test_refuse_multiple_segments(tmp_path):
    cap = {"core:sample_start": 0, "core:frequency": CENTRE, "core:datetime": DT}
    caps = [cap, {**cap, "core:sample_start": 500}]
    _refused(tmp_path, _write(tmp_path / "s", captures=caps), "2 capture segments")


def test_refuse_sample_start_and_header(tmp_path):
    _refused(tmp_path, _write(tmp_path / "a", capture_extra={"core:sample_start": 5}), "sample_start")
    _refused(tmp_path, _write(tmp_path / "b", capture_extra={"core:header_bytes": 16}), "header_bytes")


def test_refuse_bad_meta(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    (d / "x.sigmf-meta").write_text("{not json")
    _refused(tmp_path, d / "x.sigmf-meta", "invalid SigMF")
    (d / "y.sigmf-meta").write_text("[]")
    _refused(tmp_path, d / "y.sigmf-meta", "not a JSON object")
    _refused(tmp_path, d / "nope.sigmf-meta", "does not exist")


def test_refuse_data_missing_size_zero(tmp_path):
    src = _write(tmp_path / "a")
    (tmp_path / "a" / "rec.sigmf-data").unlink()
    _refused(tmp_path, src, "data file does not exist")
    src = _write(tmp_path / "b")
    with (tmp_path / "b" / "rec.sigmf-data").open("ab") as f:
        f.write(b"\0\0\0")
    _refused(tmp_path, src, "not a multiple")
    src = _write(tmp_path / "c", samples=np.zeros(0, dtype=np.complex64))
    _refused(tmp_path, src, "zero samples")


def test_refuse_archive_and_suffix(tmp_path):
    _refused(tmp_path, tmp_path / "a.sigmf", "archive")
    _refused(tmp_path, tmp_path / "a.wav", "expected")


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_refuse_bad_assertion(tmp_path, bad):
    src = _write(tmp_path / "s")
    _refused(tmp_path, src, "positive, finite", assert_sample_rate_hz=bad)
    _refused(tmp_path, src, "positive, finite", assert_centre_freq_hz=bad)


def test_refuse_bad_datetime(tmp_path):
    _refused(tmp_path, _write(tmp_path / "s"), "cannot parse", assert_datetime="yesterday")


def test_refuse_bad_stem(tmp_path):
    _refused(tmp_path, _write(tmp_path / "s"), "must match", stem="a/b")


def test_destination_exists_refused(tmp_path):
    src = _write(tmp_path / "s")
    import_recording(src, tmp_path / "o")
    before = _snapshot(tmp_path / "o")
    with pytest.raises(ImportRefused, match="already exists"):
        import_recording(src, tmp_path / "o")
    assert _snapshot(tmp_path / "o") == before


def test_same_dir_default_stem_and_collision(tmp_path):
    d = tmp_path / "s"
    src = _write(d)
    res = import_recording(src, d)
    assert res.meta_path.name == "rec.imported.sigmf-meta"
    before = _snapshot(d)
    with pytest.raises(ImportRefused, match="would overwrite a source file"):
        import_recording(src, d, stem="rec")
    assert _snapshot(d) == before


def test_no_assertion_unverified(tmp_path):
    res = import_recording(_write(tmp_path / "s"), tmp_path / "o")
    g = _glob(res)
    assert res.rate_verified is False
    assert g["ota:actual_rate_verified"] is False
    assert g["ota:actual_rate_evidence"].startswith("unverified")
    assert g["cellscan:assertions"] == {}
    assert g["ota:capture_backend"] == "file" and g["ota:receiver_mode"] == "imported"


def test_rate_assertion(tmp_path):
    res = import_recording(_write(tmp_path / "s"), tmp_path / "o", assert_sample_rate_hz=RATE)
    g = _glob(res)
    assert res.rate_verified and g["ota:actual_rate_verified"] is True
    assert "operator assertion" in g["ota:actual_rate_evidence"]
    a = g["cellscan:assertions"]["sample_rate_hz"]
    assert a["value"] == RATE and a["flag"] == "--assert-sample-rate" and a["by"] == "operator"


def test_rate_assertion_disagrees(tmp_path):
    _refused(tmp_path, _write(tmp_path / "s"), "disagrees", assert_sample_rate_hz=RATE + 5)


def test_rate_missing(tmp_path):
    src = _write(tmp_path / "s", drop_keys=("core:sample_rate",))
    _refused(tmp_path, src, "no core:sample_rate")
    res = import_recording(src, tmp_path / "o", assert_sample_rate_hz=2e6)
    assert _glob(res)["core:sample_rate"] == 2e6


def test_centre_missing_and_disagree(tmp_path):
    src = _write(tmp_path / "s", drop_keys=("core:frequency",))
    _refused(tmp_path, src, "no captures\\[0\\].core:frequency")
    res = import_recording(src, tmp_path / "o", assert_centre_freq_hz=CENTRE)
    cap = json.loads(res.meta_path.read_text())["captures"][0]
    assert cap["core:frequency"] == CENTRE
    assert _glob(res)["cellscan:assertions"]["centre_freq_hz"]["value"] == CENTRE
    _refused(tmp_path, _write(tmp_path / "t"), "disagrees", assert_centre_freq_hz=CENTRE + 100)


def test_datetime_missing_and_disagree_no_current_time(tmp_path):
    src = _write(tmp_path / "s", drop_keys=("core:datetime",))
    _refused(tmp_path, src, "never substitutes")
    res = import_recording(src, tmp_path / "o", assert_datetime="2020-05-06T07:08:09Z")
    cap = json.loads(res.meta_path.read_text())["captures"][0]
    assert cap["core:datetime"] == "2020-05-06T07:08:09Z"
    assert _glob(res)["cellscan:assertions"]["datetime"]["value"] == "2020-05-06T07:08:09Z"
    _refused(tmp_path, _write(tmp_path / "t"), "disagrees", assert_datetime="2020-05-06T07:08:09Z")
    # An equivalent instant in another notation agrees; the recorded text is kept.
    ok = import_recording(_write(tmp_path / "u"), tmp_path / "o2",
                          assert_datetime="2026-01-02T03:04:05+00:00")
    assert json.loads(ok.meta_path.read_text())["captures"][0]["core:datetime"] == DT


def test_drops_null_in_text(tmp_path):
    res = import_recording(_write(tmp_path / "s"), tmp_path / "o")
    text = res.meta_path.read_text()
    obj = json.loads(text)
    ann = obj["annotations"][0]
    assert "ota:dropped_sample_count" in ann and ann["ota:dropped_sample_count"] is None
    assert "ota:stream_unstable" in ann and ann["ota:stream_unstable"] is None
    assert '"ota:dropped_sample_count": null' in text
    assert '"ota:stream_unstable": null' in text


@pytest.mark.parametrize("drops,unstable", [(0, False), (7, True)])
def test_source_drops_carried(tmp_path, drops, unstable):
    anns = [{"ota:dropped_sample_count": drops, "ota:stream_unstable": unstable}]
    res = import_recording(_write(tmp_path / "s", annotations=anns), tmp_path / "o")
    a = _ann(res)
    assert a["ota:dropped_sample_count"] == drops and type(a["ota:dropped_sample_count"]) is int
    assert a["ota:stream_unstable"] is unstable


def test_bool_not_a_count(tmp_path):
    anns = [{"ota:dropped_sample_count": True, "ota:stream_unstable": 1}]
    res = import_recording(_write(tmp_path / "s", annotations=anns), tmp_path / "o")
    assert _ann(res)["ota:dropped_sample_count"] is None
    assert _ann(res)["ota:stream_unstable"] is None


def test_quality_nan_inf_zero(tmp_path):
    nan = _cf32(100)
    nan[3] = complex(float("nan"), 0)
    r = import_recording(_write(tmp_path / "a", samples=nan), tmp_path / "oa")
    assert _ann(r)["ota:quality_passed"] is False and "non-finite" in _ann(r)["ota:quality_evidence"]
    inf = _cf32(100)
    inf[0] = complex(float("inf"), 0)
    r = import_recording(_write(tmp_path / "b", samples=inf), tmp_path / "ob")
    assert _ann(r)["ota:quality_passed"] is False
    r = import_recording(_write(tmp_path / "c", samples=np.zeros(100, np.complex64)), tmp_path / "oc")
    assert _ann(r)["ota:quality_passed"] is False and "zero power" in _ann(r)["ota:quality_evidence"]
    json.loads(r.meta_path.read_text())  # strict JSON, no NaN tokens


def test_quality_ci16(tmp_path):
    clipped = _ci16(1000)
    clipped[:20] = 32767
    r = import_recording(_write(tmp_path / "a", datatype="ci16_le", samples=clipped), tmp_path / "oa")
    a = _ann(r)
    assert a["ota:quality_passed"] is False and a["ota:clipping_ratio"] > 0.001
    assert "clipping" in a["ota:quality_evidence"]

    quiet = np.zeros(2 * 100000, dtype="<i2")
    quiet[0] = 1  # rms = 10*log10(1/(32768^2 * 1e5)) = -150 dBFS
    r = import_recording(_write(tmp_path / "b", datatype="ci16_le", samples=quiet), tmp_path / "ob")
    a = _ann(r)
    assert a["ota:quality_passed"] is False and a["ota:rms_dbfs"] < -100
    assert "below" in a["ota:quality_evidence"]

    r = import_recording(_write(tmp_path / "c", datatype="ci16_le"), tmp_path / "oc")
    a = _ann(r)
    assert a["ota:quality_passed"] is True and a["ota:quality_evidence"] == "ok"
    assert a["ota:clipping_ratio"] == 0.0


def test_quality_cf32_clipping_null(tmp_path):
    loud = np.full(100, 5 + 5j, dtype=np.complex64)
    a = _ann(import_recording(_write(tmp_path / "s", samples=loud), tmp_path / "o"))
    assert a["ota:clipping_ratio"] is None
    assert a["ota:quality_passed"] is True
    assert a["ota:rms_dbfs"] is not None and a["ota:peak_dbfs"] is not None
    assert "relative to 1.0" in a["ota:quality_evidence"]


def test_no_timing_keys(tmp_path):
    g = _glob(import_recording(_write(tmp_path / "s"), tmp_path / "o"))
    for key in ("ota:requested_sample_count", "ota:requested_dwell_s", "ota:capture_start_utc",
                "ota:capture_completion_utc", "ota:capture_elapsed_s", "ota:capture_timing_valid",
                "ota:capture_timing_rejection_reason", "ota:stream_operations"):
        assert key not in g


def test_round_trip(tmp_path):
    res = import_recording(_write(tmp_path / "s", datatype="ci16_le"), tmp_path / "o",
                           assert_sample_rate_hz=RATE)
    r = read_capture_result(res.meta_path)
    assert r.sample_count == 1000 and r.actual_rate_hz == RATE and r.rate_verified is True
    assert r.actual_centre_hz == CENTRE and r.quality_passed is True
    assert r.dropped_sample_count is None and r.stream_unstable is None
    assert r.data_path == res.data_path
    assert read_receiver_mode(res.meta_path) == "imported"
    assert r.capture_backend == "file"


def test_import_publication_failure_leaves_no_orphan(tmp_path, monkeypatch):
    import os
    src = _write(tmp_path / "source")
    output = tmp_path / "output"
    def fail_replace(*args):
        raise OSError("injected publication failure")
    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        import_recording(src, output)
    assert not list(output.glob("*.sigmf-data"))
    assert not list(output.glob("*.sigmf-meta"))
    assert src.exists() and src.with_suffix(".sigmf-data").exists()


def test_import_hard_exit_preserves_pair_for_manual_recovery(tmp_path):
    import os
    import subprocess
    import sys
    src = _write(tmp_path / "source")
    output = tmp_path / "output"
    script = """
import os, sys
from pathlib import Path
from cellscan.capture import sigmf_import as m
def crash(src, dst, datatype, n):
    dst.write_bytes(b'partial samples')
    os._exit(73)
m._stream_convert = crash
m.import_recording(Path(sys.argv[1]), Path(sys.argv[2]))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run([sys.executable, "-c", script, str(src), str(output)], env=env)
    assert proc.returncode == 73
    data = output / "rec.imported.sigmf-data"
    meta = output / "rec.imported.sigmf-meta"
    assert data.exists() and meta.exists()
    assert json.loads(meta.read_text())["global"]["cellscan:import_pending"] is True
    from cellscan.capture.retention import purge
    refused = []
    assert purge(output, refused_out=refused) == (0, 0)
    assert data.read_bytes() == b"partial samples"
    assert len(refused) == 1
    assert src.with_suffix(".sigmf-data").exists()



def test_purge_refuses_live_import(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from cellscan.capture import sigmf_import as module
    from cellscan.capture.retention import purge
    src = _write(tmp_path / "source")
    output = tmp_path / "output"
    started, proceed = Event(), Event()
    convert = module._stream_convert
    def wait_for_purge(*args):
        started.set()
        assert proceed.wait(10)
        return convert(*args)
    monkeypatch.setattr(module, "_stream_convert", wait_for_purge)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(import_recording, src, output)
        try:
            assert started.wait(10)
            refused = []
            assert purge(output, refused_out=refused) == (0, 0)
            assert len(refused) == 1
        finally:
            proceed.set()
        result = future.result(timeout=10)
    assert result.data_path.exists() and result.meta_path.exists()
