# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/capture/sigmf.py against the four fixture kinds
docs/ROADMAP.md M3 asks for: well-formed, rejected-quality, interrupted
(size mismatch, and the missing-file variant), and malformed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cellscan.capture.sigmf import (
    BYTES_PER_SAMPLE,
    InterruptedCaptureError,
    MalformedSigMFError,
    read_capture_provenance,
    read_capture_result,
    read_datatype,
    read_iq_deleted,
    read_receiver_mode,
    read_rssi_dbm,
)

FIXTURES = Path(__file__).parent / "data" / "sigmf_fixtures"
REPO_ROOT = Path(__file__).parent.parent
RESAMPLE_TOOL = REPO_ROOT / "tools" / "resample_capture.py"


def test_well_formed_parses(sigmf_fixtures):
    result = read_capture_result(sigmf_fixtures / "well_formed.sigmf-meta")
    assert result.rate_verified is True
    assert result.decimation == "1 / 32"
    assert result.quality_passed is True
    assert result.dropped_sample_count == 0
    assert result.stream_unstable is False
    assert result.sample_count == 100
    assert result.actual_rate_hz == 1920000.0
    assert result.actual_centre_hz == 1845000000.0
    assert result.data_path == sigmf_fixtures / "well_formed.sigmf-data"


def test_well_formed_receiver_mode(sigmf_fixtures):
    assert read_receiver_mode(sigmf_fixtures / "well_formed.sigmf-meta") == "raw"


def test_rejected_quality_parses_without_raising(sigmf_fixtures):
    """A quality-rejected capture is well-formed metadata, not malformed --
    docs/CAPTURE_INTERFACE.md §6/§8.3: --keep-rejected-iq still writes a
    complete, size-matching .sigmf-data. Parsing must succeed; deciding it is
    unacceptable is cellscan/capture/ota_runner.py's job, not this parser's.
    """
    result = read_capture_result(sigmf_fixtures / "rejected_quality.sigmf-meta")
    assert result.quality_passed is False
    assert result.dropped_sample_count == 4
    assert result.stream_unstable is True
    assert result.rate_verified is True  # rate can still be verified even so


def test_interrupted_size_mismatch_raises(sigmf_fixtures):
    with pytest.raises(InterruptedCaptureError, match="320 bytes, expected 800"):
        read_capture_result(sigmf_fixtures / "interrupted_size_mismatch.sigmf-meta")


def test_interrupted_missing_data_raises(sigmf_fixtures):
    with pytest.raises(InterruptedCaptureError, match="is missing"):
        read_capture_result(sigmf_fixtures / "interrupted_missing_data.sigmf-meta")


def test_malformed_missing_field_raises(sigmf_fixtures):
    with pytest.raises(MalformedSigMFError, match="global"):
        read_capture_result(sigmf_fixtures / "malformed_missing_field.sigmf-meta")


def test_malformed_invalid_json_raises(sigmf_fixtures):
    with pytest.raises(MalformedSigMFError):
        read_capture_result(sigmf_fixtures / "malformed_invalid_json.sigmf-meta")


def test_missing_meta_file_raises(sigmf_fixtures):
    with pytest.raises(MalformedSigMFError):
        read_capture_result(sigmf_fixtures / "does_not_exist.sigmf-meta")


def test_iq_deleted_skips_interrupted_check(tmp_path):
    """docs/REPORTING.md §5: cellscan:iq_deleted must be checked before the
    missing-data-file check, so a deliberately deleted capture does not
    raise InterruptedCaptureError."""
    import json

    meta_path = tmp_path / "deleted.sigmf-meta"
    meta_path.write_text(json.dumps({
        "global": {
            "ota:actual_sample_rate_hz": 1920000.0,
            "ota:requested_sample_rate_hz": 1920000.0,
            "ota:actual_rate_verified": True,
            "ota:selected_decimation": "1 / 32",
            "ota:receiver_mode": "raw",
            "ota:sample_count": 100,
            "cellscan:iq_deleted": True,
            "cellscan:iq_deleted_at": "2000-01-01T00:00:00Z",
            "cellscan:iq_sha256": "deadbeef",
            "cellscan:iq_bytes": 800,
        },
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{
            "ota:quality_passed": True, "ota:dropped_sample_count": 0, "ota:stream_unstable": False,
        }],
    }))
    # no .sigmf-data on disk at all -- would normally raise InterruptedCaptureError
    result = read_capture_result(meta_path)
    assert result.sample_count == 100
    assert read_iq_deleted(meta_path) is True


def test_iq_deleted_absent_still_raises_on_missing_data(sigmf_fixtures):
    assert read_iq_deleted(sigmf_fixtures / "well_formed.sigmf-meta") is False


def test_rssi_dbm_sums_rms_dbfs_and_reference_level(tmp_path):
    """docs/ROADMAP.md M9 item 3: ota:rms_dbfs (annotations[0]) +
    ota:reference_level_readback_dbm (global)."""
    meta_path = tmp_path / "cap.sigmf-meta"
    meta_path.write_text(json.dumps({
        "global": {"ota:reference_level_readback_dbm": -30.0},
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{"ota:rms_dbfs": -71.0}],
    }))
    assert read_rssi_dbm(meta_path) == -101.0


def test_rssi_dbm_none_when_reference_level_missing(sigmf_fixtures):
    # well_formed.sigmf-meta has ota:rms_dbfs but no reference_level_readback_dbm.
    assert read_rssi_dbm(sigmf_fixtures / "well_formed.sigmf-meta") is None


def test_rssi_dbm_none_when_rms_dbfs_missing(tmp_path):
    meta_path = tmp_path / "cap.sigmf-meta"
    meta_path.write_text(json.dumps({
        "global": {"ota:reference_level_readback_dbm": -30.0},
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{}],
    }))
    assert read_rssi_dbm(meta_path) is None


def test_rssi_dbm_none_when_global_or_annotations_absent(tmp_path):
    meta_path = tmp_path / "cap.sigmf-meta"
    meta_path.write_text(json.dumps({
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
    }))
    assert read_rssi_dbm(meta_path) is None


def test_rssi_dbm_survives_iq_deletion(tmp_path):
    """docs/ROADMAP.md M9 item 3: rssi_dbm must be derivable before retention
    deletes anything -- confirm the source fields survive cellscan's own
    delete_iq() stamping, since it edits `global` in place and only unlinks
    `.sigmf-data`."""
    from cellscan.capture.retention import delete_iq

    meta_path = tmp_path / "cap.sigmf-meta"
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 800)
    meta_path.write_text(json.dumps({
        "global": {"ota:reference_level_readback_dbm": -30.0, "ota:sample_count": 100},
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{"ota:rms_dbfs": -71.0}],
    }))
    delete_iq(meta_path)
    assert not data_path.exists()
    assert read_rssi_dbm(meta_path) == -101.0
    assert read_iq_deleted(meta_path) is True


def _base_meta(sample_count: int, requested_sample_count: int, resample_ratio: str | None = None) -> dict:
    """Minimal well-formed metadata for the requested_sample_count check,
    matching the shape tools/resample_capture.py actually writes -- see the
    recorded capture
    pair this fix was written against."""
    glob: dict = {
        "core:datatype": "cf32_le",
        "core:sample_rate": 1920000.0,
        "ota:actual_sample_rate_hz": 1920000.0,
        "ota:requested_sample_rate_hz": 1920000.0,
        "ota:actual_rate_verified": True,
        "ota:selected_decimation": "1 / 32",
        "ota:receiver_mode": "raw",
        "ota:sample_count": sample_count,
        "ota:requested_sample_count": requested_sample_count,
    }
    if resample_ratio is not None:
        glob["cellscan:resample_ratio"] = resample_ratio
    return {
        "global": glob,
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{
            "ota:quality_passed": True, "ota:dropped_sample_count": 0, "ota:stream_unstable": False,
        }],
    }


def _write_capture(tmp_path: Path, name: str, meta: dict, sample_count: int) -> Path:
    meta_path = tmp_path / f"{name}.sigmf-meta"
    data_path = tmp_path / f"{name}.sigmf-data"
    data_path.write_bytes(b"\x00" * (sample_count * BYTES_PER_SAMPLE))
    meta_path.write_text(json.dumps(meta))
    return meta_path


def test_resampled_consistent_sample_count_passes(tmp_path):
    """requested_sample_count=100 (device-level, provenance, untouched by the
    resampler) with cellscan:resample_ratio "3/4" -- expected derived count
    is (100 // 4) * 3 = 75, matching a recorded pair's
    307200000 -> 230400000 at ratio 3/4."""
    meta = _base_meta(sample_count=75, requested_sample_count=100, resample_ratio="3/4")
    meta_path = _write_capture(tmp_path, "resampled_ok", meta, sample_count=75)
    result = read_capture_result(meta_path)
    assert result.sample_count == 75
    assert result.requested_sample_count == 100


def test_resampled_off_by_one_raises(tmp_path):
    meta = _base_meta(sample_count=74, requested_sample_count=100, resample_ratio="3/4")
    meta_path = _write_capture(tmp_path, "resampled_bad", meta, sample_count=74)
    with pytest.raises(InterruptedCaptureError, match="returned 74 samples, expected 75"):
        read_capture_result(meta_path)


def test_non_resampled_mismatch_still_raises(tmp_path):
    """No cellscan:resample_ratio -- expected count is requested_sample_count
    unchanged, the pre-existing D43 behaviour."""
    meta = _base_meta(sample_count=99, requested_sample_count=100)
    meta_path = _write_capture(tmp_path, "plain_bad", meta, sample_count=99)
    with pytest.raises(InterruptedCaptureError, match="returned 99 samples, expected 100"):
        read_capture_result(meta_path)


def test_non_resampled_consistent_passes(tmp_path):
    meta = _base_meta(sample_count=100, requested_sample_count=100)
    meta_path = _write_capture(tmp_path, "plain_ok", meta, sample_count=100)
    result = read_capture_result(meta_path)
    assert result.sample_count == 100


def test_malformed_resample_ratio_raises(tmp_path):
    meta = _base_meta(sample_count=75, requested_sample_count=100, resample_ratio="not-a-ratio")
    meta_path = _write_capture(tmp_path, "malformed_ratio", meta, sample_count=75)
    with pytest.raises(MalformedSigMFError, match="cellscan:resample_ratio"):
        read_capture_result(meta_path)


def test_malformed_resample_ratio_non_positive_raises(tmp_path):
    meta = _base_meta(sample_count=75, requested_sample_count=100, resample_ratio="3/0")
    meta_path = _write_capture(tmp_path, "malformed_ratio_zero", meta, sample_count=75)
    with pytest.raises(MalformedSigMFError, match="cellscan:resample_ratio"):
        read_capture_result(meta_path)


def _run_resample_capture(tmp_path: Path, name: str, n_samples: int, up: int, down: int) -> tuple[Path, dict]:
    """Write a synthetic cf32 SigMF pair of n_samples samples and run the
    real tools/resample_capture.py on it via subprocess (not imported --
    it is a standalone script), to empirically verify its written sample
    count against the floor(N/down)*up claim this fix's comment makes."""
    rng = np.random.default_rng(0)
    iq = (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)).astype(np.complex64)
    src_meta_path = tmp_path / f"{name}.sigmf-meta"
    src_data_path = tmp_path / f"{name}.sigmf-data"
    iq.tofile(src_data_path)
    src_meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 30720000.0,
            "ota:actual_sample_rate_hz": 30720000.0,
            "ota:requested_sample_rate_hz": 30720000.0,
            "ota:actual_rate_verified": True,
            "ota:selected_decimation": "1 / 2",
            "ota:receiver_mode": "raw",
            "ota:sample_count": n_samples,
        },
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{
            "ota:quality_passed": True, "ota:dropped_sample_count": 0, "ota:stream_unstable": False,
        }],
    }
    src_meta_path.write_text(json.dumps(src_meta))

    proc = subprocess.run(
        [sys.executable, str(RESAMPLE_TOOL), str(src_meta_path), "--up", str(up), "--down", str(down)],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, f"resample_capture.py failed: {proc.stdout}\n{proc.stderr}"
    out_meta_path = tmp_path / f"{name}_rs{up}on{down}.sigmf-meta"
    out_meta = json.loads(out_meta_path.read_text())
    return out_meta_path, out_meta


@pytest.mark.parametrize("n_samples", [1000, 1003, 997])
def test_resample_capture_real_tool_matches_floor_formula(tmp_path, n_samples):
    """Empirically verify the floor(N/down)*up claim against the real
    tools/resample_capture.py, including N not evenly divisible by `down`
    (1003, 997) -- the exact case the fix's expected-count formula must get
    right, since ota:requested_sample_count is never guaranteed divisible by
    the resampler's `down`."""
    up, down = 3, 4
    out_meta_path, out_meta = _run_resample_capture(tmp_path, f"src{n_samples}", n_samples, up, down)
    written = out_meta["global"]["ota:sample_count"]
    expected = (n_samples // down) * up
    assert written == expected, (
        f"N={n_samples}: tool wrote {written} samples, floor(N/down)*up formula "
        f"predicts {expected}"
    )
    out_data_path = out_meta_path.with_suffix(".sigmf-data")
    actual_bytes = out_data_path.stat().st_size
    assert actual_bytes == written * BYTES_PER_SAMPLE

    # And read_capture_result() must accept the real tool's own output as
    # internally consistent, with requested_sample_count standing in for
    # the device-level request (the source capture's own count here).
    out_meta["global"]["ota:requested_sample_count"] = n_samples
    out_meta_path.write_text(json.dumps(out_meta))
    result = read_capture_result(out_meta_path)
    assert result.sample_count == written


def test_resample_capture_real_tool_spans_multiple_chunks(tmp_path):
    """CHUNK = 1<<22 = 4194304 samples per read in tools/resample_capture.py.
    One N just above that boundary, not evenly divisible by `down`, to
    exercise the overlap-add carry across a chunk boundary -- the case the
    fix's comment relies on ('each chunk's kept output tiles the previous
    chunk's exactly'). Kept modest (a few seconds of resample_poly on ~32
    MB) rather than a multi-chunk N, which would cost tens of seconds more
    for no additional coverage of the boundary logic."""
    n_samples = (1 << 22) + 4001  # one CHUNK plus a remainder, not a multiple of 4
    up, down = 3, 4
    out_meta_path, out_meta = _run_resample_capture(tmp_path, "src_multichunk", n_samples, up, down)
    written = out_meta["global"]["ota:sample_count"]
    expected = (n_samples // down) * up
    assert written == expected


# --- phase 2: null counters, capture_backend, provenance --------------------


def _write_meta(tmp_path, *, global_extra=None, ann_extra=None, drop_ann_keys=()):
    meta = json.loads((FIXTURES / "well_formed.sigmf-meta").read_text())
    meta["global"].update(global_extra or {})
    meta["annotations"][0].update(ann_extra or {})
    for key in drop_ann_keys:
        del meta["annotations"][0][key]
    path = tmp_path / "cap.sigmf-meta"
    path.write_text(json.dumps(meta))
    (tmp_path / "cap.sigmf-data").write_bytes(b"\x00" * 800)
    return path


def test_null_drops_and_stream_read_as_none(tmp_path):
    path = _write_meta(
        tmp_path, ann_extra={"ota:dropped_sample_count": None, "ota:stream_unstable": None}
    )
    result = read_capture_result(path)
    assert result.dropped_sample_count is None
    assert result.stream_unstable is None


@pytest.mark.parametrize("key", ["ota:dropped_sample_count", "ota:stream_unstable"])
def test_absent_counter_key_still_raises(tmp_path, key):
    path = _write_meta(tmp_path, drop_ann_keys=(key,))
    with pytest.raises(MalformedSigMFError, match=key):
        read_capture_result(path)


def test_capture_backend_default_and_explicit(tmp_path, sigmf_fixtures):
    assert read_capture_result(sigmf_fixtures / "well_formed.sigmf-meta").capture_backend == "ota"
    path = _write_meta(tmp_path, global_extra={"ota:capture_backend": "file"})
    assert read_capture_result(path).capture_backend == "file"


def test_provenance_none_for_device_shaped_meta(sigmf_fixtures):
    assert read_capture_provenance(sigmf_fixtures / "well_formed.sigmf-meta") is None


def test_provenance_for_imported_recording(tmp_path):
    path = _write_meta(
        tmp_path,
        global_extra={
            "ota:capture_backend": "file",
            "ota:actual_rate_evidence": "asserted by operator",
            "cellscan:import": {"source_name": "usrp_rec"},
            "cellscan:assertions": {"rate": "operator"},
        },
        ann_extra={"ota:dropped_sample_count": None, "ota:stream_unstable": None},
    )
    prov = read_capture_provenance(path)
    assert prov == {
        "backend": "file",
        "source_name": "usrp_rec",
        "rate_verified": True,
        "rate_evidence": "asserted by operator",
        "dropped_samples": "unknown",
        "stream_stability": "unknown",
        "assertions": {"rate": "operator"},
    }


def test_read_datatype(sigmf_fixtures):
    assert read_datatype(sigmf_fixtures / "well_formed.sigmf-meta") == "cf32_le"
