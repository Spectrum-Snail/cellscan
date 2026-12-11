# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``file`` capture backend, with synthetic recordings written to tmp_path."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pytest

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.registry import device_capabilities, open_capturer, open_session
from cellscan.capture.retention import delete_all_iq, purge
from cellscan.capture.sigmf import read_capture_result

RATE = 1_920_000.0
CENTRE = 1_845_000_000.0
N = 1000


def _write_recording(
    directory: Path, name: str = "rec", *, rate: float = RATE, centre: float = CENTRE,
    datatype: str = "cf32_le", verified: bool = True, quality: bool = True,
    drops=None, unstable=None, mode: str = "file", n: int = N,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    iq = (np.arange(n) + 1j * np.arange(n)).astype("<c8")
    (directory / f"{name}.sigmf-data").write_bytes(iq.tobytes())
    meta = {
        "global": {
            "core:datatype": datatype,
            "core:sample_rate": rate,
            "ota:actual_sample_rate_hz": rate,
            "ota:requested_sample_rate_hz": rate,
            "ota:actual_rate_verified": verified,
            "ota:selected_decimation": "n/a",
            "ota:receiver_mode": mode,
            "ota:sample_count": n,
            "ota:capture_backend": "file",
        },
        "captures": [{"core:datetime": "2026-10-31T00:00:00Z", "core:frequency": centre}],
        "annotations": [{
            "ota:quality_passed": quality,
            "ota:dropped_sample_count": drops,
            "ota:stream_unstable": unstable,
        }],
    }
    (directory / f"{name}.sigmf-meta").write_text(json.dumps(meta))
    return directory / f"{name}.sigmf-meta"


def _request(tmp_path: Path, *, capture_id: str = "cap1", duration_s: float = 0.0001,
             rate: float = RATE, centre: float = CENTRE) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=centre, bandwidth_hz=1.4e6, sample_rate_hz=rate,
        duration_s=duration_s, gain_db=0.0, band="3", antenna="default",
        environment="indoor", session_id="s", location_id="l", capture_id=capture_id,
        output_root=tmp_path / "out", technology="lte",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_happy_path(tmp_path):
    meta = _write_recording(tmp_path / "src")
    result = open_capturer("file", input_path=meta).capture(_request(tmp_path))
    staging = tmp_path / "out" / "file_input"
    assert result.meta_path == staging / "cap1.sigmf-meta"
    assert result.data_path == staging / "cap1.sigmf-data"
    assert result.data_path.is_symlink()
    assert not result.meta_path.is_symlink()
    assert result.capture_backend == "file"
    assert result.dropped_sample_count is None and result.stream_unstable is None
    assert read_capture_result(result.meta_path).sample_count == N


def test_accepts_data_path(tmp_path):
    _write_recording(tmp_path / "src")
    result = open_capturer("file", input_path=tmp_path / "src" / "rec.sigmf-data").capture(
        _request(tmp_path)
    )
    assert result.sample_count == N


def test_rejections_reported_together_on_staged_paths(tmp_path):
    meta = _write_recording(
        tmp_path / "src", datatype="ci16_le", verified=False, quality=False,
        drops=5, unstable=True, rate=3.84e6, centre=800e6,
    )
    with pytest.raises(CaptureRejected) as exc:
        open_capturer("file", input_path=meta).capture(_request(tmp_path))
    msg = str(exc.value)
    for text in (
        "ota:actual_rate_verified is false", "ota:quality_passed is false",
        "ota:dropped_sample_count is 5", "ota:stream_unstable is true",
        "core:datatype is 'ci16_le'", "does not resample recordings",
        "disagrees with the requested",
    ):
        assert text in msg
    staging = tmp_path / "out" / "file_input"
    assert exc.value.result.meta_path == staging / "cap1.sigmf-meta"
    assert exc.value.result.data_path == staging / "cap1.sigmf-data"


def test_third_party_meta_names_import_sigmf_and_stages_nothing(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "ext.sigmf-data").write_bytes(b"\x00" * 80)
    (src / "ext.sigmf-meta").write_text(json.dumps({
        "global": {"core:datatype": "cf32_le", "core:sample_rate": RATE},
        "captures": [{"core:frequency": CENTRE}],
        "annotations": [],
    }))
    with pytest.raises(CaptureError, match="import-sigmf"):
        open_capturer("file", input_path=src / "ext.sigmf-meta").capture(_request(tmp_path))
    staging = tmp_path / "out" / "file_input"
    assert list(staging.glob("*")) == []


def test_missing_input_and_none(tmp_path):
    with pytest.raises(CaptureError, match="--input"):
        open_capturer("file").capture(_request(tmp_path))
    with pytest.raises(CaptureError):
        open_capturer("file", input_path=tmp_path / "nope.sigmf-meta").capture(_request(tmp_path))
    meta = _write_recording(tmp_path / "src")
    meta.with_suffix(".sigmf-data").unlink()
    with pytest.raises(CaptureError):
        open_capturer("file", input_path=meta).capture(_request(tmp_path))


def test_bad_suffix_and_bad_capture_id(tmp_path):
    _write_recording(tmp_path / "src")
    with pytest.raises(CaptureError, match="sigmf-meta"):
        open_capturer("file", input_path=tmp_path / "src" / "rec.txt").capture(_request(tmp_path))
    with pytest.raises(CaptureError, match="capture_id"):
        open_capturer("file", input_path=tmp_path / "src" / "rec.sigmf-meta").capture(
            _request(tmp_path, capture_id="bad/id")
        )


def test_existing_destination_refused(tmp_path):
    meta = _write_recording(tmp_path / "src")
    capturer = open_capturer("file", input_path=meta)
    capturer.capture(_request(tmp_path))
    with pytest.raises(CaptureError, match="already exists"):
        capturer.capture(_request(tmp_path))


def test_short_recording_warns(tmp_path, caplog):
    meta = _write_recording(tmp_path / "src")
    with caplog.at_level(logging.WARNING, logger="cellscan.capture.file_runner"):
        open_capturer("file", input_path=meta).capture(_request(tmp_path, duration_s=5.0))
    assert any("shorter than" in r.message for r in caplog.records)


def test_retention_cannot_reach_source(tmp_path):
    """CRITICAL: delete_all_iq and purge on the staged paths must leave the
    operator's source recording byte-identical and present."""
    meta = _write_recording(tmp_path / "src")
    data = meta.with_suffix(".sigmf-data")
    before = (_sha(meta), _sha(data))
    result = open_capturer("file", input_path=meta).capture(_request(tmp_path))

    assert delete_all_iq([result.meta_path]) == N * 8
    assert not result.data_path.exists() and not result.data_path.is_symlink()
    assert meta.is_file() and data.is_file()
    assert (_sha(meta), _sha(data)) == before

    # Stage a second one and run the sweeping purge over the output root.
    open_capturer("file", input_path=meta).capture(_request(tmp_path, capture_id="cap2"))
    purge(tmp_path / "out")
    assert meta.is_file() and data.is_file()
    assert (_sha(meta), _sha(data)) == before


def test_open_session_file_raises_naming_survey():
    with pytest.raises(ValueError, match="survey"):
        open_session("file")


@pytest.mark.requires_ota_backend
def test_file_capabilities_via_registry():
    caps = device_capabilities("file")
    assert caps.is_recording is True
    assert caps.required_receiver_mode is None
    assert device_capabilities("ota").is_recording is False
