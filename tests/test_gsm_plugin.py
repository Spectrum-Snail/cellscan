# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/gsm/plugin.py.

No hardware: cellscan.decoders.gsm.plugin.run_grgsm_decode is monkeypatched.
What's under test is required_sample_rate()'s fixed 1.92 MS/s (docs/ROADMAP.md
M10), and decode() wiring the capture's own metadata (timestamp, centre
frequency, RSSI) plus the runner's text blob into build_cell_report()
correctly -- mirroring tests/test_lte_plugin.py's approach for the LTE
plugin.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cellscan.decoders.gsm.plugin as plugin_module
from cellscan.capture.base import CaptureResult
from cellscan.decoders.gsm.plugin import GsmPlugin

# Synthetic BCCH decode (tests/gsm_si_packer.py): MCC 001, MNC 01, LAC 0x0101, CI 0x0102.
SPIKE_LOG = (Path(__file__).parent / "data" / "grgsm_bcch_si3.log").read_text()


def _capture_result(data_path: Path, *, with_rssi: bool = False) -> CaptureResult:
    meta_path = data_path.with_suffix(".sigmf-meta")
    meta: dict = {
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 945_800_000.0}],
    }
    if with_rssi:
        meta["global"] = {"ota:reference_level_readback_dbm": -18.0}
        meta["annotations"] = [{"ota:rms_dbfs": -49.5}]
    meta_path.write_text(json.dumps(meta))
    return CaptureResult(
        data_path=data_path,
        meta_path=meta_path,
        requested_rate_hz=1_920_000.0,
        actual_rate_hz=1_920_000.0,
        rate_verified=True,
        decimation="1 / 32",
        actual_centre_hz=945_800_000.0,
        sample_count=38_400_000,
        quality_passed=True,
        dropped_sample_count=0,
        stream_unstable=False,
        reference_level_readback_dbm=0.0,
        reference_level_verified=True,
    )


def test_required_sample_rate_is_fixed_regardless_of_bandwidth_argument():
    plugin = GsmPlugin()
    assert plugin.required_sample_rate(200_000.0) == 1_920_000.0
    assert plugin.required_sample_rate(999.0) == 1_920_000.0  # ignored, not consulted


def test_decode_returns_one_decoded_report(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    capture = _capture_result(data_path, with_rssi=True)

    calls = {}

    def fake_run_grgsm_decode(data_path_arg, centre_freq_hz, sample_rate_hz):
        calls["data_path"] = data_path_arg
        calls["centre_freq_hz"] = centre_freq_hz
        calls["sample_rate_hz"] = sample_rate_hz
        return SPIKE_LOG

    monkeypatch.setattr(plugin_module, "run_grgsm_decode", fake_run_grgsm_decode)

    reports = GsmPlugin().decode(capture)

    assert calls["data_path"] == capture.data_path
    assert calls["centre_freq_hz"] == capture.actual_centre_hz
    assert calls["sample_rate_hz"] == capture.actual_rate_hz

    assert len(reports) == 1
    report = reports[0]
    assert report.technology == "gsm"
    assert report.timestamp_utc == "2000-01-01T00:00:00Z"
    assert report.source == f"sigmf:{capture.data_path.stem}"
    assert report.decoder == plugin_module._DECODER_VERSION
    assert report.confidence == "decoded"
    assert report.plmn is not None
    assert report.plmn.mcc == "001"
    assert report.plmn.mnc == "01"
    assert report.cell_id == "257-258"
    assert report.rssi_dbm == pytest.approx(-67.5)
    assert report.extra["power_calibrated"] is False


def test_decode_returns_unverified_when_nothing_decoded(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    capture = _capture_result(data_path)

    monkeypatch.setattr(plugin_module, "run_grgsm_decode", lambda *a: "")

    reports = GsmPlugin().decode(capture)
    assert len(reports) == 1
    assert reports[0].confidence == "unverified"
    assert reports[0].plmn is None
