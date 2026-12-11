# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capability-driven survey geometry and OTA manifest compatibility; no radio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from cellscan.capture.registry import device_capabilities
from cellscan.survey import targeted
from cellscan.survey.hypotheses import SurveyBlock, hypotheses_for_block
from tools import survey_classify_capture, survey_sweep


OTA_RATES_HZ = (1.92e6, 3.84e6, 7.68e6, 15.36e6, 30.72e6, 61.44e6)
UHD_RATES_HZ = (1.92e6, 3.84e6, 7.68e6, 15.36e6, 30.72e6)


@pytest.mark.requires_ota_backend
def test_ota_capabilities_preserve_old_literals():
    caps = device_capabilities("ota")
    assert caps.survey_rate_ladder_hz == OTA_RATES_HZ
    assert caps.survey_gain_ladder_db == (55.0, 45.0, 30.0)
    assert caps.survey_hardware_passband_hz is None
    assert caps.survey_stage_e_gain_from_stage_c is False
    assert targeted.RATE_LADDER_HZ == OTA_RATES_HZ
    assert survey_sweep.GAIN_BACKOFF_LADDER_DB == caps.survey_gain_ladder_db
    assert survey_sweep.GAIN_BACKOFF_LADDER_DB == caps.survey_gain_ladder_db
    assert survey_classify_capture.GAIN_LADDER_DB == caps.survey_gain_ladder_db
    assert survey_sweep.GAIN_CEILING_DB == survey_classify_capture.GAIN_CEILING_DB == 55.0


@pytest.mark.parametrize("width,rate,passband,tune", [
    (0.1e6, 1.92e6, 1_537_500.0, 900_600_000.0),
    (1e6, 3.84e6, 3_075_000.0, 901_500_000.0),
    (3e6, 15.36e6, 12_300_000.0, 903_500_000.0),
    (5e6, 15.36e6, 12_300_000.0, 905_500_000.0),
    (11e6, 30.72e6, 24_600_000.0, 911_500_000.0),
    (24e6, 61.44e6, 49_200_000.0, 924_500_000.0),
])
@pytest.mark.requires_ota_backend
def test_ota_plan_matches_old_formula(width, rate, passband, tune):
    capture = targeted.plan_capture(2, 900e6, 900e6 + width)
    expected = dict(index=2, block_low_hz=900e6, block_high_hz=900e6 + width,
                    tune_hz=tune, sample_rate_hz=rate, passband_hz=passband)
    assert capture.to_manifest_dict() == expected
    assert asdict(capture) == {**expected, "dc_in_block": False}
    assert json.dumps(capture.to_manifest_dict()) == json.dumps(expected)


@pytest.fixture
def uhd_geometry(monkeypatch):
    monkeypatch.setattr(targeted, "USEFUL_BANDWIDTH_FRACTION", 0.8)
    return dict(ladder_hz=UHD_RATES_HZ, hardware_passband_hz=20e6)


@pytest.mark.parametrize("width,rate,passband,centred", [
    (5e6, 15.36e6, 12_288_000.0, False),
    (9e6, 30.72e6, 20e6, False),
    (9.6e6, 30.72e6, 20e6, True),
    (18e6, 30.72e6, 20e6, True),
    (20e6, 30.72e6, 20e6, True),
])
def test_uhd_offset_and_centred_windows(uhd_geometry, width, rate, passband, centred):
    capture = targeted.plan_capture(0, 900e6, 900e6 + width, **uhd_geometry)
    assert capture.sample_rate_hz == rate
    assert capture.passband_hz == passband
    assert capture.dc_in_block is centred
    assert capture.tune_hz == (900e6 + width / 2 if centred else 900e6 + width + 0.5e6)
    assert capture.covers(900e6) and capture.covers(900e6 + width)
    assert capture.to_manifest_dict().get("dc_in_block", False) is centred


def test_uhd_oversized_block_raises(uhd_geometry):
    with pytest.raises(targeted.TargetedPlanError):
        targeted.plan_capture(0, 900e6, 920.1e6, **uhd_geometry)


def test_uhd_widest_window_and_plan_captures(uhd_geometry):
    block = SurveyBlock(930e6, 948e6, 939e6, 20.0, 100, (0,))
    group = [h for h in hypotheses_for_block(block)
             if h.centre_hz == 939e6 and h.occupied_bandwidth_hz == 18e6]
    assert group
    maximum = targeted.max_plannable_block_width_hz(**uhd_geometry)
    assert maximum == 20e6
    assert targeted.split_for_capture(block, group, max_width_hz=maximum) == [(block, group)]
    assert targeted.plan_captures([block], **uhd_geometry)[0].dc_in_block


@pytest.mark.parametrize("centred", [False, True])
def test_manifest_path_emits_dc_only_when_true(tmp_path, centred):
    capture = targeted.plan_capture(0, 900e6, 901e6)
    outcome = survey_classify_capture.CaptureOutcome(
        **capture.to_manifest_dict(), kind="block", gain_db=55.0, gain_probe=[],
        capture_id="test", meta_path=None, data_path=None, quality_passed=False,
        reference_level_readback_dbm=None, reference_level_verified=None,
        rejection_reason=None, error="test", iq_bytes=0, elapsed_s=0.0,
        dc_in_block=centred,
    )
    path = tmp_path / "manifest.json"
    survey_classify_capture._write_manifest(
        path, session_id="test", outcomes=[outcome],
        completion_status="completed", started_utc="test",
    )
    record = json.loads(path.read_text())["captures"][0]
    expected = asdict(outcome)
    if not centred:
        del expected["dc_in_block"]
    assert record == expected


def test_uhd_backend_import_selects_ladders():
    code = """
from cellscan.capture.registry import device_capabilities
from cellscan.survey.targeted import RATE_LADDER_HZ, HARDWARE_PASSBAND_HZ
from tools.survey_classify_capture import GAIN_LADDER_DB, GAIN_CEILING_DB
from tools.survey_sweep import GAIN_BACKOFF_LADDER_DB, GAIN_CEILING_DB as SWEEP_CEILING
assert RATE_LADDER_HZ == (1.92e6, 3.84e6, 7.68e6, 15.36e6, 30.72e6)
assert GAIN_LADDER_DB == GAIN_BACKOFF_LADDER_DB == (38.0, 30.0, 20.0, 10.0)
assert GAIN_CEILING_DB == SWEEP_CEILING == 38.0
assert HARDWARE_PASSBAND_HZ == 20e6
assert device_capabilities().survey_stage_e_gain_from_stage_c is True
"""
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "CELLSCAN_CAPTURE_BACKEND": "uhd", "PYTHONPATH": "."})


@pytest.fixture
def stage_e_capture(tmp_path, monkeypatch, caplog):
    """Exercise request construction and metadata without opening a radio."""
    from tools import survey_dispatch_capture as dc

    monkeypatch.setattr(dc, "plan_recapture", lambda *args: SimpleNamespace(
        sample_rate_hz=30.72e6, dwell_s=0.25))
    monkeypatch.setattr(dc.disk_floor, "check_before_capture", lambda *a, **kw: None)
    monkeypatch.setattr(dc, "_decode_in_worker", lambda *a: {
        "error": None, "reports": [], "decode_s": 0.0,
    })
    caplog.set_level("INFO", logger=dc.logger.name)

    def run(backend, captures, *, index=99, bandwidth=24e6):
        monkeypatch.setattr(dc, "device_capabilities", lambda: device_capabilities(backend))
        (tmp_path / "manifest.json").write_text(json.dumps({
            "completion_status": "completed", "captures": captures,
        }))
        pool = dc.TechnologySessionPool(
            binary_path=None, session_id="test", output_root=tmp_path,
            stage_c_captures=dc._load_stage_c_manifest(tmp_path)["captures"],
        )
        requests = []
        meta = tmp_path / "test.sigmf-meta"

        def capture(request):
            requests.append(request)
            meta.write_text(json.dumps({"global": {"uhd:requested_gain_db": request.gain_db}}))
            return SimpleNamespace(
                meta_path=meta, data_path=tmp_path / "test.sigmf-data",
                requested_dwell_s=None, capture_elapsed_s=None,
            )

        monkeypatch.setattr(pool, "capture", capture)
        dc._capture_and_decode(
            technology="lte", centre_hz=940e6, bandwidth_hz=bandwidth,
            capture_index=index, capturer=pool, output_root=tmp_path,
            session_id="test", keep_iq=True,
        )
        return requests[0], json.loads(meta.read_text())["global"]

    return run


def _stage_c_capture(gain, *, index=0, tune=940e6, passband=20e6):
    return dict(index=index, tune_hz=tune, passband_hz=passband, gain_db=gain)


def test_stage_e_gain_from_covering_manifest_capture(stage_e_capture, caplog):
    request, record = stage_e_capture("uhd", [_stage_c_capture(30)])
    assert request.gain_db == record["uhd:requested_gain_db"] == 30
    assert record["gain_source"] == "stage_c"
    assert "gain 30.0 dB from stage_c" in caplog.text


def test_stage_e_gain_lowest_of_two_covering_captures(stage_e_capture):
    request, record = stage_e_capture("uhd", [
        _stage_c_capture(30), _stage_c_capture(10, index=1, tune=945e6),
    ])
    assert request.gain_db == 10
    assert record["gain_source"] == "stage_c"


def test_stage_e_gain_uses_candidate_block_index(stage_e_capture):
    request, _ = stage_e_capture("uhd", [
        _stage_c_capture(30, index=7), _stage_c_capture(10, index=1),
    ], index=7)
    assert request.gain_db == 30


@pytest.mark.parametrize("captures", [
    [], [_stage_c_capture(10, tune=960e6)], [_stage_c_capture(None)],
])
def test_stage_e_gain_falls_back_to_table(stage_e_capture, captures, caplog):
    from tools import survey_dispatch_capture as dc

    request, record = stage_e_capture("uhd", captures)
    assert request.gain_db == dc._DEFAULT_TECHNOLOGY_GAIN_DB
    assert record["gain_source"] == "table"
    assert "dB from table" in caplog.text


@pytest.mark.requires_ota_backend
def test_stage_e_ota_ignores_manifest_and_preserves_metadata(stage_e_capture, caplog):
    from tools import survey_dispatch_capture as dc

    # Malformed entries would fail if the OTA path examined the manifest.
    request, record = stage_e_capture("ota", [{"gain_db": 10}])
    assert request.gain_db == dc._DEFAULT_TECHNOLOGY_GAIN_DB
    expected = {"uhd:requested_gain_db": dc._DEFAULT_TECHNOLOGY_GAIN_DB}
    assert json.dumps(record) == json.dumps(expected)
    assert "gain_source" not in record
    assert "dB from" not in caplog.text


@pytest.mark.parametrize("backend,expected", [
    ("uhd", 20e6),
    pytest.param("ota", 24e6, marks=pytest.mark.requires_ota_backend),
])
def test_stage_e_hardware_bandwidth_cap_preserves_rate(stage_e_capture, backend, expected):
    request, _ = stage_e_capture(backend, [])
    assert request.bandwidth_hz == expected
    assert request.sample_rate_hz == 30.72e6


@pytest.mark.parametrize("status", ["in_progress", None])
def test_stage_e_refuses_incomplete_uhd_manifest(tmp_path, monkeypatch, caplog, status):
    from tools import survey_dispatch_capture as dc

    monkeypatch.setattr(dc, "device_capabilities", lambda: device_capabilities("uhd"))
    monkeypatch.setattr(dc, "_register_all", lambda *a: None)
    monkeypatch.setattr(dc, "_productive_blocks", lambda *a: [])
    (tmp_path / "manifest.json").write_text(json.dumps({
        "completion_status": status, "captures": [_stage_c_capture(30)],
    }))

    def no_capture(*a, **kw):
        pytest.fail("incomplete manifest reached capture setup")

    monkeypatch.setattr(dc, "TechnologySessionPool", no_capture)
    rc = dc.main([
        "--scores", str(tmp_path / "scores.jsonl"), "--masks-dir", str(tmp_path),
        "--session-dir", str(tmp_path), "--sweep-id", "test",
    ], row_batches=[])
    assert rc == 2
    assert "Stage C capture manifest is incomplete" in caplog.text


def _profile(siblings):
    from cellscan.survey.host_profile import detect_host
    from dataclasses import replace
    return replace(detect_host(), core_siblings=siblings)


def test_radio_reservation_takes_hyperthreaded_cores_clear_of_the_guard():
    from cellscan.survey.host_profile import radio_cpu_reservation
    siblings = tuple((2 * i, 2 * i + 1) for i in range(8)) + tuple((i,) for i in range(16, 32))
    radio, reserved = radio_cpu_reservation(_profile(siblings), avoid=frozenset({0, 1, 2, 3}))
    assert radio == (8, 10, 12, 14)
    assert reserved == frozenset(range(8, 16))


def test_radio_reservation_is_smaller_on_a_six_core_host_and_empty_below_it():
    from cellscan.survey.host_profile import radio_cpu_reservation
    six = tuple((i, i + 6) for i in range(6))
    assert radio_cpu_reservation(_profile(six))[0] == (4, 5)
    assert radio_cpu_reservation(_profile(six[:4])) == ((), frozenset())
    assert radio_cpu_reservation(_profile(None)) == ((), frozenset())


@pytest.mark.requires_ota_backend
def test_only_uhd_reserves_radio_cpus():
    from cellscan.capture.registry import device_capabilities
    assert device_capabilities("uhd").survey_reserve_radio_cpus
    assert not device_capabilities("ota").survey_reserve_radio_cpus
