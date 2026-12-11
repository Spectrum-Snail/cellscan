# SPDX-License-Identifier: AGPL-3.0-or-later
"""`cellscan nr` and `cellscan survey --nr-sib1` wiring (M14, D83). No hardware: the capturer and the
plugin registry are mocked, as are Stage 0 to E for the survey forwarding test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cellscan.cli as cli
from cellscan.capture.base import CaptureResult
from cellscan.model.cell_report import CellReport, Plmn
from cellscan.model.nr_constants import NR_SIB1_CAPTURE_RATE_HZ
from tests.test_cli import (  # noqa: F401  (autouse fixtures + the survey stub)
    _lte_helper_present,
    _patch_through_stage_c,
)

pytestmark = pytest.mark.usefixtures("_thermal_safety_isolated")


def test_parser_defaults():
    args = cli.build_parser().parse_args(["nr", "--centre-freq", "2659.35e6"])
    assert args.sib1 is True and args.scs is None and args.centre_freq == 2659.35e6
    off = cli.build_parser().parse_args(["nr", "--centre-freq", "1", "--no-sib1", "--scs", "15"])
    assert off.sib1 is False and off.scs == 15
    survey = cli.build_parser().parse_args(["survey"])
    assert survey.nr_sib1 is False
    assert cli.build_parser().parse_args(["survey", "--nr-sib1"]).nr_sib1 is True
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["nr", "--centre-freq", "1", "--scs", "60"])


class _FakePlugin:
    def __init__(self, sib1: bool):
        self.sib1 = sib1

    def required_sample_rate(self, bandwidth_hz):
        return NR_SIB1_CAPTURE_RATE_HZ if self.sib1 else 15_360_000.0

    def required_dwell_s(self, bandwidth_hz):
        return 5.0

    def decode(self, capture):
        return [CellReport(
            schema_version="1.0", technology="nr", timestamp_utc="2026-10-11T09:00:00Z",
            centre_freq_hz=capture.actual_centre_hz, bandwidth_hz=None, arfcn=None, band=None,
            cell_id="0x001234501", pci=257, plmn=Plmn("001", "01"), tac_lac=100,
            rssi_dbm=None, rsrp_dbm=None, rsrq_db=None, snr_db=None, decoder="test",
            source="sigmf:fake", confidence="decoded", extra={"sib1": {"status": "decoded"}},
        )]


@pytest.mark.parametrize("flags, sib1, scs", [([], True, None), (["--no-sib1"], False, None), (["--scs", "30"], True, 30)])
def test_nr_command_captures_at_the_plugin_rate_and_stores_the_report(tmp_path, monkeypatch, flags, sib1, scs):
    registered: dict = {}
    requests: list = []

    def fake_register(**kw):
        registered.update(kw)

    class FakeCapturer:
        def capture(self, request):
            requests.append(request)
            data = tmp_path / "cap.sigmf-data"
            data.write_bytes(b"")
            meta = tmp_path / "cap.sigmf-meta"
            meta.write_text(json.dumps({}))
            return CaptureResult(
                data_path=data, meta_path=meta, requested_rate_hz=request.sample_rate_hz,
                actual_rate_hz=request.sample_rate_hz, rate_verified=True, decimation="1 / 1",
                actual_centre_hz=request.centre_freq_hz, sample_count=0, quality_passed=True,
                dropped_sample_count=0, stream_unstable=False, reference_level_readback_dbm=0.0,
                reference_level_verified=True,
            )

    monkeypatch.setattr(cli, "register_nr_plugin", fake_register)
    monkeypatch.setattr(cli, "get_plugin", lambda tech: _FakePlugin(registered["sib1"]))
    monkeypatch.setattr(cli, "open_capturer", FakeCapturer)
    monkeypatch.setattr(cli, "_delete_capture_iq", lambda meta_path, keep: None)

    out = tmp_path / "o.jsonl"
    db = tmp_path / "o.sqlite3"
    rc = cli.main([
        "nr", "--centre-freq", "2659.35e6", *flags, "--output", str(out), "--sqlite-output", str(db),
        "--output-root", str(tmp_path / "root"),
    ])
    assert rc == 0
    assert registered == {"sib1": sib1, "scs_khz": scs}
    [request] = requests
    assert request.technology == "nr" and request.centre_freq_hz == 2659.35e6
    assert request.sample_rate_hz == (NR_SIB1_CAPTURE_RATE_HZ if sib1 else 15_360_000.0)
    assert request.duration_s == 5.0
    row = json.loads(out.read_text().splitlines()[0])
    assert row["cell_id"] == "0x001234501" and row["plmn"] == {"mcc": "001", "mnc": "01"} and row["tac_lac"] == 100
    assert db.is_file()


@pytest.mark.parametrize("extra, expected", [([], "--no-nr-sib1"), (["--nr-sib1"], "--nr-sib1")])
def test_survey_forwards_nr_sib1_explicitly_to_stage_e(tmp_path, monkeypatch, extra, expected):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    import tools.survey_dispatch_capture as dispatch_capture_tool

    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "SIB1_FWD_TEST", *extra])
    cli._run_survey(args)
    assert argvs, "dispatch never ran"
    assert expected in argvs[0]
    assert ("--no-nr-sib1" in argvs[0]) == (expected == "--no-nr-sib1")
