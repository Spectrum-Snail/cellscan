# SPDX-License-Identifier: AGPL-3.0-or-later
"""File-input CLI wiring with synthetic recordings and fake decoder plugins."""

from __future__ import annotations

import dataclasses
import json
import logging
import struct
from types import SimpleNamespace

import pytest

import cellscan.cli as cli
from cellscan.capture.base import CaptureError
from cellscan.capture.sigmf import read_capture_result
from cellscan.capture.sigmf_import import import_recording
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport
from cellscan.model.operators import OperatorTable
from cellscan.report import _cell_line, _fetch_cell_rows
from cellscan.store import import_report, open_store


# Rates declared by the plugins for these requests: LTE 5 MHz, GSM, WCDMA,
# and NR without SIB1. No decoder binary or receiver is invoked.
CASES = [
    ("lte", 1_845_000_000, 7_680_000, ["--band", "3", "--bandwidth", "5000000"]),
    ("gsm", 948_000_000, 1_920_000, ["--band", "GSM-900"]),
    ("wcdma", 2_140_000_000, 7_680_000, ["--band", "1"]),
    ("nr", 2_660_550_000, 15_360_000, []),
]


def _source(tmp_path, rate, centre):
    meta = tmp_path / "source.sigmf-meta"
    meta.write_text(json.dumps({
        "global": {"core:datatype": "cf32_le", "core:sample_rate": rate},
        "captures": [{"core:sample_start": 0, "core:frequency": centre,
                      "core:datetime": "2026-10-01T00:00:00Z"}],
        "annotations": [],
    }))
    meta.with_suffix(".sigmf-data").write_bytes(struct.pack("<ff", 0.1, -0.1) * 1024)
    return meta


def _report(technology="lte", source="sigmf:test"):
    return CellReport(
        schema_version=SCHEMA_VERSION, technology=technology,
        timestamp_utc="2026-10-01T00:00:00Z", centre_freq_hz=1_845_000_000,
        bandwidth_hz=None, arfcn=None, band=None, cell_id=None, pci=1,
        plmn=None, tac_lac=None, rssi_dbm=None, rsrp_dbm=None, rsrq_db=None,
        snr_db=None, decoder="fake@test", source=source, confidence="partial",
        extra={"preserved": True},
    )


def _fake_plugin(monkeypatch, technology, rate):
    decoded = []

    def decode(capture):
        assert capture.data_path.is_file()
        decoded.append(capture)
        return [_report(technology, "sigmf:" + capture.meta_path.stem)]

    plugin = SimpleNamespace(required_sample_rate=lambda bandwidth: rate, decode=decode)
    monkeypatch.setattr(cli, "get_plugin", lambda name: plugin)
    monkeypatch.setattr(cli, f"register_{technology}_plugin", lambda **kwargs: None)
    return decoded


def _argv(tmp_path, technology, centre, flags):
    return [technology, "--centre-freq", str(centre), *flags,
            "--duration", "0.00001", "--capture-id", "scan",
            "--output-root", str(tmp_path / "captures"),
            "--output", str(tmp_path / "reports.jsonl"),
            "--sqlite-output", str(tmp_path / "reports.sqlite3")]


@pytest.mark.parametrize("technology,centre,rate,flags", CASES)
def test_no_input_opens_default_without_arguments(tmp_path, monkeypatch, technology, centre, rate, flags):
    decoded = _fake_plugin(monkeypatch, technology, rate)
    calls = []

    def open_default(*args, **kwargs):
        calls.append((args, kwargs))

        def capture(request):
            raise CaptureError("synthetic stop before acquisition")

        return SimpleNamespace(capture=capture)

    monkeypatch.setattr(cli, "open_capturer", open_default)
    assert cli.main(_argv(tmp_path, technology, centre, flags)) == 1
    assert calls == [((), {})]
    assert decoded == []


@pytest.mark.parametrize("technology,centre,rate,flags", CASES)
@pytest.mark.parametrize("outcome", ["success", "unverified", "wrong-rate"])
def test_file_decode_and_rejection_preserve_sources(
    tmp_path, monkeypatch, caplog, technology, centre, rate, flags, outcome,
):
    recording_rate = rate + 100 if outcome == "wrong-rate" else rate
    source = _source(tmp_path, recording_rate, centre)
    recording = import_recording(
        source, tmp_path / "imported",
        assert_sample_rate_hz=None if outcome == "unverified" else recording_rate,
    )
    paths = [source, source.with_suffix(".sigmf-data"), recording.meta_path, recording.data_path]
    original = [path.read_bytes() for path in paths]
    decoded = _fake_plugin(monkeypatch, technology, rate)
    calls = []
    real_open = cli.open_capturer

    def open_file(*args, **kwargs):
        calls.append((args, kwargs))
        return real_open(*args, **kwargs)

    monkeypatch.setattr(cli, "open_capturer", open_file)
    # Exercise both accepted input suffixes through the real file backend.
    input_path = recording.data_path if technology == "gsm" else recording.meta_path
    argv = _argv(tmp_path, technology, centre, flags) + ["--input", str(input_path)]
    with caplog.at_level(logging.WARNING):
        assert cli.main(argv) == (0 if outcome == "success" else 1)
    assert calls == [(("file",), {"input_path": input_path})]
    assert [path.read_bytes() for path in paths] == original
    staged_meta = tmp_path / "captures/file_input/scan.sigmf-meta"
    assert json.loads(staged_meta.read_text())["global"]["cellscan:iq_deleted"]
    assert not staged_meta.with_suffix(".sigmf-data").is_symlink()
    if outcome == "success":
        assert len(decoded) == 1
        assert decoded[0].meta_path == staged_meta
        report = json.loads((tmp_path / "reports.jsonl").read_text())
        assert report["source"].startswith("file:")
        assert report["extra"]["preserved"] is True
        provenance = report["extra"]["capture_provenance"]
        assert provenance["dropped_samples"] == "unknown"
        assert provenance["rate_verified"] is True
        assert "operator assertion" in caplog.text
        assert "dropped samples: unknown" in caplog.text
        assert "no evidence of absence" in caplog.text
    else:
        assert decoded == []
        assert not (tmp_path / "reports.jsonl").exists()
        if outcome == "unverified":
            assert "ota:actual_rate_verified" in caplog.text
        else:
            assert f"recording rate {recording_rate:g} Hz is not the {rate:g} Hz" in caplog.text
            assert "cellscan does not resample recordings" in caplog.text


@pytest.mark.parametrize("verified", [False, True])
def test_import_sigmf_success_and_unverified_warning(tmp_path, caplog, verified):
    source = _source(tmp_path, 1_920_000, 948_000_000)
    argv = ["import-sigmf", str(source), "--output-dir", str(tmp_path / "imported"),
            "--stem", "prepared", "--assert-centre-freq", "948000000",
            "--assert-datetime", "2026-10-01T00:00:00Z", "-v"]
    if verified:
        argv += ["--assert-sample-rate", "1920000"]
    with caplog.at_level(logging.INFO):
        assert cli.main(argv) == 0
    meta = tmp_path / "imported/prepared.sigmf-meta"
    assert read_capture_result(meta).rate_verified is verified
    assert str(meta) in caplog.text
    assert str(meta.with_suffix(".sigmf-data")) in caplog.text
    assert ("until re-imported with --assert-sample-rate" in caplog.text) is not verified


def test_import_sigmf_refusal(tmp_path, caplog):
    source = _source(tmp_path, 1_920_000, 948_000_000)
    assert cli.main(["import-sigmf", str(source), "--output-dir", str(tmp_path / "imported"),
                     "--assert-sample-rate", "123"]) == 1
    assert "disagrees" in caplog.text
    assert not (tmp_path / "imported").exists()


def test_annotation_warns_for_empty_reports_and_preserves_live_reports(tmp_path, caplog):
    source = _source(tmp_path, 1_920_000, 948_000_000)
    recording = import_recording(source, tmp_path / "imported", assert_sample_rate_hz=1_920_000)
    capture = read_capture_result(recording.meta_path)
    with caplog.at_level(logging.WARNING):
        assert cli._annotate_file_reports([], capture) == []
    assert "no evidence of absence" in caplog.text
    metadata = json.loads(recording.meta_path.read_text())
    del metadata["global"]["ota:capture_backend"]
    recording.meta_path.write_text(json.dumps(metadata))
    reports = [_report()]
    caplog.clear()
    assert cli._annotate_file_reports(reports, capture) is reports
    assert not caplog.records


def test_report_recording_marker_and_unchanged_sigmf_output(tmp_path, monkeypatch, capsys):
    database = tmp_path / "store.sqlite3"
    operators = OperatorTable(revision="", source="test", entries={})
    monkeypatch.setattr(cli, "load_operators", lambda path: operators)
    conn = open_store(database)
    try:
        import_report(conn, _report())
        row = _fetch_cell_rows(conn)[0]
        # Exact pre-file-input rendering for a traditional SigMF observation.
        expected_line = (
            "      (weak key, no cell_id)   1845.00 MHz  band ?       bw ?  PCI 1                 "
            "confidence=partial    obs=1  first=2026-10-01T00:00:00Z  last=2026-10-01T00:00:00Z"
        )
        assert _cell_line(row) == expected_line.replace("(weak key", f"({row.key_kind} key")
        argv = ["report", "--sqlite-output", str(database)]
        assert cli.main(argv) == 0
        baseline = capsys.readouterr().out
        assert "obs from a recording" not in baseline
        conn.execute("UPDATE observations SET source = 'sigmf:other'")
        conn.commit()
        assert cli.main(argv) == 0
        assert capsys.readouterr().out == baseline
        import_report(conn, dataclasses.replace(_report(), source="file:recording"))
        assert cli.main(argv) == 0
        text = capsys.readouterr().out
        assert "  [1 of 2 obs from a recording: rate operator-asserted, drops not measured by cellscan]" in text
    finally:
        conn.close()


def test_survey_has_no_input_argument(capsys):
    parser = cli.build_parser()
    assert not hasattr(parser.parse_args(["survey"]), "input")
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["survey", "--input", "recording.sigmf-meta"])
    assert exc.value.code == 2
    assert "unrecognized arguments: --input" in capsys.readouterr().err


def test_lte_help_and_required_centre_frequency(capsys):
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["lte", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--centre-freq CENTRE_FREQ" in help_text
    assert "[--centre-freq" not in help_text
    assert "cellscan import-sigmf" in help_text
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["lte", "--band", "3", "--bandwidth", "5000000"])
    assert exc.value.code == 2
    assert "required: --centre-freq" in capsys.readouterr().err


def test_live_non_ota_backend_keeps_sigmf_source_and_no_absence_warning(tmp_path, caplog):
    source = _source(tmp_path, 1_920_000, 948_000_000)
    recording = import_recording(source, tmp_path / "imported", assert_sample_rate_hz=1_920_000)
    metadata = json.loads(recording.meta_path.read_text())
    metadata["global"]["ota:capture_backend"] = "uhd"
    recording.meta_path.write_text(json.dumps(metadata))
    capture = read_capture_result(recording.meta_path)
    assert capture.capture_backend == "uhd"
    report = dataclasses.replace(_report(), source="sigmf:cap")
    with caplog.at_level(logging.WARNING):
        out = cli._annotate_file_reports([report], capture)
        assert cli._annotate_file_reports([], capture) == []
    assert out[0].source == "sigmf:cap"
    assert out[0].extra["capture_provenance"]["backend"] == "uhd"
    assert "no evidence of absence" not in caplog.text


def test_recording_backend_still_rewrites_source_and_warns(tmp_path, caplog):
    source = _source(tmp_path, 1_920_000, 948_000_000)
    recording = import_recording(source, tmp_path / "imported", assert_sample_rate_hz=1_920_000)
    capture = read_capture_result(recording.meta_path)
    with caplog.at_level(logging.WARNING):
        out = cli._annotate_file_reports([dataclasses.replace(_report(), source="sigmf:cap")], capture)
    assert out[0].source == "file:cap"
    assert "no evidence of absence" in caplog.text
