# SPDX-License-Identifier: AGPL-3.0-or-later
"""GSM run artifact retention and parser tests with synthetic stdout and stderr."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import cellscan.decoders.gsm.plugin as plugin_module
from cellscan.decoders.gsm import grgsm_runner
from cellscan.decoders.gsm.grgsm_runner import (
    ARTIFACT_MAX_BYTES,
    GrgsmOutput,
    run_grgsm_decode,
    write_run_artifacts,
)
from cellscan.decoders.gsm.parsers import build_cell_report, parse_output_counters
from cellscan.decoders.gsm.plugin import GsmPlugin
from tests.test_gsm_plugin import _capture_result

DATA = Path(__file__).parent / "data"


def _fixture(name: str) -> str:
    return (DATA / f"grgsm_{name}").read_text()


def test_counters_empty_output():
    c = parse_output_counters(_fixture("empty.stdout.txt"))
    assert c["n_output_lines"] == 0
    assert c["n_message_frames"] == 0
    assert c["n_rr_frames"] == 0
    assert c["rr_message_types"] == {}
    assert c["n_si3_frames"] == 0


def test_counters_seventeen_rr_frames_no_si3():
    c = parse_output_counters(_fixture("17_rr_frames_no_si3.stdout.txt"))
    assert c["n_message_frames"] == 17
    assert c["n_rr_frames"] == 17
    assert c["n_non_rr_frames"] == 0
    assert c["n_unparsed_lines"] == 0
    assert c["n_si3_frames"] == 0
    assert c["rr_message_types"] == {"0x00": 1, "0x19": 1, "0x21": 5, "0x22": 5, "0x24": 5}


def test_counters_with_si3():
    c = parse_output_counters(_fixture("42_frames_one_si3.stdout.txt"))
    assert (c["n_message_frames"], c["n_rr_frames"], c["n_non_rr_frames"]) == (42, 35, 7)
    assert c["n_si3_frames"] == 1
    assert c["rr_message_types"]["0x1b"] == 1


def test_counters_without_si3():
    c = parse_output_counters(_fixture("24_frames_no_si3.stdout.txt"))
    assert (c["n_message_frames"], c["n_rr_frames"]) == (24, 18)
    assert c["n_si3_frames"] == 0


def test_counters_non_rr_line_only():
    c = parse_output_counters(_fixture("one_non_rr_line.stdout.txt"))
    assert (c["n_message_frames"], c["n_rr_frames"], c["n_non_rr_frames"]) == (1, 0, 1)


def test_counters_count_unparseable_lines():
    c = parse_output_counters("noise line\n" + _fixture("two_rr_frames.stdout.txt"))
    assert c["n_output_lines"] == 3
    assert c["n_message_frames"] == 2
    assert c["n_unparsed_lines"] == 1


def test_counters_agree_with_report_confidence():
    for name, confidence in [
        ("empty", "unverified"),
        ("17_rr_frames_no_si3", "partial"),
        ("42_frames_one_si3", "decoded"),
        ("one_non_rr_line", "unverified"),
    ]:
        report = build_cell_report(
            _fixture(f"{name}.stdout.txt"), centre_freq_hz=945_800_000.0,
            timestamp_utc="t", decoder="d", source="s",
        )
        assert report.confidence == confidence
        assert "grgsm_decode" not in report.extra  # only added when diagnostics are passed


def test_runner_returns_str_equal_stdout_carrying_stderr(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)

    class _Proc:
        returncode, stdout, stderr = 0, "x\n", "warn\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc())
    out = run_grgsm_decode(data_path, 945_800_000.0, 1_920_000.0, binary="grgsm_decode")
    assert out == "x\n"
    assert isinstance(out, str) and isinstance(out, GrgsmOutput)
    assert (out.stderr, out.returncode) == ("warn\n", 0)


def test_write_run_artifacts_writes_empty_stderr_and_stdout(tmp_path):
    out = GrgsmOutput(_fixture("24_frames_no_si3.stdout.txt"), _fixture("empty.stderr.txt"))
    info = write_run_artifacts(out, tmp_path / "sub", "cap")
    stderr_path = Path(info["stderr"]["path"])
    assert stderr_path.name == "cap.grgsm_decode.stderr.txt"
    assert stderr_path.read_bytes() == b""
    assert info["stderr"] == {"path": str(stderr_path), "bytes": 0, "truncated": False}
    assert Path(info["stdout"]["path"]).read_text() == str(out)
    assert info["stdout"]["truncated"] is False


def test_write_run_artifacts_caps_size(tmp_path):
    big = "e" * (ARTIFACT_MAX_BYTES + 100)
    info = write_run_artifacts(GrgsmOutput("", big), tmp_path, "cap")
    assert info["stderr"]["bytes"] == ARTIFACT_MAX_BYTES + 100
    assert info["stderr"]["truncated"] is True
    assert Path(info["stderr"]["path"]).stat().st_size == ARTIFACT_MAX_BYTES


def test_write_run_artifacts_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    info = write_run_artifacts(GrgsmOutput("", ""), blocker / "sub", "cap")
    assert "error" in info


def test_plugin_records_counters_and_artifacts_in_existing_extra(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    capture = _capture_result(data_path)
    out = GrgsmOutput(_fixture("17_rr_frames_no_si3.stdout.txt"), "", 0)
    monkeypatch.setattr(plugin_module, "run_grgsm_decode", lambda *a: out)

    report = GsmPlugin().decode(capture)[0]

    assert report.confidence == "partial"
    diag = report.extra["grgsm_decode"]
    assert diag["returncode"] == 0
    assert diag["stderr_bytes"] == 0 and diag["stderr_lines"] == 0
    assert diag["n_rr_frames"] == 17 and diag["n_si3_frames"] == 0
    # default location: beside the capture, where retention passes leave it alone
    assert Path(diag["artifacts"]["stderr"]["path"]).parent == tmp_path
    assert Path(diag["artifacts"]["stderr"]["path"]).exists()


def test_plugin_artifact_dir_override_keeps_capture_dir_clean(tmp_path, monkeypatch):
    cap_dir = tmp_path / "cap"
    cap_dir.mkdir()
    data_path = cap_dir / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    capture = _capture_result(data_path)
    before = sorted(p.name for p in cap_dir.iterdir())
    monkeypatch.setattr(
        plugin_module, "run_grgsm_decode", lambda *a: GrgsmOutput("", "", 0)
    )
    report = GsmPlugin(artifact_dir=tmp_path / "art").decode(capture)[0]
    assert sorted(p.name for p in cap_dir.iterdir()) == before
    assert (tmp_path / "art" / "cap.grgsm_decode.stderr.txt").exists()
    assert report.confidence == "unverified"


def test_plugin_verdict_independent_of_diagnostics(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    capture = _capture_result(data_path)
    text = _fixture("42_frames_one_si3.stdout.txt")
    monkeypatch.setattr(plugin_module, "run_grgsm_decode", lambda *a: text)
    plain = GsmPlugin().decode(capture)[0]
    monkeypatch.setattr(plugin_module, "run_grgsm_decode", lambda *a: GrgsmOutput(text))
    rich = GsmPlugin().decode(capture)[0]
    a, b = plain.to_dict(), rich.to_dict()
    assert "grgsm_decode" in b["extra"]
    b["extra"].pop("grgsm_decode")
    assert a == b


def test_plugin_skips_artifacts_inside_evidence_corpus(tmp_path, monkeypatch):
    corpus = tmp_path / "evidence_corpus"
    cap_dir = corpus / "SWEEP_X" / "gsm_dispatch"
    cap_dir.mkdir(parents=True)
    data_path = cap_dir / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    capture = _capture_result(data_path)
    monkeypatch.setattr(plugin_module, "evidence_corpus_root", lambda: corpus)
    out = GrgsmOutput(_fixture("17_rr_frames_no_si3.stdout.txt"), "", 0)
    monkeypatch.setattr(plugin_module, "run_grgsm_decode", lambda *a: out)
    before = sorted(p.name for p in cap_dir.iterdir())

    diag = GsmPlugin().decode(capture)[0].extra["grgsm_decode"]

    assert sorted(p.name for p in cap_dir.iterdir()) == before
    assert "evidence corpus" in diag["artifacts"]["skipped"]
    assert diag["n_rr_frames"] == 17 and diag["returncode"] == 0

    # an explicit artifact_dir is honoured even for a corpus capture
    diag = GsmPlugin(artifact_dir=tmp_path / "art").decode(capture)[0].extra["grgsm_decode"]
    assert (tmp_path / "art" / "cap.grgsm_decode.stderr.txt").exists()
    assert "skipped" not in diag["artifacts"]
