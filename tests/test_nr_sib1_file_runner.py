# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/nr/sib1_file_runner.py (M14, D83). No hardware, no binary:
the parser reads synthetic and reference tool output from tests/data/nr/ (provenance in
README_nr_sib1_file_fixtures.md); the subprocess runners are exercised with subprocess.run mocked."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cellscan.decoders.nr import sib1_file_runner as r
from cellscan.model.nr_constants import coreset0_30_30

_DATA = Path(__file__).parent / "data" / "nr"


def _text(name: str) -> str:
    return (_DATA / name).read_text()


def test_decoded_synthetic_stream_parses_in_full():
    run = r.parse_sib1_file_jsonl(_text("nr_sib1_file_synth_i11_decoded.jsonl"))
    assert run.summary.status == "decoded"
    assert run.mib is not None and (run.mib.pci, run.mib.k_ssb, run.mib.coreset0_idx) == (257, 6, 11)
    assert run.mib.scs_common_khz == 30
    assert len(run.dcis) == 9 and all(d.outcome == "pdsch_crc_ok" for d in run.dcis)
    assert [(t.index, t.sii, t.occurrences) for t in run.tbs] == [(0, 0, 6), (1, 1, 3)]
    assert run.summary.counters["distinct_tbs"] == 2
    assert run.start.first_symbol_assumed == 0 and run.start.mux_pattern_assumed == 1
    assert run.coreset0[0].source == "explicit" and (run.coreset0[0].n_rb, run.coreset0[0].offset_rb) == (48, 14)


def test_refvector_stream_parses():
    run = r.parse_sib1_file_jsonl(_text("nr_sib1_file_refvector_decoded.jsonl"))
    assert run.summary.status == "decoded" and len(run.tbs) == 1 and run.tbs[0].tbs_bytes > 0


@pytest.mark.parametrize("name, status, has_mib", [
    ("nr_sib1_file_synth_mib_only.jsonl", "mib_only", True),
    ("nr_sib1_file_synth_kssb31_no_type0_pdcch.jsonl", "no_type0_pdcch", True),
    ("nr_sib1_file_synth_no_mib.jsonl", "no_mib", False),
    ("nr_sib1_file_synth_unsupported_coreset0_table.jsonl", "unsupported_coreset0_table", True),
])
def test_every_other_status_parses(name, status, has_mib):
    run = r.parse_sib1_file_jsonl(_text(name))
    assert run.summary.status == status
    assert (run.mib is not None) is has_mib
    assert run.tbs == () and run.dcis == ()


def test_truncated_stream_is_refused():
    with pytest.raises(r.Sib1FileParseError, match="summary"):
        r.parse_sib1_file_jsonl(_text("nr_sib1_file_DERIVED_truncated_no_summary.jsonl"))


@pytest.mark.parametrize("mutate, match", [
    (lambda t: t.replace('"schema_version":1', '"schema_version":2', 1), "schema_version"),
    (lambda t: t.splitlines()[0] + "\n{not json\n" + t.splitlines()[-1], "not JSON"),
    (lambda t: t.replace('"status":"decoded"', '"status":"fine"'), "unknown status"),
    (lambda t: t.replace('"distinct_tbs":2', '"distinct_tbs":3'), "distinct TBs"),
    (lambda t: "", "empty"),
    (lambda t: "\n".join(t.splitlines()[1:]), "not 'start'"),
])
def test_garbled_streams_are_refused(mutate, match):
    with pytest.raises(r.Sib1FileParseError, match=match):
        r.parse_sib1_file_jsonl(mutate(_text("nr_sib1_file_synth_i11_decoded.jsonl")))


def test_unknown_optional_events_are_ignored_not_fatal():
    lines = _text("nr_sib1_file_synth_i11_decoded.jsonl").splitlines()
    lines.insert(2, '{"event":"profile","rows":[]}')
    lines.insert(2, '{"event":"force_summary","trials":0}')
    run = r.parse_sib1_file_jsonl("\n".join(lines))
    assert run.summary.status == "decoded" and run.ignored_events == ("force_summary", "profile")


def test_wrong_schema_version_is_still_refused_with_extra_keys_present():
    text = _text("nr_sib1_file_mib_only_timing_track.jsonl").replace('"schema_version":1', '"schema_version":3', 1)
    with pytest.raises(r.Sib1FileParseError, match="schema_version"):
        r.parse_sib1_file_jsonl(text)


def test_mib_only_stream_parses_with_timing_track_and_gating_counters():
    """A mib_only stream (k_SSB 2, coreset0 0, barred): the tool's additive keys."""
    run = r.parse_sib1_file_jsonl(_text("nr_sib1_file_mib_only_timing_track.jsonl"))
    assert run.summary.status == "mib_only"
    assert (run.mib.pci, run.mib.k_ssb, run.mib.coreset0_idx, run.mib.ss0_idx) == (258, 2, 0, 4)
    assert run.mib.raw["cell_barred"] is True
    tt = run.timing_track
    assert tt is not None and tt.enabled and tt.inliers == 15 and tt.slope_ppm == -0.5
    c = run.summary.counters
    assert c["pdcch_corr_thr_effective"] == -1 and c["pdcch_polar_decoded"] == 2970
    assert c["pdcch_skipped_corr"] == 0 and c["pdcch_crc_passed"] == 0
    assert "norm_corr_max" in c and "epre_dbfs_median" in c
    assert run.coreset0[0].n_rb == 24 and run.coreset0[0].n_symb == 2


def test_default_runs_have_the_gating_counters_and_no_timing_track():
    run = r.parse_sib1_file_jsonl(_text("nr_sib1_file_synth_i11_decoded.jsonl"))
    assert run.timing_track is None
    assert "pdcch_skipped_corr" in run.summary.counters and "norm_corr_p99" in run.summary.counters


def test_matlab_oracle_fixture_is_a_decoded_30_30_stream():
    """MATLAB 5G Toolbox waveform (matlab_oracle/out_after_fix/M1a_k6): no srsRAN or project code generated it."""
    run = r.parse_sib1_file_jsonl(_text("nr_sib1_file_MATLAB_oracle_30_30_decoded.jsonl"))
    assert run.summary.status == "decoded" and (run.mib.pci, run.mib.k_ssb) == (321, 6)
    assert [(t.tbs_bytes, t.occurrences) for t in run.tbs] == [(84, 6)]


def test_extra_args_are_appended_to_the_command(tmp_path):
    cmd = r.build_sib1_file_command(
        Path("/x/t"), tmp_path / "c", sample_rate_hz=30.72e6, capture_centre_hz=1e9, ssb_freq_hz=1e9,
        ssb_scs_khz=30, pattern="C", duplex="tdd", pci=1, geometry=None,
        extra_args=("--corr-thr", "-1", "--timing-track"),
    )
    assert cmd[-3:] == ["--corr-thr", "-1", "--timing-track"]


def test_tb_with_bad_hex_is_refused():
    text = _text("nr_sib1_file_synth_i11_decoded.jsonl")
    bad = text.replace('"payload_hex":"7481', '"payload_hex":"74ZZ', 1)
    # the first payload_hex occurrence is in a dci event; corrupt the tb one instead
    lines = text.splitlines()
    idx = next(i for i, ln in enumerate(lines) if '"event":"tb"' in ln)
    lines[idx] = lines[idx].replace('"payload_hex":"', '"payload_hex":"G', 1)
    with pytest.raises(r.Sib1FileParseError, match="hex"):
        r.parse_sib1_file_jsonl("\n".join(lines))
    assert bad != text


# ---- CORESET#0 argument mapping --------------------------------------------------------------


def test_30_30_uses_the_table_13_4_row():
    g = r.coreset0_geometry(30, 30, 11)
    row = coreset0_30_30(11)
    assert g.usable and g.source == "TS38213_Table_13-4" and g.table == "13-4"
    assert g.explicit == (row.n_rb, row.n_symb, row.offset_rb) == (48, 1, 14)


@pytest.mark.parametrize("index", range(16))
def test_30_30_every_index_matches_the_constants_module(index):
    row = coreset0_30_30(index)
    g = r.coreset0_geometry(30, 30, index)
    assert g.explicit == (row.n_rb, row.n_symb, row.offset_rb)


@pytest.mark.parametrize("pair, table", [((15, 15), "13-1"), ((15, 30), "13-2"), ((30, 15), "13-3")])
def test_other_pairs_pass_no_geometry(pair, table):
    g = r.coreset0_geometry(pair[0], pair[1], 6)
    assert g.usable and g.explicit is None and g.source == "srsran_tables" and g.table == table


def test_out_of_range_index_and_non_fr1_pair_are_not_usable():
    assert not r.coreset0_geometry(30, 30, 16).usable
    g = r.coreset0_geometry(60, 30, 3)
    assert not g.usable and "FR1" in g.reason


# ---- command line ----------------------------------------------------------------------------


def test_command_line_follows_the_readme_cli(tmp_path):
    data = tmp_path / "cap.sigmf-data"
    g = r.coreset0_geometry(30, 30, 11)
    cmd = r.build_sib1_file_command(
        Path("/x/nr_sib1_file"), data, sample_rate_hz=30.72e6, capture_centre_hz=2659.35e6,
        ssb_freq_hz=2659.35e6, ssb_scs_khz=30, pattern="C", duplex="tdd", pci=257, geometry=g,
    )
    assert cmd[:2] == ["/x/nr_sib1_file", "-i"]
    for flag, value in (("-s", "30"), ("-p", "C"), ("-d", "tdd"), ("-I", "257"),
                        ("--coreset0-nrb", "48"), ("--coreset0-nsymb", "1"), ("--coreset0-offset-rb", "14")):
        assert cmd[cmd.index(flag) + 1] == value
    assert float(cmd[cmd.index("-r") + 1]) == 30.72e6


def test_no_geometry_flags_without_an_explicit_row(tmp_path):
    g = r.coreset0_geometry(15, 15, 6)
    cmd = r.build_sib1_file_command(
        Path("/x/t"), tmp_path / "c", sample_rate_hz=15.36e6, capture_centre_hz=1e9, ssb_freq_hz=1e9,
        ssb_scs_khz=15, pattern="A", duplex="tdd", pci=None, geometry=g,
    )
    assert "--coreset0-nrb" not in cmd and "-I" not in cmd


# ---- subprocess runners (mocked) -------------------------------------------------------------


class _Proc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _fake_binary(tmp_path) -> Path:
    b = tmp_path / "nr_sib1_file"
    b.write_text("")
    return b


def _run(tmp_path, binary):
    return r.run_sib1_file(
        tmp_path / "c.sigmf-data", sample_rate_hz=30.72e6, capture_centre_hz=2659.35e6,
        ssb_freq_hz=2659.35e6, ssb_scs_khz=30, pattern="C", duplex="tdd", pci=257, binary=binary,
    )


def test_missing_binary_is_a_result_not_an_exception(tmp_path):
    res = _run(tmp_path, tmp_path / "absent")
    assert res.run is None and res.error_kind == r.ERROR_BINARY_MISSING


def test_runner_parses_a_good_run(tmp_path, monkeypatch):
    out = _text("nr_sib1_file_synth_i11_decoded.jsonl")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(0, out))
    res = _run(tmp_path, _fake_binary(tmp_path))
    assert res.error_kind is None and res.run.summary.status == "decoded" and "-I" in res.command


def test_runner_reports_timeout_exit_and_garbage(tmp_path, monkeypatch):
    b = _fake_binary(tmp_path)

    def timeout(*a, **k):
        raise subprocess.TimeoutExpired("x", 1)
    monkeypatch.setattr(subprocess, "run", timeout)
    assert _run(tmp_path, b).error_kind == r.ERROR_TIMEOUT
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(3, "", "init failed"))
    res = _run(tmp_path, b)
    assert res.error_kind == r.ERROR_EXIT and "init failed" in res.error
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(0, "garbage"))
    assert _run(tmp_path, b).error_kind == r.ERROR_MALFORMED

    def oserr(*a, **k):
        raise OSError("nope")
    monkeypatch.setattr(subprocess, "run", oserr)
    assert _run(tmp_path, b).error_kind == r.ERROR_OS


def test_asn1_runner_contract(tmp_path, monkeypatch):
    assert r.run_sib1_asn1("00", binary=tmp_path / "absent").error_kind == r.ERROR_BINARY_MISSING
    b = tmp_path / "asn1"
    b.write_text("")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(0, '{"a": 1}'))
    assert r.run_sib1_asn1("00", binary=b).json_text == '{"a": 1}'
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc(2, "", "bad hex"))
    res = r.run_sib1_asn1("zz", binary=b)
    assert res.json_text is None and res.error_kind == r.ERROR_EXIT
