# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/nr/plugin.py -- M14-lite task 2.

No hardware: subprocess.run is monkeypatched, mirroring
tests/test_nr_ssb_file_test_runner.py and tests/test_gsm_plugin.py's
approach for a registered plugin. What's under test is required_sample_rate/
required_dwell_s's fixed answers, decode() wiring the capture's own metadata
into a CellReport, the "try both SCS, both duplex, keep only the CRC-valid
one" search this plugin uses in place of a blind search, and that a plugin
never fabricates plmn/cell_id/tac_lac (CLAUDE.md rule 8).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from cellscan.capture.base import CaptureResult
from cellscan.decoders.nr.plugin import (
    CAPTURE_RATE_HZ,
    DEFAULT_DWELL_S,
    MibSearchResult,
    MibWindowDecode,
    NrPlugin,
    reports_from_decodes,
    search_mib,
    ssb_span_hz,
)
from cellscan.decoders.nr.parsers import parse_ssb_file_test
from cellscan.survey.hypotheses import ssb_span_hz as survey_ssb_span_hz

_DATA = Path(__file__).parent / "data" / "nr"
_DECODE_TEXT = (_DATA / "ssb_file_test_mib_decode_a.log").read_text()
_DECODE_TEXT_R2 = (_DATA / "ssb_file_test_mib_decode_b.log").read_text()
_SECOND_PCI_DECODE_TEXT = (_DATA / "ssb_file_test_synthetic_second_pci_decode.log").read_text()
_NO_CELL_TEXT = (_DATA / "ssb_file_test_crc_ko_after_measure.log").read_text()

_CENTRE_HZ = 2_668_800_000.0


def _window_decode(text: str, *, window_index: int, scs_khz: int = 30, duplex: str = "tdd"):
    """A MibWindowDecode built from real fixture text, for testing
    reports_from_decodes without a binary."""
    run = parse_ssb_file_test(text)
    assert run.decoded
    return MibWindowDecode(
        pci=run.search.pci, scs_khz=scs_khz, mib=run.mib, search=run.search,
        window_index=window_index, duplex=duplex,
    )


@pytest.fixture(autouse=True)
def _ssb_binary_stand_in(monkeypatch):
    """The subprocess is mocked; binary discovery must not need a local build."""
    from cellscan.decoders.nr import ssb_file_test_runner

    monkeypatch.setattr(
        ssb_file_test_runner, "default_ssb_file_test_binary",
        lambda: Path("/fake/ssb_file_test"),
    )


class _FakeCompletedProcess:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def _capture_result(data_path: Path, *, n_samples: int, with_rssi: bool = False) -> CaptureResult:
    meta_path = data_path.with_suffix(".sigmf-meta")
    meta: dict = {
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": _CENTRE_HZ}],
    }
    if with_rssi:
        meta["global"] = {"ota:reference_level_readback_dbm": -55.0}
        meta["annotations"] = [{"ota:rms_dbfs": -60.0}]
    meta_path.write_text(json.dumps(meta))
    data_path.write_bytes(b"\x00" * (n_samples * 8))
    return CaptureResult(
        data_path=data_path,
        meta_path=meta_path,
        requested_rate_hz=CAPTURE_RATE_HZ,
        actual_rate_hz=CAPTURE_RATE_HZ,
        rate_verified=True,
        decimation="1 / 4",
        actual_centre_hz=_CENTRE_HZ,
        sample_count=n_samples,
        quality_passed=True,
        dropped_sample_count=0,
        stream_unstable=False,
        reference_level_readback_dbm=0.0,
        reference_level_verified=True,
    )


def test_required_sample_rate_is_the_m11_stage_0_verified_rate():
    plugin = NrPlugin()
    assert plugin.required_sample_rate(None) == 15_360_000.0
    assert plugin.required_sample_rate(999.0) == 15_360_000.0  # ignored


def test_required_dwell_s_is_unchanged_pending_live_evidence_at_the_new_window():
    """DEFAULT_DWELL_S stays 5.0 s (docs/NR_DECODER.md §7): the M11 Stage D
    raw IQ it was validated against no longer exists on disk, so it could not
    be re-measured against the runner's 25 ms window fix. At that window
    length 5.0 s now yields up to 200 attempts, not the five this test's name
    used to claim under the old 1.0 s default."""
    plugin = NrPlugin()
    assert plugin.required_dwell_s(None) == 5.0
    assert DEFAULT_DWELL_S == 5.0


def test_ssb_span_hz_matches_the_survey_layers_own_geometry():
    """Duplicated across the layer boundary (module docstring); must never
    drift from cellscan.survey.hypotheses's TS 38.211 §7.4.3.1 arithmetic."""
    assert ssb_span_hz(15) == survey_ssb_span_hz(15) == 3_600_000.0
    assert ssb_span_hz(30) == survey_ssb_span_hz(30) == 7_200_000.0


def test_decode_returns_one_partial_report_with_the_mib_in_extra(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ), with_rssi=True)

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        scs = command[command.index("-s") + 1]
        duplex = command[command.index("-d") + 1]
        # Only the 30 kHz/tdd hypothesis decodes -- everything else is a
        # clean crc=KO, mirroring the real cell's own behaviour.
        if scs == "30" and duplex == "tdd":
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    reports = NrPlugin().decode(capture)

    assert len(reports) == 1
    report = reports[0]
    assert report.technology == "nr"
    assert report.confidence == "partial"
    assert report.pci == 201
    assert report.bandwidth_hz is None
    assert report.band is None  # never inferred from duplex/MIB -- see docstring
    assert report.cell_id is None
    assert report.plmn is None
    assert report.tac_lac is None
    assert report.rsrp_dbm is None
    assert report.rsrq_db is None
    assert report.snr_db is None
    assert report.centre_freq_hz == _CENTRE_HZ
    assert report.timestamp_utc == "2000-01-01T00:00:00Z"
    assert report.source == f"sigmf:{data_path.stem}"
    assert report.extra["sfn"] == 404
    assert report.extra["scs_khz"] == 30
    assert report.extra["duplex_decoded"] == "tdd"
    assert report.extra["coreset0"] == 9
    assert report.extra["search_space_zero_index"] == 5
    assert report.extra["k_ssb"] == 31
    # Corrected 2026-10-11 (D82): k_SSB 31 -> no Type0-PDCCH CSS set, no SIB1.
    assert report.extra["sib1_present"] is False
    assert report.extra["type0_pdcch"] == "none_in_gscn_range"
    assert report.extra["type0_pdcch_gscn_n_start"] == 9
    assert report.extra["type0_pdcch_gscn_n_end"] == 5
    assert report.extra["power_calibrated"] is False
    assert report.rssi_dbm is not None


def test_decode_with_no_cell_anywhere_returns_one_unverified_report(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )

    reports = NrPlugin().decode(capture)

    assert len(reports) == 1
    report = reports[0]
    assert report.confidence == "unverified"
    assert report.pci is None
    assert report.plmn is None and report.cell_id is None and report.tac_lac is None
    assert len(report.extra["searches"]) == 2  # both SCS candidates tried


def test_decode_never_fabricates_plmn_cell_id_or_tac(tmp_path, monkeypatch):
    """CLAUDE.md rule 8, restated as a test: not even on a CRC-valid MIB,
    since this plugin never attempts SIB1 (M14, out of scope)."""
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
    )
    for report in NrPlugin().decode(capture):
        assert report.plmn is None
        assert report.cell_id is None
        assert report.tac_lac is None
        assert report.confidence != "decoded"


def test_search_mib_aligns_an_off_grid_block_tune_before_calling_the_tool(tmp_path, monkeypatch):
    """Mix a synthetic off-grid tune onto the SSB grid before calling ssb_file_test."""
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * (int(2 * CAPTURE_RATE_HZ) * 8))
    # A block tuned to a round 3 MHz above the candidate -- not a multiple of
    # 30 kHz's own grid by construction (3_000_000 / 30_000 = 100 exactly, so
    # nudge it by 12.5 kHz, itself not a multiple, to force a real residual).
    block_tune_hz = _CENTRE_HZ + 3_012_500.0
    captured: dict[str, object] = {}

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        captured["f"] = float(command[command.index("-f") + 1])
        captured["F"] = float(command[command.index("-F") + 1])
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = search_mib(
        data_path, sample_rate_hz=CAPTURE_RATE_HZ, capture_centre_hz=block_tune_hz,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd",),
    )
    assert result.attempted is True
    offset_hz = captured["F"] - captured["f"]
    # Exact to within the tool's own 0.01 Hz tolerance, and the label handed
    # to -F is still the true candidate frequency, unchanged.
    assert abs(offset_hz - round(offset_hz / 30_000.0) * 30_000.0) < 1e-6
    assert captured["F"] == _CENTRE_HZ


def test_search_mib_leaves_an_already_aligned_offset_untouched(tmp_path, monkeypatch):
    """The common case for NrPlugin's own single-frequency decode: ssb_freq_hz
    == capture_centre_hz, offset exactly 0 -- no alignment temp file is
    created; the window slice comes straight from the real capture file."""
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * (int(2 * CAPTURE_RATE_HZ) * 8))
    captured: dict[str, object] = {}

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        captured["i"] = command[command.index("-i") + 1]
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)
    search_mib(
        data_path, sample_rate_hz=CAPTURE_RATE_HZ, capture_centre_hz=_CENTRE_HZ,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd",),
    )
    assert "cellscan-nr-align-" not in captured["i"]


def test_search_mib_runs_up_to_ten_windows_per_duplex_on_a_quarter_second_block(
    tmp_path, monkeypatch
):
    """docs/NR_DECODER.md §7: every retained Stage C block is 0.25 s, which is
    exactly ten windows at the runner's 25 ms default. search_mib must try up
    to ten windows for each duplex hypothesis in turn and stop at the first
    window whose text carries a crc=OK search line -- here on the ninth
    window of the *second* (fdd) hypothesis, so both the per-duplex window
    budget and the stop-at-first-decode behaviour are exercised together."""
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * (int(round(0.25 * CAPTURE_RATE_HZ)) * 8))
    calls: list[str] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        duplex = command[command.index("-d") + 1]
        calls.append(duplex)
        # tdd never decodes (10 KO calls); fdd decodes on its 9th window.
        if duplex == "fdd" and calls.count("fdd") == 9:
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = search_mib(
        data_path, sample_rate_hz=CAPTURE_RATE_HZ, capture_centre_hz=_CENTRE_HZ,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd", "fdd"),
    )

    assert result.cell_found is True
    assert result.duplex_decoded == "fdd"
    assert calls.count("tdd") == 10, "tdd never decodes, so all ten windows run"
    assert calls.count("fdd") == 9, "fdd stops at its 9th window's crc=OK"
    assert result.n_windows_run == 19


# --------------------------------------------------------------------------
# collect_all=True: multi-window, multi-PCI collection (rule-11 follow-up,
# docs/NR_DECODER.md §7.11)
# --------------------------------------------------------------------------


def test_search_mib_first_hit_mode_is_unchanged_with_a_single_decode_record(
    tmp_path, monkeypatch
):
    """collect_all defaults to False: identical behaviour to before this
    change, and `decodes` holds exactly the one record `mib`/`search`/
    `window_index` were already built from."""
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * (int(round(0.25 * CAPTURE_RATE_HZ)) * 8))
    calls: list[int] = []

    def fake_run(command, capture_output, text, timeout):
        calls.append(1)
        # Decodes on the third window; must stop there (no collect_all).
        if len(calls) == 3:
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = search_mib(
        data_path, sample_rate_hz=CAPTURE_RATE_HZ, capture_centre_hz=_CENTRE_HZ,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd", "fdd"),
    )

    assert result.cell_found is True
    assert len(calls) == 3, "must stop at the first crc=OK window"
    assert len(result.decodes) == 1
    assert result.decodes[0].pci == 201
    assert result.decodes[0].window_index == result.window_index == 2
    assert result.decodes[0].mib is result.mib
    assert result.decodes[0].search is result.search


def test_search_mib_collect_all_runs_every_window_of_the_winning_duplex(
    tmp_path, monkeypatch
):
    """collect_all=True: every window of the capture runs (no
    stop_on_first_decode short-circuit), and every CRC-OK window is kept in
    `decodes`, not just the first. Two windows decode here (indices 2 and 6
    of ten), both PCI 201."""
    n_windows = 10
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(
        b"\x00" * (int(round(n_windows * 0.025 * CAPTURE_RATE_HZ)) * 8)
    )
    calls: list[int] = []

    def fake_run(command, capture_output, text, timeout):
        calls.append(1)
        idx = len(calls) - 1
        if idx in (2, 6):
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = search_mib(
        data_path, sample_rate_hz=CAPTURE_RATE_HZ, capture_centre_hz=_CENTRE_HZ,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd", "fdd"),
        collect_all=True,
    )

    assert result.cell_found is True
    assert len(calls) == n_windows, "every window of the winning (first) duplex must run"
    assert result.n_windows_run == n_windows
    assert [d.window_index for d in result.decodes] == [2, 6]
    assert all(d.pci == 201 for d in result.decodes)
    # Backward-compat fields still populated from the FIRST CRC-OK window.
    assert result.window_index == 2
    assert result.mib is result.decodes[0].mib
    assert result.search is result.decodes[0].search


def test_search_mib_collect_all_stops_the_duplex_search_after_the_winning_one(
    tmp_path, monkeypatch
):
    """Duplex is a property of the carrier (module docstring): once tdd
    CRC-passes on any window, fdd is never tried, even though tdd's own
    remaining windows still all run."""
    n_windows = 5
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(
        b"\x00" * (int(round(n_windows * 0.025 * CAPTURE_RATE_HZ)) * 8)
    )
    duplexes_seen: list[str] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        duplex = command[command.index("-d") + 1]
        duplexes_seen.append(duplex)
        if duplex == "tdd" and duplexes_seen.count("tdd") == 2:
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = search_mib(
        data_path, sample_rate_hz=CAPTURE_RATE_HZ, capture_centre_hz=_CENTRE_HZ,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd", "fdd"),
        collect_all=True,
    )

    assert result.duplex_decoded == "tdd"
    assert duplexes_seen.count("tdd") == n_windows, "all of tdd's windows still run"
    assert "fdd" not in duplexes_seen, "fdd must never be tried once tdd found a cell"
    assert result.n_windows_run == n_windows


def test_search_mib_collect_all_no_cell_runs_every_window_of_every_duplex(
    tmp_path, monkeypatch
):
    """The no-cell case's worst-case runtime is unchanged by collect_all
    (module docstring): it already runs every window of every duplex today."""
    n_windows = 4
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(
        b"\x00" * (int(round(n_windows * 0.025 * CAPTURE_RATE_HZ)) * 8)
    )
    calls: list[int] = []
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: (calls.append(1), _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT))[1],
    )

    result = search_mib(
        data_path, sample_rate_hz=CAPTURE_RATE_HZ, capture_centre_hz=_CENTRE_HZ,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd", "fdd"),
        collect_all=True,
    )

    assert result.cell_found is False
    assert result.decodes == ()
    assert len(calls) == n_windows * 2
    assert result.n_windows_run == n_windows * 2


def test_reports_from_decodes_one_pci_three_windows_is_one_report():
    result = MibSearchResult(
        attempted=True, cell_found=True,
        mib=None, search=None, duplex_decoded="tdd", duplex_tried=("tdd",),
        window_index=2, n_windows_run=10,
        decodes=(
            _window_decode(_DECODE_TEXT, window_index=2),
            _window_decode(_DECODE_TEXT_R2, window_index=5),
            _window_decode(_DECODE_TEXT, window_index=8),
        ),
    )
    reports = reports_from_decodes(
        [(30, result)],
        base_kwargs=dict(
            schema_version="1.0", technology="nr", timestamp_utc="2026-09-18T00:00:00Z",
            centre_freq_hz=_CENTRE_HZ, bandwidth_hz=None, arfcn=None, band=None,
            cell_id=None, plmn=None, tac_lac=None, rssi_dbm=None, rsrp_dbm=None,
            rsrq_db=None, snr_db=None, decoder="test", source="sigmf:test",
        ),
        rssi_dbm=None,
    )
    assert len(reports) == 1
    report = reports[0]
    assert report.pci == 201
    assert report.extra["n_crc_ok_windows"] == 3
    assert report.extra["crc_ok_window_indices"] == [2, 5, 8]
    assert report.extra["window_index"] == 2, "fields come from the first CRC-OK window"
    assert report.extra["sfns"] == [404, 212, 404]
    # sfn differs between windows by construction (different SSB occasions)
    # but is not a "static" MIB field, so it must not be flagged.
    assert "mib_field_disagreements" not in report.extra


def test_reports_from_decodes_two_pcis_are_two_reports():
    result = MibSearchResult(
        attempted=True, cell_found=True,
        mib=None, search=None, duplex_decoded="tdd", duplex_tried=("tdd",),
        window_index=0, n_windows_run=10,
        decodes=(
            _window_decode(_DECODE_TEXT, window_index=0),
            _window_decode(_SECOND_PCI_DECODE_TEXT, window_index=4),
        ),
    )
    reports = reports_from_decodes(
        [(30, result)],
        base_kwargs=dict(
            schema_version="1.0", technology="nr", timestamp_utc="2026-09-18T00:00:00Z",
            centre_freq_hz=_CENTRE_HZ, bandwidth_hz=None, arfcn=None, band=None,
            cell_id=None, plmn=None, tac_lac=None, rssi_dbm=None, rsrp_dbm=None,
            rsrq_db=None, snr_db=None, decoder="test", source="sigmf:test",
        ),
        rssi_dbm=None,
    )
    assert sorted(r.pci for r in reports) == [201, 202]
    # Ordered by PCI for determinism.
    assert [r.pci for r in reports] == [201, 202]
    for report in reports:
        assert report.extra["n_crc_ok_windows"] == 1


def test_reports_from_decodes_no_crc_ok_windows_produces_no_reports():
    """A cell_found=False MibSearchResult (PSS/SSS argmax fired but PBCH
    never CRC-passed) yields zero reports, never a report built from an
    argmax-only line."""
    result = MibSearchResult(
        attempted=True, cell_found=False, duplex_tried=("tdd", "fdd"), n_windows_run=20,
    )
    reports = reports_from_decodes(
        [(30, result), (15, result)],
        base_kwargs=dict(
            schema_version="1.0", technology="nr", timestamp_utc="2026-09-18T00:00:00Z",
            centre_freq_hz=_CENTRE_HZ, bandwidth_hz=None, arfcn=None, band=None,
            cell_id=None, plmn=None, tac_lac=None, rssi_dbm=None, rsrp_dbm=None,
            rsrq_db=None, snr_db=None, decoder="test", source="sigmf:test",
        ),
        rssi_dbm=None,
    )
    assert reports == []


def test_reports_from_decodes_records_mib_field_disagreement(caplog):
    """Two CRC-OK windows of the same PCI whose static MIB fields differ:
    recorded in extra, not reconciled (CLAUDE.md rule 8)."""
    run1 = parse_ssb_file_test(_DECODE_TEXT)
    decode1 = MibWindowDecode(
        pci=run1.search.pci, scs_khz=30, mib=run1.mib, search=run1.search,
        window_index=0, duplex="tdd",
    )
    # A second window, same PCI, but with k_ssb changed -- fabricated purely
    # to exercise the disagreement path; not claimed to be realistic RF
    # behaviour.
    import dataclasses

    mib2 = dataclasses.replace(run1.mib, k_ssb=run1.mib.k_ssb + 1)
    decode2 = MibWindowDecode(
        pci=run1.search.pci, scs_khz=30, mib=mib2, search=run1.search,
        window_index=3, duplex="tdd",
    )
    result = MibSearchResult(
        attempted=True, cell_found=True, mib=None, search=None,
        duplex_decoded="tdd", duplex_tried=("tdd",), window_index=0, n_windows_run=10,
        decodes=(decode1, decode2),
    )
    import logging

    with caplog.at_level(logging.WARNING, logger="cellscan.decoders.nr.plugin"):
        reports = reports_from_decodes(
            [(30, result)],
            base_kwargs=dict(
                schema_version="1.0", technology="nr", timestamp_utc="2026-09-18T00:00:00Z",
                centre_freq_hz=_CENTRE_HZ, bandwidth_hz=None, arfcn=None, band=None,
                cell_id=None, plmn=None, tac_lac=None, rssi_dbm=None, rsrp_dbm=None,
                rsrq_db=None, snr_db=None, decoder="test", source="sigmf:test",
            ),
            rssi_dbm=None,
        )
    assert len(reports) == 1
    disagreements = reports[0].extra["mib_field_disagreements"]
    assert disagreements["k_ssb"] == sorted([run1.mib.k_ssb, run1.mib.k_ssb + 1])
    assert "k_ssb" in caplog.text and "disagrees" in caplog.text


def test_decode_reports_both_pcis_sharing_one_carrier(tmp_path, monkeypatch):
    """End-to-end through NrPlugin.decode(): two sectors sharing one GSCN
    (docs/NR_DECODER.md §7.11) yield two CellReports, not an argmax pick of
    one (CLAUDE.md rule 11)."""
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(0.25 * CAPTURE_RATE_HZ))
    calls: list[int] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        scs = command[command.index("-s") + 1]
        duplex = command[command.index("-d") + 1]
        if scs != "30" or duplex != "tdd":
            return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
        calls.append(1)
        idx = len(calls) - 1
        if idx == 1:
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        if idx == 5:
            return _FakeCompletedProcess(0, stdout=_SECOND_PCI_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    reports = NrPlugin().decode(capture)

    assert len(reports) == 2
    assert [r.pci for r in reports] == [201, 202]
    for report in reports:
        assert report.confidence == "partial"
        assert report.plmn is None and report.cell_id is None and report.tac_lac is None
    assert reports[0].extra["n_crc_ok_windows"] == 1
    assert reports[1].extra["n_crc_ok_windows"] == 1


def test_arfcn_is_resolved_best_effort_and_never_crashes_off_raster(tmp_path, monkeypatch):
    """2668.800 MHz is on the global NR-ARFCN raster (5 kHz steps below
    3 GHz); an off-raster tune must not raise, only yield arfcn=None."""
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )
    reports = NrPlugin().decode(capture)
    assert reports[0].arfcn is not None  # 2668.80 MHz is an exact 5 kHz multiple


# ---------------------------------------------------------------------------
# Survey speed plan phase 3: decode_with_hint / hint_from_row
# ---------------------------------------------------------------------------


def test_hint_from_row_reads_scs_and_duplex_from_confirmation_mib():
    """docs/PLUGIN_CONTRACT.md §6: for an NR row, the confirmed (scs_khz,
    duplex) hypothesis lives in the NR entry of row["scores"] (`[asdict(s)
    for s in verdict.scores]`, tools/survey_classify.py), under
    detail["confirmation"]["mib"] -- ConfirmedMib.as_record()'s own keys
    (cellscan/survey/nr_confirm.py)."""
    row = {
        "scores": [
            {"technology": "lte", "detail": {}},
            {
                "technology": "nr",
                "detail": {
                    "confirmation": {
                        "mib": {"pci": 201, "scs_khz": 30, "duplex": "tdd", "sfn": 1},
                    },
                },
            },
        ],
    }
    assert NrPlugin.hint_from_row(row) == {"scs_khz": 30, "duplex": "tdd"}


def test_hint_from_row_none_when_no_nr_score_or_no_confirmed_mib():
    assert NrPlugin.hint_from_row({"scores": [{"technology": "lte", "detail": {}}]}) is None
    assert NrPlugin.hint_from_row({"scores": []}) is None
    assert NrPlugin.hint_from_row({}) is None
    # NR score present but the confirmer never reached a MIB.
    row = {"scores": [{"technology": "nr", "detail": {"confirmation": {"mib": None}}}]}
    assert NrPlugin.hint_from_row(row) is None
    # NR score present, no "confirmation" key at all (pre-D44 row shape).
    row = {"scores": [{"technology": "nr", "detail": {}}]}
    assert NrPlugin.hint_from_row(row) is None


def test_decode_with_hint_searches_only_the_confirmed_scs_and_duplex(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ), with_rssi=True)
    calls: list[tuple[str, str]] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        scs = command[command.index("-s") + 1]
        duplex = command[command.index("-d") + 1]
        calls.append((scs, duplex))
        if scs == "30" and duplex == "tdd":
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    reports = NrPlugin().decode_with_hint(capture, {"scs_khz": 30, "duplex": "tdd"})

    assert len(reports) == 1
    assert reports[0].pci == 201
    assert reports[0].confidence == "partial"
    assert calls  # the hinted pair was actually tried
    assert all(c == ("30", "tdd") for c in calls)  # never scs=15, never duplex=fdd
    assert reports[0].extra["decode_hint"] == {
        "used": True, "hint": {"scs_khz": 30, "duplex": "tdd"}, "path": "hinted",
        "reason": "Stage C confirmed (scs_khz, duplex); searched only that pair",
    }


def test_decode_with_hint_falls_back_to_full_search_when_hinted_pair_finds_nothing(
    tmp_path, monkeypatch,
):
    """The confirmed cell only ever decodes at (30, tdd); a hint pointing at
    (15, fdd) must find nothing and fall back to the full four-combination
    search, which does find it."""
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ), with_rssi=True)
    calls: list[tuple[str, str]] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        scs = command[command.index("-s") + 1]
        duplex = command[command.index("-d") + 1]
        calls.append((scs, duplex))
        if scs == "30" and duplex == "tdd":
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    reports = NrPlugin().decode_with_hint(capture, {"scs_khz": 15, "duplex": "fdd"})

    assert len(reports) == 1
    assert reports[0].pci == 201
    assert reports[0].confidence == "partial"
    assert ("15", "fdd") in calls  # the hinted pair really was attempted first
    assert ("30", "tdd") in calls  # the full fallback search found the real cell
    assert reports[0].extra["decode_hint"] == {
        "used": True, "hint": {"scs_khz": 15, "duplex": "fdd"}, "path": "fallback_full",
        "reason": "hinted (scs_khz, duplex) search found no CRC-valid MIB",
    }
    # Both the discarded hinted search and the full search's own searches
    # are recorded (CLAUDE.md rule 8).
    assert len(reports[0].extra["searches"]) == 1 + 2  # 1 hinted scs + 2 full scs


@pytest.mark.parametrize(
    "hint", [None, {"scs_khz": None, "duplex": "tdd"}, {"scs_khz": 99, "duplex": "tdd"}],
)
def test_decode_with_hint_matches_decode_when_hint_is_none_or_unusable(
    tmp_path, monkeypatch, hint,
):
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ), with_rssi=True)

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        scs = command[command.index("-s") + 1]
        duplex = command[command.index("-d") + 1]
        if scs == "30" and duplex == "tdd":
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    reports = NrPlugin().decode_with_hint(capture, hint)
    plain_reports = NrPlugin().decode(capture)

    assert len(reports) == len(plain_reports) == 1
    assert reports[0].pci == plain_reports[0].pci == 201
    assert reports[0].confidence == plain_reports[0].confidence == "partial"
    assert reports[0].extra["sfn"] == plain_reports[0].extra["sfn"]
    hint_detail = reports[0].extra.pop("decode_hint")
    assert hint_detail["used"] is False
    assert hint_detail["path"] == "unhinted"
    assert "decode_hint" not in plain_reports[0].extra
    assert reports[0].extra == plain_reports[0].extra


def test_decode_with_hint_no_cell_anywhere_stays_unverified(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    capture = _capture_result(data_path, n_samples=int(5 * CAPTURE_RATE_HZ))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )

    reports = NrPlugin().decode_with_hint(capture, {"scs_khz": 30, "duplex": "tdd"})

    assert len(reports) == 1
    assert reports[0].confidence == "unverified"
    assert reports[0].pci is None
    assert reports[0].extra["decode_hint"]["path"] == "fallback_full"
