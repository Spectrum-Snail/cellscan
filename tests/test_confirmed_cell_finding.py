# SPDX-License-Identifier: AGPL-3.0-or-later
"""D74 -- a Stage-C-confirmed LTE cell keeps its own finding when Stage E
recovers no identity for it (operator decision 4, 2026-10-04).

No hardware. The test on a real stored sweep is in
tests/private/test_confirmed_cell_finding_real.py.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import tools.survey_dispatch_capture as dc
import tools.survey_truth_compare as tc
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.model.survey_finding import SurveyOutcome
from cellscan.survey.dispatch import findings_for_reports
from cellscan.store import Location, finish_sweep, import_finding, open_store, start_sweep
from cellscan.model.survey_finding import Sweep

REPO = Path(__file__).resolve().parent.parent


def _report(pci, confidence="decoded", *, centre=947.5e6, extra=None, cell_id=None) -> CellReport:
    decoded = confidence == "decoded"
    return CellReport(
        schema_version=SCHEMA_VERSION, technology="lte", timestamp_utc="2026-10-04T11:27:27Z",
        centre_freq_hz=centre, bandwidth_hz=10e6, arfcn=None, band=None,
        cell_id=cell_id if cell_id is not None else (f"0x{pci:07X}" if decoded else None),
        pci=pci, plmn=Plmn("001", "07") if decoded else None, tac_lac=258 if decoded else None,
        rssi_dbm=None, rsrp_dbm=None, rsrq_db=None, snr_db=None, decoder="srsran_4g@test",
        source="sigmf:disp", confidence=confidence, extra=extra or {},
    )


def _row(centre_hz=947.5e6, *cells, **detail) -> dict:
    return {
        "capture_index": 9, "capture_id": "SWEEP_X_b009", "centre_hz": centre_hz,
        "technology": "lte", "outcome": "classified", "margin_db": 0.67, "runner_up": None,
        "runner_up_margin_db": None, "block_low_hz": 932.5e6, "block_high_hz": 954.9e6,
        "detail": {"gate": "pbch_crc", "pci": None, "n_rb": 50, "pcis": [c["pci"] for c in cells],
                   "cells": list(cells), **detail},
    }


def _cell(pci, n_rb=50):
    return {"pci": pci, "n_id_2": pci % 3, "n_rb": n_rb, "cfo_hz": 1.0, "peak": 1e-6, "psr": 2.5,
            "crc_passes": 2, "mib_found": True}


def _assert_not_a_decoded_cell(finding, report, pci):
    assert finding.outcome is SurveyOutcome.PARTIAL and report.confidence == "partial"
    assert report.pci == pci and finding.technology == "lte"
    assert (report.plmn, report.cell_id, report.tac_lac) == (None, None, None)
    assert report.extra["confirmation"] == "stage_c_pbch_crc"
    assert report.extra["identity_status"] == "unverified"
    assert finding.detail["identity_status"] == "unverified"
    assert report.decoder == dc.STAGE_C_DECODER_LABEL


def test_stage_c_confirmed_pci_without_a_stage_e_report_gets_its_own_finding():
    row = _row(947.5e6, _cell(301), _cell(302))
    pairs = dc.stage_c_confirmed_unrecovered_pairs(
        row, [_report(302)], timestamp_utc="2026-10-04T11:20:00Z")
    assert len(pairs) == 1
    finding, report = pairs[0]
    _assert_not_a_decoded_cell(finding, report, 301)
    assert report.bandwidth_hz == 10e6 and report.centre_freq_hz == 947.5e6
    assert report.timestamp_utc == "2026-10-04T11:20:00Z"
    assert report.source == "sigmf:SWEEP_X_b009"
    assert finding.detail["stage_c"]["crc_passes"] == 2 and finding.detail["stage_c"]["psr"] == 2.5
    assert finding.detail["stage_e"]["reported_pcis"] == [302]
    assert finding.detail["stage_e"]["reason"] == "no_cell_report_for_pci"
    assert "timing" not in finding.detail  # no capture job of its own (M26 timing counts once)


def test_fully_decoded_multicell_row_adds_nothing():
    row = _row(800e6, _cell(21), _cell(247))
    assert dc.stage_c_confirmed_unrecovered_pairs(
        row, [_report(21), _report(247)], timestamp_utc=None) == []


def test_cellsearch_only_candidate_gets_no_finding():
    """PCI 243 came only from Stage E's own --all-pcis search: it is a
    candidate in `decode_path`, never in the Stage C row, so it stays detail."""
    decode_path = {
        "path": "thin", "fallback": None,
        "candidates": [
            {"pci": 375, "sources": ["stage_c", "cellsearch"], "confidence": "decoded"},
            {"pci": 243, "sources": ["cellsearch"], "confidence": "unverified"},
        ],
    }
    row = _row(1845.0e6, _cell(375, 75))
    reports = [_report(375, extra={"decode_path": decode_path})]
    assert dc.stage_c_confirmed_unrecovered_pairs(row, reports, timestamp_utc=None) == []


def test_single_pci_row_whose_only_pci_is_not_reported_while_another_is():
    row = _row(800e6, _cell(21))
    row["detail"]["pci"] = 21  # scalar form, as row_detail() writes a one-cell row
    pairs = dc.stage_c_confirmed_unrecovered_pairs(
        row, [_report(99, centre=800e6)], timestamp_utc=None)
    assert [r.pci for _, r in pairs] == [21]
    _assert_not_a_decoded_cell(*pairs[0], 21)


def test_scalar_only_row_without_cells_array_is_read_from_scalar_fields():
    row = _row(800e6)
    row["detail"].update({"pci": 21, "cells": [], "pcis": [21], "psr": 3.0})
    pairs = dc.stage_c_confirmed_unrecovered_pairs(
        row, [_report(99, centre=800e6)], timestamp_utc=None)
    assert [r.pci for _, r in pairs] == [21]


def test_no_reports_leaves_the_decode_failed_finding_alone():
    assert dc.stage_c_confirmed_unrecovered_pairs(
        _row(947.5e6, _cell(301), _cell(302)), [], timestamp_utc=None) == []


def test_row_without_the_crc_gate_confirmed_nothing():
    row = _row(947.5e6, _cell(301))
    row["detail"]["gate"] = None
    assert dc.stage_c_confirmed_unrecovered_pairs(row, [_report(302)], timestamp_utc=None) == []


def test_non_standard_n_rb_leaves_bandwidth_null():
    row = _row(947.5e6, _cell(301, n_rb=999))
    (finding, report), = dc.stage_c_confirmed_unrecovered_pairs(
        row, [_report(302)], timestamp_utc=None)
    assert report.bandwidth_hz is None


def test_stage_e_reason_records_thin_tool_and_srsue_fallback():
    decode_path = {
        "path": "thin+srsue_fallback",
        "candidates": [{"pci": 301, "sources": ["stage_c"], "confidence": "unverified",
                        "error": None, "timed_out": False, "elapsed_s": 1.8}],
        "fallback": {"trigger": ["confirmed_candidate_unverified"], "elapsed_s": 14.8,
                     "error": None, "pcis_unverified": [301]},
    }
    row = _row(947.5e6, _cell(301), _cell(302))
    (finding, report), = dc.stage_c_confirmed_unrecovered_pairs(
        row, [_report(302, extra={"decode_path": decode_path})], timestamp_utc=None)
    reason = finding.detail["stage_e"]
    assert reason["thin_tool"]["confidence"] == "unverified"
    assert reason["srsue_fallback_ran"] is True
    assert reason["srsue_fallback"]["pci_in_unverified"] is True


# --- store, truth compare, unit counts --------------------------------------


def test_new_row_is_stored_once_and_is_not_an_exact_identity(tmp_path):
    row = _row(947.5e6, _cell(301), _cell(302))
    decoded = _report(302)
    pairs = findings_for_reports(
        [decoded], tile_index=None, surrogate_margin_db=0.67, runner_up=None,
        runner_up_margin_db=None)
    pairs += dc.stage_c_confirmed_unrecovered_pairs(row, [decoded], timestamp_utc=None)
    conn = open_store(tmp_path / "s.sqlite3")
    start_sweep(conn, Sweep(sweep_id="D74", started_utc="2026-10-04T11:00:00Z"))
    for f, r in pairs:
        import_finding(conn, "D74", f, r, Location())
        import_finding(conn, "D74", f, r, Location())  # idempotent re-import
    assert conn.execute("select count(*) from survey_findings").fetchone()[0] == 2
    outcomes = sorted(
        (x["pci"], x["outcome"], x["cell_id"]) for x in conn.execute(
            "select o.pci, f.outcome, o.cell_id from survey_findings f "
            "join observations o on o.id=f.observation_ref"))
    assert outcomes == [(301, "partial", None), (302, "decoded", "0x000012E")]
    findings = tc.load_identity_findings(conn, "D74")
    assert not any(tc.identity_matches(_id_truth(301), f) for f in findings if f.pci == 301)
    assert any(tc.identity_matches(_id_truth(302), f) for f in findings if f.pci == 302)
    conn.close()


def _id_truth(pci):
    import dataclasses
    fields = {f.name: None for f in dataclasses.fields(tc.IdentityTruth)}
    fields.update(technology="lte", centre_hz=947.5e6, pci=pci)
    return tc.IdentityTruth(**fields)


def test_unit_counts_add_up_with_the_extra_finding(tmp_path, monkeypatch):
    """The extra finding shares its sibling's row key: rows and carriers are
    unchanged, findings and cells each grow by one, cells <= findings."""
    masks = tmp_path / "masks"; masks.mkdir()
    (masks / "blocks.jsonl").write_text("")
    (masks / "summary.json").write_text(json.dumps({"psd_dir": str(tmp_path / "psd")}))
    sd = tmp_path / "classify"; sd.mkdir()
    (sd / "manifest.json").write_text(json.dumps(
        {"session_id": "F", "dwell_s": 0.25, "completion_status": "completed", "captures": [], "skipped_blocks": []}))
    row = _row(947.5e6, _cell(301), _cell(302))
    row["scores"] = []
    (sd / "scores.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(dc, "default_binary_path", lambda: Path("/nonexistent"))

    def fake_localized(group, **kwargs):
        decoded = _report(302)
        pairs = findings_for_reports(
            [decoded], tile_index=None, surrogate_margin_db=0.67, runner_up=None,
            runner_up_margin_db=None)
        pairs += dc.stage_c_confirmed_unrecovered_pairs(group[0], [decoded], timestamp_utc=None)
        return pairs, []

    monkeypatch.setattr(dc, "dispatch_lte_localized_group", fake_localized)
    argv = ["--scores", str(sd / "scores.jsonl"), "--masks-dir", str(masks),
            "--session-dir", str(sd), "--sweep-id", "CNT",
            "--sqlite-output", str(tmp_path / "c.sqlite3"), "--output-root", str(tmp_path / "ota"),
            "--decode-workers", "0", "--checkpoint", str(tmp_path / "cp.json")]
    assert dc.main(argv, row_batches=[[row]]) == 0
    counts = json.loads((sd / "dispatch_timings.json").read_text())["counts"]
    assert counts["row_count"] == counts["item_count"] == 1
    assert counts["carrier_count"] == 1
    assert counts["finding_count"] == 2 and counts["cell_count"] == 2
    assert counts["cell_count"] <= counts["finding_count"]
    assert (counts["completed_count"], counts["skipped_count"], counts["failure_count"]) == (1, 0, 0)
    assert counts["outcomes"] == {"decoded": 1, "partial": 1}
    from cellscan.cli import _check_stage_counts
    import logging
    records: list[str] = []
    h = logging.Handler(); h.emit = lambda r: records.append(r.getMessage())
    logging.getLogger("cellscan.cli").addHandler(h)
    try:
        _check_stage_counts("Stage E", counts)
    finally:
        logging.getLogger("cellscan.cli").removeHandler(h)
    assert records == []
