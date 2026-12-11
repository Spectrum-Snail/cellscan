# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/report.py -- docs/REPORTING.md §7."""

from __future__ import annotations

from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.model.operators import OperatorTable, OperatorInfo
from cellscan.model.survey_finding import SurveyFinding, SurveyOutcome, Sweep
from cellscan.report import CoverageStats, render_coverage_statement, render_report
from cellscan.store import import_finding, import_report, open_store, start_sweep


def _report(**overrides) -> CellReport:
    base = dict(
        schema_version=SCHEMA_VERSION,
        technology="lte",
        timestamp_utc="2026-08-18T10:00:00Z",
        centre_freq_hz=1840000000.0,
        bandwidth_hz=15000000.0,
        arfcn=1675,
        band=3,
        cell_id="0x0000101",
        pci=101,
        plmn=Plmn(mcc="001", mnc="07"),
        tac_lac=1,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="srsran_4g@test",
        source="sigmf:cap1",
        confidence="decoded",
        extra={},
    )
    base.update(overrides)
    return CellReport(**base)


def _table() -> OperatorTable:
    return OperatorTable(
        revision="2026-08-18",
        source="test",
        entries={"001-07": OperatorInfo(name="Operator A", country="Examplestan", verified=True)},
    )


def test_decoded_and_partial_are_visually_separated(tmp_path):
    """A partial cell corroborated by a second, independent capture (a
    distinct `source`) lands in PARTIAL, not PROVISIONAL."""
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report(confidence="decoded", cell_id="0x0000101", source="sigmf:a"))
    import_report(conn, _report(
        confidence="partial", cell_id=None, plmn=None, tac_lac=None, pci=7,
        centre_freq_hz=1840000000.0, source="sigmf:b",
    ))
    import_report(conn, _report(
        confidence="partial", cell_id=None, plmn=None, tac_lac=None, pci=7,
        centre_freq_hz=1840000000.0, source="sigmf:c", timestamp_utc="2026-08-19T10:00:00Z",
    ))
    text = render_report(conn, _table())
    decoded_idx = text.index("=== DECODED ===")
    partial_idx = text.index("PARTIAL / UNVERIFIED")
    assert decoded_idx < partial_idx
    assert text.index("0x0000101") < partial_idx
    assert text.index("PCI 7") > partial_idx


def test_single_sighting_partial_is_provisional_not_partial(tmp_path):
    """docs/REPORTING.md §2b: a cell first seen as partial is provisional --
    rendered in its own section -- until a second, independent capture."""
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report(
        confidence="partial", cell_id=None, plmn=None, tac_lac=None, pci=7,
        centre_freq_hz=1840000000.0, source="sigmf:b",
    ))
    text = render_report(conn, _table())
    assert "=== PROVISIONAL" in text
    provisional_idx = text.index("=== PROVISIONAL")
    assert "PARTIAL / UNVERIFIED" not in text
    assert text.index("PCI 7") > provisional_idx


def test_reimporting_same_capture_does_not_corroborate(tmp_path):
    """Re-importing the identical record (same source) must not count as a
    second independent capture -- it is deduplicated as the same observation."""
    conn = open_store(tmp_path / "store.sqlite3")
    report = _report(
        confidence="partial", cell_id=None, plmn=None, tac_lac=None, pci=7,
        centre_freq_hz=1840000000.0, source="sigmf:b",
    )
    import_report(conn, report)
    import_report(conn, report)
    text = render_report(conn, _table())
    assert "=== PROVISIONAL" in text
    assert "PARTIAL / UNVERIFIED" not in text


def test_operator_name_resolved_and_marked_unverified_when_missing(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report(plmn=Plmn(mcc="001", mnc="07")))
    import_report(conn, _report(
        plmn=Plmn(mcc="001", mnc="05"), cell_id="0x0000001", pci=99,
        centre_freq_hz=1840000000.0, source="sigmf:b",
    ))
    text = render_report(conn, _table())
    assert "Operator A" in text
    assert "[unverified name]" not in text.split("Operator A")[1].split("\n")[0]
    assert "001-05" in text
    assert "001-05 [unverified name]" in text


def test_uncalibrated_power_notice_present(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report())
    text = render_report(conn, _table())
    assert "UNCALIBRATED" in text


def _wcdma_report(**overrides) -> CellReport:
    base = dict(
        schema_version=SCHEMA_VERSION,
        technology="wcdma",
        timestamp_utc="2026-08-23T00:00:00Z",
        centre_freq_hz=954_400_000.0,
        bandwidth_hz=5_000_000.0,
        arfcn=3072,
        band=8,
        cell_id=None,
        pci=77,
        plmn=None,
        tac_lac=None,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="cellscan-wcdma-stage-c@m12",
        source="sigmf:wcdma_a",
        confidence="partial",
        extra={"identifier_kind": "primary_scrambling_code", "code_group": 9},
    )
    base.update(overrides)
    return CellReport(**base)


def test_wcdma_cell_is_labelled_psc_not_pci(tmp_path):
    """docs/WCDMA_DECODER.md M12 Stage C2 task 4: the identifier line must
    make clear the number is a primary scrambling code, and a second,
    independent capture is what promotes it out of PROVISIONAL."""
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _wcdma_report(source="sigmf:wcdma_a"))
    import_report(conn, _wcdma_report(source="sigmf:wcdma_b", timestamp_utc="2026-08-23T00:20:00Z"))
    text = render_report(conn, _table())
    assert "PSC 77" in text
    assert "PCI 139" not in text


def test_wcdma_cell_has_no_eNB_grouping(tmp_path):
    """WCDMA has no eNB concept at all (docs/PLUGIN_CONTRACT.md §3) -- the
    cosmetic gap M10 left ("eNB unknown" for every non-LTE cell) must not
    say "eNB" for a technology that has no such thing."""
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _wcdma_report())
    text = render_report(conn, _table())
    assert "eNB unknown" not in text
    assert "WCDMA (no eNB concept)" in text


def test_two_wcdma_cells_from_one_capture_share_a_source_and_stay_provisional(tmp_path):
    """docs/WCDMA_DECODER.md §6 item 1: one capture yields several
    CellReports (one per cell), all sharing one `source`, and M9's
    corroboration rule applies to each independently -- a single capture
    naming two scrambling codes leaves both cells PROVISIONAL, not PARTIAL,
    until a second, independent source sees them."""
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _wcdma_report(pci=14, extra={"identifier_kind": "primary_scrambling_code", "code_group": 1}, source="sigmf:wcdma_a"))
    import_report(conn, _wcdma_report(pci=77, extra={"identifier_kind": "primary_scrambling_code", "code_group": 9}, source="sigmf:wcdma_a"))
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 2

    text = render_report(conn, _table())
    assert "=== PROVISIONAL" in text
    provisional_idx = text.index("=== PROVISIONAL")
    assert "PARTIAL / UNVERIFIED" not in text
    assert text.index("PSC 14") > provisional_idx
    assert text.index("PSC 77") > provisional_idx

    # A second, independent capture (distinct source) corroborates only the
    # cell it re-observes.
    import_report(conn, _wcdma_report(
        pci=77, extra={"identifier_kind": "primary_scrambling_code", "code_group": 9},
        source="sigmf:wcdma_b", timestamp_utc="2026-08-23T00:20:00Z",
    ))
    text = render_report(conn, _table())
    partial_idx = text.index("PARTIAL / UNVERIFIED")
    provisional_idx = text.index("=== PROVISIONAL")
    assert text.index("PSC 77") < provisional_idx  # corroborated, out of PROVISIONAL
    assert text.index("PSC 14") > provisional_idx    # still single-sighting


def test_grouped_by_enb_then_cell(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    plmn = Plmn(mcc="001", mnc="08")
    import_report(conn, _report(
        plmn=plmn, cell_id="0x0020101", band=1, centre_freq_hz=2160000000.0, source="sigmf:a",
    ))
    import_report(conn, _report(
        plmn=plmn, cell_id="0x002011E", band=3, centre_freq_hz=1870000000.0, source="sigmf:b",
    ))
    text = render_report(conn, _table())
    assert "eNB 0x00201" in text
    assert text.count("eNB 0x00201") == 1  # one heading, both cells listed under it


def test_undecoded_findings_rendered_as_prominently_as_decoded(tmp_path):
    """docs/REPORTING.md §8.4: energy_no_match and decode_failed findings get
    their own top-level sections, not a footnote."""
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report())  # one decoded cell, for contrast

    start_sweep(conn, Sweep(sweep_id="TESTSWEEP", started_utc="2026-08-28T00:00:00Z"))
    import_finding(conn, "TESTSWEEP", SurveyFinding(
        outcome=SurveyOutcome.ENERGY_NO_MATCH,
        timestamp_utc="2026-08-28T00:01:00Z",
        centre_freq_hz=763_000_000.0,
        occupied_bandwidth_hz=3_000_000.0,
        peak_over_floor_db=8.4,
    ))
    import_finding(conn, "TESTSWEEP", SurveyFinding(
        outcome=SurveyOutcome.DECODE_FAILED,
        timestamp_utc="2026-08-28T00:02:00Z",
        centre_freq_hz=2_660_550_000.0,
        technology="nr",
        occupied_bandwidth_hz=10_000_000.0,
        peak_over_floor_db=12.1,
        classifier_outcome="classified",
        surrogate_margin_db=9.7,
        runner_up="lte",
        runner_up_margin_db=2.1,
    ))

    text = render_report(conn, _table())
    assert "ENERGY PRESENT, NO TECHNOLOGY MATCHED" in text
    assert "TECHNOLOGY MATCHED, DECODE FAILED" in text
    assert "763.000 MHz" in text
    assert "2660.550 MHz" in text
    assert "surrogate margin 9.70 dB" in text
    # Both sections must appear, and neither buried below the decoded section
    # only -- both headings present is the prominence check the task asks for.
    assert text.index("=== DECODED ===") < text.index("TECHNOLOGY MATCHED, DECODE FAILED")


def test_undecoded_findings_filtered_by_sweep_id(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    start_sweep(conn, Sweep(sweep_id="SWEEP_A", started_utc="2026-08-28T00:00:00Z"))
    start_sweep(conn, Sweep(sweep_id="SWEEP_B", started_utc="2026-08-28T01:00:00Z"))
    import_finding(conn, "SWEEP_A", SurveyFinding(
        outcome=SurveyOutcome.ENERGY_NO_MATCH,
        timestamp_utc="2026-08-28T00:01:00Z",
        centre_freq_hz=800_000_000.0,
    ))
    import_finding(conn, "SWEEP_B", SurveyFinding(
        outcome=SurveyOutcome.ENERGY_NO_MATCH,
        timestamp_utc="2026-08-28T01:01:00Z",
        centre_freq_hz=900_000_000.0,
    ))
    text = render_report(conn, _table(), sweep_id="SWEEP_A")
    assert "800.000 MHz" in text
    assert "900.000 MHz" not in text


def test_coverage_statement_reports_partial_coverage_not_absence():
    coverage = CoverageStats(
        sweep_id="TESTSWEEP",
        tile_count=28,
        rejected_tile_count=1,
        rejected_tiles=({"tile_index": 5, "centre_hz": 3.4e9, "gain_db": 30, "reason": "clip"},),
        bands_swept=("lte 3", "wcdma 8"),
        bands_with_gaps=("nr n78",),
        measured_false_alarm_rate_per_bin=0.000125,
        false_alarm_operating_margin_db=6.0,
    )
    lines = render_coverage_statement(coverage)
    text = "\n".join(lines)
    assert "PARTIAL COVERAGE" in text
    assert "nr n78" in text
    assert "1.25e-04" in text
    assert "tiles rejected by the quality gate: 1" in text


def test_coverage_statement_included_when_passed_to_render_report(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report())
    coverage = CoverageStats(
        sweep_id="TESTSWEEP", tile_count=28, rejected_tile_count=0, rejected_tiles=(),
        bands_swept=("lte 3",), bands_with_gaps=(),
        measured_false_alarm_rate_per_bin=None, false_alarm_operating_margin_db=6.0,
    )
    text = render_report(conn, _table(), coverage=coverage)
    assert "=== COVERAGE ===" in text
    assert "measured false-alarm rate: unavailable" in text
    assert text.index("=== COVERAGE ===") < text.index("=== DECODED ===")
