# SPDX-License-Identifier: AGPL-3.0-or-later
"""A synthetic impossible PRB candidate is isolated or followed by a valid cell.

The two streams exercise candidate ordering, rejection diagnostics and store writes.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from cellscan.decoders.lte.parsers import (
    VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,
    build_cell_report,
    found_cell_violations,
    parse_found_cell,
    parse_found_cells,
    parse_rejected_found_cells,
)
from cellscan.model.cell_report import CellReport
from cellscan.store import Location, import_report, open_store

DATA = Path(__file__).parent / "data"

ORDERING_LOG = (DATA / "srsue_impossible_prb_ordering.log").read_text()
ISOLATED_LOG = (DATA / "srsue_impossible_prb_isolated.log").read_text()

# The invented field values of the impossible line. PCI=7 and Ports=1 are themselves within the LTE spec domain
# (PCI 0..503, Ports in {1, 2, 4}) -- only PRB=150 is impossible, so this
# historical case exercises VIOLATION_DL_PRB_NOT_MIB_ENCODABLE specifically,
# not the PCI-out-of-range or Ports codes (those are covered by the
# synthetic cases in tests/test_lte_semantic_validation.py).
HISTORICAL_PCI = 7
HISTORICAL_PRB = 150
HISTORICAL_N_PORTS = 1

_BUILD_KW = dict(
    centre_freq_hz=2600000000.0,
    timestamp_utc="2026-09-19T08:54:51Z",
    decoder="srsran_4g@6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16",
    source="sigmf:test",
)


# ---------------------------------------------------------------------------
# 1. found_cell_violations() on the historical field values directly
# ---------------------------------------------------------------------------


def test_historical_candidate_flagged_with_correct_violation_code():
    cells = parse_found_cells(ORDERING_LOG)
    historical = next(c for c in cells if c.pci == HISTORICAL_PCI)
    assert historical.prb == HISTORICAL_PRB
    assert historical.n_ports == HISTORICAL_N_PORTS

    violations = found_cell_violations(historical)
    assert violations == (VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,)


# ---------------------------------------------------------------------------
# 2. ordering case -- invalid candidate BEFORE a subsequent valid one
# ---------------------------------------------------------------------------


def test_ordering_case_rejects_historical_and_accepts_the_later_valid_cell():
    all_cells = parse_found_cells(ORDERING_LOG)
    assert [c.pci for c in all_cells] == [HISTORICAL_PCI, 112]

    # parse_found_cell() must skip the out-of-spec first line and return the
    # later, spec-valid PCI=112 candidate -- current parser contract
    # per D48's docstring ("the first line with no violations").
    accepted = parse_found_cell(ORDERING_LOG)
    assert accepted is not None
    assert accepted.pci == 112
    assert accepted.prb == 100

    rejected = parse_rejected_found_cells(ORDERING_LOG)
    assert len(rejected) == 1
    assert rejected[0].cell.pci == HISTORICAL_PCI
    assert rejected[0].violations == (VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,)


def test_ordering_case_report_carries_only_the_valid_cell():
    report = build_cell_report(ORDERING_LOG, **{**_BUILD_KW, "centre_freq_hz": 1815000000.0})
    assert report.confidence == "decoded"
    assert report.pci == 112
    assert report.plmn == report.plmn  # sanity: field exists
    assert report.plmn is not None and report.plmn.mcc == "001" and report.plmn.mnc == "05"
    # The historical impossible candidate contributes NO cell field.
    assert report.extra["dl_prb"] == 100
    assert report.extra["n_ports"] == 2
    # ...but it is not silently dropped either -- rule 8.
    assert "rejected_found_cells" in report.extra
    rejected_diag = report.extra["rejected_found_cells"]
    assert len(rejected_diag) == 1
    assert rejected_diag[0]["pci"] == HISTORICAL_PCI
    assert rejected_diag[0]["prb"] == HISTORICAL_PRB
    assert rejected_diag[0]["violations"] == [VIOLATION_DL_PRB_NOT_MIB_ENCODABLE]


# ---------------------------------------------------------------------------
# 3. isolated case -- the historical candidate is the ONLY one in the log
# ---------------------------------------------------------------------------


def test_isolated_case_yields_no_accepted_cell():
    all_cells = parse_found_cells(ISOLATED_LOG)
    assert [c.pci for c in all_cells] == [HISTORICAL_PCI]
    assert parse_found_cell(ISOLATED_LOG) is None


def test_isolated_case_report_is_unverified_with_no_cell_fields():
    report = build_cell_report(ISOLATED_LOG, **_BUILD_KW)

    # No other valid acquisition exists in the log -- correct no-cell
    # confidence, per build_cell_report's existing "cell is None" branch.
    assert report.confidence == "unverified"
    assert report.pci is None
    assert report.cell_id is None
    assert report.plmn is None
    assert report.bandwidth_hz is None

    # Still recorded as a rejection, not silently absent -- CLAUDE.md rule 8.
    assert "rejected_found_cells" in report.extra
    rejected_diag = report.extra["rejected_found_cells"]
    assert len(rejected_diag) == 1
    assert rejected_diag[0]["pci"] == HISTORICAL_PCI
    assert rejected_diag[0]["prb"] == HISTORICAL_PRB
    assert rejected_diag[0]["violations"] == [VIOLATION_DL_PRB_NOT_MIB_ENCODABLE]


# ---------------------------------------------------------------------------
# 4. real store-write path -- prove no LTE cell row results
# ---------------------------------------------------------------------------
#
# Drives the CellReport built from the isolated-case fixture through the
# SAME store.import_report() production code path `cellscan report` and
# `cellscan survey` use, into a throwaway SQLite file (never the real
# cellscan_output.sqlite3 -- CLAUDE.md rule: do not touch that file).


def test_historical_candidate_cannot_create_a_cell_row_in_the_store(tmp_path: Path):
    report = build_cell_report(ISOLATED_LOG, **_BUILD_KW)
    assert report.pci is None and report.cell_id is None  # sanity, see test above

    store_path = tmp_path / "scratch_cellscan_output.sqlite3"
    conn = open_store(store_path)
    try:
        result = import_report(conn, report, Location())

        # REPORTING.md §2 rule 4 / store.py docstring: a record with no PCI
        # and no cell ID is not a cell -- cell_ref stays NULL, no cells row
        # is created at all.
        assert result.cell_row_id is None
        assert result.cell_created is False

        cell_rows = conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0]
        assert cell_rows == 0

        obs_rows = conn.execute(
            "SELECT cell_ref, pci, technology, confidence, extra FROM observations"
        ).fetchall()
        assert len(obs_rows) == 1
        cell_ref, pci, technology, confidence, extra_json = obs_rows[0]
        assert cell_ref is None
        assert pci is None
        assert technology == "lte"
        assert confidence == "unverified"
        extra = json.loads(extra_json)
        assert extra["rejected_found_cells"][0]["pci"] == HISTORICAL_PCI
        assert extra["rejected_found_cells"][0]["violations"] == [
            VIOLATION_DL_PRB_NOT_MIB_ENCODABLE
        ]
    finally:
        conn.close()


def test_ordering_case_store_write_creates_cell_only_from_the_valid_candidate(tmp_path: Path):
    """Companion to the isolated-case store test: when a valid candidate
    DOES follow the historical one in the log, the store must key the cell
    on that valid candidate's fields, never on the rejected one's."""
    report = build_cell_report(ORDERING_LOG, **{**_BUILD_KW, "centre_freq_hz": 1815000000.0})

    store_path = tmp_path / "scratch_cellscan_output_ordering.sqlite3"
    conn = open_store(store_path)
    try:
        result = import_report(conn, report, Location())
        assert result.cell_row_id is not None
        assert result.cell_created is True

        cell_rows = conn.execute("SELECT pci, cell_id FROM cells").fetchall()
        assert len(cell_rows) == 1
        pci, cell_id = cell_rows[0]
        # The cell row reflects the accepted PCI=112 candidate, never the
        # rejected PCI=7/PRB=150 one.
        assert pci == 112
        assert pci != HISTORICAL_PCI
    finally:
        conn.close()
