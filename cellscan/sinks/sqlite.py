# SPDX-License-Identifier: AGPL-3.0-or-later
"""Writes CellReport records to a SQLite database.

One row per CellReport (docs/PLUGIN_CONTRACT.md §2 rule 5: one CellReport
per detected cell per capture, not one per capture -- this sink preserves
that, it does not collapse or deduplicate). `plmn` is flattened into two
columns since SQL has no nested-record type; `extra` is stored as a JSON
text column, since its keys are RAT-specific and unstructured by contract
(docs/PLUGIN_CONTRACT.md §2 rule 3) -- turning it into columns would commit
this sink to one RAT's field set.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from cellscan.model.cell_report import CellReport

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cell_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    schema_version TEXT NOT NULL,
    technology TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    centre_freq_hz REAL NOT NULL,
    bandwidth_hz REAL,
    arfcn INTEGER,
    band INTEGER,
    cell_id TEXT,
    pci INTEGER,
    plmn_mcc TEXT,
    plmn_mnc TEXT,
    tac_lac INTEGER,
    rssi_dbm REAL,
    rsrp_dbm REAL,
    rsrq_db REAL,
    snr_db REAL,
    decoder TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence TEXT NOT NULL,
    extra TEXT NOT NULL
)
"""

_INSERT = """
INSERT INTO cell_reports (
    schema_version, technology, timestamp_utc, centre_freq_hz, bandwidth_hz,
    arfcn, band, cell_id, pci, plmn_mcc, plmn_mnc, tac_lac,
    rssi_dbm, rsrp_dbm, rsrq_db, snr_db, decoder, source, confidence, extra
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _row(report: CellReport) -> tuple:
    return (
        report.schema_version,
        report.technology,
        report.timestamp_utc,
        report.centre_freq_hz,
        report.bandwidth_hz,
        report.arfcn,
        report.band,
        report.cell_id,
        report.pci,
        report.plmn.mcc if report.plmn else None,
        report.plmn.mnc if report.plmn else None,
        report.tac_lac,
        report.rssi_dbm,
        report.rsrp_dbm,
        report.rsrq_db,
        report.snr_db,
        report.decoder,
        report.source,
        report.confidence,
        json.dumps(report.extra),
    )


def write_sqlite(reports: list[CellReport], path: Path) -> None:
    """Append each report as one row, creating the database and table if needed."""
    conn = sqlite3.connect(path)
    try:
        conn.execute(_SCHEMA)
        conn.executemany(_INSERT, [_row(r) for r in reports])
        conn.commit()
    finally:
        conn.close()


def read_all(path: Path) -> list[CellReport]:
    """Read every row back as a CellReport, oldest first.

    Not needed by the CLI (jsonl is the sink cellscan.cli reads back for
    logging), but is how tests/test_sinks_sqlite.py verifies a round trip
    without reaching into sqlite3 internals from the test itself.
    """
    from cellscan.model.cell_report import Plmn

    conn = sqlite3.connect(path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM cell_reports ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()

    reports = []
    for row in rows:
        plmn = (
            Plmn(mcc=row["plmn_mcc"], mnc=row["plmn_mnc"])
            if row["plmn_mcc"] is not None
            else None
        )
        reports.append(
            CellReport(
                schema_version=row["schema_version"],
                technology=row["technology"],
                timestamp_utc=row["timestamp_utc"],
                centre_freq_hz=row["centre_freq_hz"],
                bandwidth_hz=row["bandwidth_hz"],
                arfcn=row["arfcn"],
                band=row["band"],
                cell_id=row["cell_id"],
                pci=row["pci"],
                plmn=plmn,
                tac_lac=row["tac_lac"],
                rssi_dbm=row["rssi_dbm"],
                rsrp_dbm=row["rsrp_dbm"],
                rsrq_db=row["rsrq_db"],
                snr_db=row["snr_db"],
                decoder=row["decoder"],
                source=row["source"],
                confidence=row["confidence"],
                extra=json.loads(row["extra"]),
            )
        )
    return reports
