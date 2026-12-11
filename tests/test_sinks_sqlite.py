# SPDX-License-Identifier: AGPL-3.0-or-later
"""Round-trip tests for cellscan/sinks/sqlite.py, mirroring
tests/test_cell_report.py's jsonl-adjacent round-trip style."""

from __future__ import annotations

from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.sinks.sqlite import read_all, write_sqlite

WORKED_EXAMPLE = CellReport(
    schema_version=SCHEMA_VERSION,
    technology="lte",
    timestamp_utc="2026-08-11T09:14:02Z",
    centre_freq_hz=1842500000.0,
    bandwidth_hz=20000000.0,
    arfcn=1575,
    band=3,
    cell_id="0x01A2B03",
    pci=167,
    plmn=Plmn(mcc="001", mnc="07"),
    tac_lac=14021,
    rssi_dbm=-71.4,
    rsrp_dbm=-92.8,
    rsrq_db=-10.1,
    snr_db=18.3,
    decoder="srsran_4g@release_23_11",
    source="sigmf:cap_20260811T091402Z",
    confidence="decoded",
    extra={"n_id_1": 55, "n_id_2": 2, "cp": "normal"},
)

NULL_PLMN_EXAMPLE = CellReport(
    schema_version=SCHEMA_VERSION,
    technology="lte",
    timestamp_utc="2026-08-11T09:14:02Z",
    centre_freq_hz=1842500000.0,
    bandwidth_hz=None,
    arfcn=None,
    band=None,
    cell_id=None,
    pci=None,
    plmn=None,
    tac_lac=None,
    rssi_dbm=None,
    rsrp_dbm=None,
    rsrq_db=None,
    snr_db=None,
    decoder="none@m1-skeleton",
    source="none:no-capture-taken",
    confidence="unverified",
    extra={},
)


def test_round_trip_single_report(tmp_path):
    db_path = tmp_path / "cellscan_output.sqlite3"
    write_sqlite([WORKED_EXAMPLE], db_path)
    restored = read_all(db_path)
    assert restored == [WORKED_EXAMPLE]


def test_round_trip_null_plmn(tmp_path):
    db_path = tmp_path / "cellscan_output.sqlite3"
    write_sqlite([NULL_PLMN_EXAMPLE], db_path)
    restored = read_all(db_path)
    assert restored == [NULL_PLMN_EXAMPLE]
    assert restored[0].plmn is None


def test_append_across_multiple_writes(tmp_path):
    db_path = tmp_path / "cellscan_output.sqlite3"
    write_sqlite([WORKED_EXAMPLE], db_path)
    write_sqlite([NULL_PLMN_EXAMPLE], db_path)
    restored = read_all(db_path)
    assert restored == [WORKED_EXAMPLE, NULL_PLMN_EXAMPLE]


def test_one_report_per_cell_not_collapsed(tmp_path):
    """docs/PLUGIN_CONTRACT.md §2 rule 5: one CellReport per detected cell,
    never merged -- two reports from one capture must stay two rows."""
    second = CellReport(
        schema_version=SCHEMA_VERSION,
        technology="lte",
        timestamp_utc="2026-08-11T09:14:02Z",
        centre_freq_hz=1842500000.0,
        bandwidth_hz=20000000.0,
        arfcn=1575,
        band=3,
        cell_id="0x01A2B04",
        pci=168,
        plmn=Plmn(mcc="001", mnc="07"),
        tac_lac=14021,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="srsran_4g@release_23_11",
        source="sigmf:cap_20260811T091402Z",
        confidence="decoded",
        extra={},
    )
    db_path = tmp_path / "cellscan_output.sqlite3"
    write_sqlite([WORKED_EXAMPLE, second], db_path)
    restored = read_all(db_path)
    assert len(restored) == 2
    assert {r.pci for r in restored} == {167, 168}
