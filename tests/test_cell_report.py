# SPDX-License-Identifier: AGPL-3.0-or-later
"""Round-trip tests for CellReport / Plmn dataclasses (docs/PLUGIN_CONTRACT.md)."""

from __future__ import annotations

import json

from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn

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


def test_to_dict_from_dict_round_trip():
    data = WORKED_EXAMPLE.to_dict()
    restored = CellReport.from_dict(data)
    assert restored == WORKED_EXAMPLE


def test_json_round_trip_through_string():
    data = WORKED_EXAMPLE.to_dict()
    restored = CellReport.from_dict(json.loads(json.dumps(data)))
    assert restored == WORKED_EXAMPLE


def test_null_plmn_round_trips():
    report = CellReport(
        schema_version=SCHEMA_VERSION,
        technology="lte",
        timestamp_utc="2026-08-11T09:14:02Z",
        centre_freq_hz=1842500000.0,
        bandwidth_hz=None,
        arfcn=None,
        band=None,
        cell_id=None,
        pci=167,
        plmn=None,
        tac_lac=None,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="none@m1-skeleton",
        source="none:no-capture-taken",
        confidence="partial",
        extra={},
    )
    restored = CellReport.from_dict(json.loads(json.dumps(report.to_dict())))
    assert restored == report
    assert restored.plmn is None


def test_mnc_leading_zero_preserved():
    plmn = Plmn(mcc="001", mnc="07")
    restored = Plmn.from_dict(json.loads(json.dumps(plmn.to_dict())))
    assert restored.mnc == "07"
    assert restored != Plmn(mcc="001", mnc="7")
