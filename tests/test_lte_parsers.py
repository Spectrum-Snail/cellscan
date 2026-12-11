# SPDX-License-Identifier: AGPL-3.0-or-later
"""LTE parser tests using synthetic decoded, no-cell and MIB-only transcripts."""

from __future__ import annotations

from pathlib import Path

from cellscan.decoders.lte.parsers import (
    ParsedFoundCell,
    ParsedFoundPlmn,
    ParsedSib1,
    build_cell_report,
    parse_cell_identity,
    parse_found_cell,
    parse_found_plmn,
)

DATA = Path(__file__).parent / "data"

M2_LOG = (DATA / "srsue_sib1_decoded.log").read_text()
M2_DEBUG_LOG = (DATA / "srsue_sib1_decoded_debug.log").read_text()
NO_CELL_LOG = (DATA / "srsue_no_cell_stdrates.log").read_text()
MIB_ONLY_LOG = (DATA / "srsue_synthetic_mib_only.log").read_text()


def test_parse_found_cell_from_m2_log():
    cell = parse_found_cell(M2_LOG)
    assert cell == ParsedFoundCell(
        mode="FDD", pci=100, prb=75, n_ports=2, cp="Normal", cfo_hz=300.0
    )


def test_parse_found_plmn_from_m2_log():
    plmn = parse_found_plmn(M2_LOG)
    assert plmn == ParsedFoundPlmn(mcc="001", mnc="07", tac=1)


def test_parse_found_cell_absent_in_no_cell_log():
    assert parse_found_cell(NO_CELL_LOG) is None


def test_parse_found_plmn_absent_in_no_cell_log():
    assert parse_found_plmn(NO_CELL_LOG) is None


def test_mib_only_has_cell_but_no_plmn():
    assert parse_found_cell(MIB_ONLY_LOG) is not None
    assert parse_found_plmn(MIB_ONLY_LOG) is None


def test_parse_cell_identity_from_m2_debug_log():
    """cellIdentity "0000000000000000000100000010" = 0x0000102, enb_id 0x1, sector 2."""
    sib1 = parse_cell_identity(M2_DEBUG_LOG)
    assert sib1 == ParsedSib1(
        cell_id_hex="0x0000102",  # 7 hex digits = 28 bits exactly, per
        # PLUGIN_CONTRACT.md §3's own "0x01A2B03" example
        enb_id=0x1,
        cell_sector_id=2,
        cell_barred=False,
        freq_band_indicator=3,
    )


def test_parse_cell_identity_absent_without_rrc_debug():
    # The plain M2 log (no --log.rrc_level debug) never has the JSON dump.
    assert parse_cell_identity(M2_LOG) is None


def test_parse_cell_identity_absent_in_no_cell_log():
    assert parse_cell_identity(NO_CELL_LOG) is None


class TestBuildCellReportM2Log:
    report = build_cell_report(
        M2_LOG,
        centre_freq_hz=1845000000.0,
        timestamp_utc="2000-01-01T00:00:00Z",
        decoder="srsran_4g@6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16",
        source="sigmf:test",
    )

    def test_confidence_decoded(self):
        assert self.report.confidence == "decoded"

    def test_pci_and_bandwidth(self):
        assert self.report.pci == 100
        assert self.report.bandwidth_hz == 15e6  # PRB=75

    def test_plmn(self):
        assert self.report.plmn is not None
        assert self.report.plmn.mcc == "001"
        assert self.report.plmn.mnc == "07"

    def test_tac(self):
        assert self.report.tac_lac == 1

    def test_band_and_arfcn_resolved_unambiguously(self):
        # 1845.0 MHz is inside band 3 only -- no overlap at this frequency.
        assert self.report.band == 3
        assert self.report.arfcn is not None

    def test_band_resolves_even_off_raster(self):
        # Bug, 2026-08-18: 2140.05 MHz is unambiguously band 1, but is
        # 50 kHz off the 100 kHz EARFCN raster (catalogue-sourced centre
        # frequencies are visually estimated, not guaranteed on-raster).
        # band must still resolve; EARFCN is a best-effort snap.
        from cellscan.decoders.lte.parsers import _resolve_band_and_arfcn

        band, arfcn = _resolve_band_and_arfcn(2140050000.0)
        assert band == 1
        assert arfcn is not None

    def test_band_and_arfcn_null_inside_a_real_overlap(self):
        # 2590 MHz is genuinely ambiguous (bands 38 and 41 both cover it) --
        # must stay null, not snap to either guess.
        from cellscan.decoders.lte.parsers import _resolve_band_and_arfcn

        assert _resolve_band_and_arfcn(2590000000.0) == (None, None)

    def test_extra_fields(self):
        assert self.report.extra["n_ports"] == 2
        assert self.report.extra["cp"] == "normal"
        assert self.report.extra["cfo_hz"] == 300.0
        assert self.report.extra["dl_prb"] == 75

    def test_cell_id_null_without_rrc_debug_dump(self):
        # This particular log predates --log.rrc_level debug being turned
        # on (docs/ROADMAP.md M4 session) -- no JSON SIB1 dump, so cell_id
        # correctly stays null rather than being guessed. See
        # TestBuildCellReportM2DebugLog below for the case where it is
        # present.
        assert self.report.cell_id is None

    def test_schema_valid_round_trip(self):
        from cellscan.model.cell_report import CellReport

        restored = CellReport.from_dict(self.report.to_dict())
        assert restored == self.report


class TestBuildCellReportM2DebugLog:
    """docs/ROADMAP.md M5: same decode, but with --log.rrc_level debug on,
    so cell_id (and the extra SIB1 fields) are actually available."""

    report = build_cell_report(
        M2_DEBUG_LOG,
        centre_freq_hz=1845000000.0,
        timestamp_utc="2000-01-01T00:01:00Z",
        decoder="srsran_4g@6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16",
        source="sigmf:test",
    )

    def test_confidence_decoded(self):
        assert self.report.confidence == "decoded"

    def test_cell_id_populated(self):
        assert self.report.cell_id == "0x0000102"

    def test_plmn_and_tac_unchanged(self):
        assert self.report.plmn.mcc == "001"
        assert self.report.plmn.mnc == "07"
        assert self.report.tac_lac == 1

    def test_extra_has_enb_id_and_sector(self):
        assert self.report.extra["enb_id"] == 0x1
        assert self.report.extra["cell_sector_id"] == 2
        assert self.report.extra["cell_barred"] is False
        assert self.report.extra["freq_band_indicator"] == 3

    def test_schema_valid_round_trip(self):
        from cellscan.model.cell_report import CellReport

        restored = CellReport.from_dict(self.report.to_dict())
        assert restored == self.report


def test_build_cell_report_no_cell_is_unverified():
    report = build_cell_report(
        NO_CELL_LOG,
        centre_freq_hz=772000000.0,
        timestamp_utc="2026-08-17T00:00:00Z",
        decoder="srsran_4g@test",
        source="sigmf:test",
    )
    assert report.confidence == "unverified"
    assert report.pci is None
    assert report.plmn is None
    assert report.bandwidth_hz is None


def test_build_cell_report_mib_only_is_partial():
    report = build_cell_report(
        MIB_ONLY_LOG,
        centre_freq_hz=1845000000.0,
        timestamp_utc="2026-08-17T00:00:00Z",
        decoder="srsran_4g@test",
        source="sigmf:test",
    )
    assert report.confidence == "partial"
    assert report.pci == 100
    assert report.bandwidth_hz == 10e6  # PRB=50
    assert report.plmn is None
    assert report.tac_lac is None


class TestParseMetricsCsv:
    """docs/ROADMAP.md M8. Header confirmed against
    srsue/src/metrics_csv.cc's set_metrics() -- rsrp and dl_snr (= SINR) are
    the only channel figures it writes; rssi and rsrq are never emitted."""

    HEADER = (
        "time;cc;earfcn;pci;rsrp;pl;cfo;pci_neigh;rsrp_neigh;cfo_neigh;"
        "dl_mcs;dl_snr;dl_turbo;dl_brate;dl_bler;ul_ta;distance_km;speed_kmph;"
        "ul_mcs;ul_buff;ul_brate;ul_bler;rf_o;rf_u;rf_l;is_attached;"
        "proc_rmem;proc_rmem_kB;proc_vmem_kB;sys_mem;sys_load;thread_count;cpu_0"
    )
    ROW_1 = "1000;0;1600;100;-91.50;10.00;0.30;n/a;n/a;n/a;10.00;17.50;2.00;500.00;0.0;0.00;0.00;0.00;0.00;0;0.00;0.0;0.00;0.00;0.00;1.0;10.00;1024;2048;5.00;1.00;5;12.30"
    ROW_2 = "2000;0;1600;100;-90.25;10.00;0.20;n/a;n/a;n/a;10.00;18.25;2.00;500.00;0.0;0.00;0.00;0.00;0.00;0;0.00;0.0;0.00;0.00;0.00;1.0;10.00;1024;2048;5.00;1.00;5;12.30"

    def test_takes_last_matching_row(self):
        from cellscan.decoders.lte.parsers import parse_metrics_csv

        text = f"{self.HEADER}\n{self.ROW_1}\n{self.ROW_2}\n#eof\n"
        metrics = parse_metrics_csv(text, pci=100)
        assert metrics is not None
        assert metrics.rsrp_dbm == -90.25
        assert metrics.snr_db == 18.25

    def test_no_matching_pci_returns_none(self):
        from cellscan.decoders.lte.parsers import parse_metrics_csv

        text = f"{self.HEADER}\n{self.ROW_1}\n"
        assert parse_metrics_csv(text, pci=999) is None

    def test_empty_text_returns_none(self):
        from cellscan.decoders.lte.parsers import parse_metrics_csv

        assert parse_metrics_csv("", pci=100) is None
        assert parse_metrics_csv("garbage, no header\n", pci=100) is None


def test_build_cell_report_populates_rsrp_and_snr_from_metrics():
    from cellscan.decoders.lte.parsers import ParsedMetrics

    metrics = ParsedMetrics(rsrp_dbm=-90.25, snr_db=18.25)
    report = build_cell_report(
        M2_LOG,
        centre_freq_hz=1845000000.0,
        timestamp_utc="2026-08-17T00:00:00Z",
        decoder="srsran_4g@test",
        source="sigmf:test",
        metrics=metrics,
    )
    assert report.rsrp_dbm == -90.25
    assert report.snr_db == 18.25
    assert report.rssi_dbm is None  # docs/ROADMAP.md M8: never available from this CSV
    assert report.rsrq_db is None
    assert report.extra["power_calibrated"] is False


def test_build_cell_report_without_metrics_leaves_power_fields_null():
    report = build_cell_report(
        M2_LOG,
        centre_freq_hz=1845000000.0,
        timestamp_utc="2026-08-17T00:00:00Z",
        decoder="srsran_4g@test",
        source="sigmf:test",
    )
    assert report.rsrp_dbm is None
    assert report.snr_db is None
    assert "power_calibrated" not in report.extra


def test_build_cell_report_populates_rssi_from_caller_supplied_value():
    """docs/ROADMAP.md M9 item 3: rssi_dbm is the caller's own capture-level
    figure (ota:rms_dbfs + ota:reference_level_readback_dbm), passed in --
    not derived from srsue's output at all."""
    report = build_cell_report(
        M2_LOG,
        centre_freq_hz=1845000000.0,
        timestamp_utc="2026-08-17T00:00:00Z",
        decoder="srsran_4g@test",
        source="sigmf:test",
        rssi_dbm=-63.5,
    )
    assert report.rssi_dbm == -63.5
    assert report.rsrq_db is None  # docs/ROADMAP.md M8: never available from srsue
    assert report.extra["power_calibrated"] is False


def test_build_cell_report_rssi_populated_even_when_no_cell_found():
    """rssi_dbm describes the capture, not the decode -- an unverified
    report (no cell found at all) still carries it."""
    report = build_cell_report(
        NO_CELL_LOG,
        centre_freq_hz=772000000.0,
        timestamp_utc="2026-08-17T00:00:00Z",
        decoder="srsran_4g@test",
        source="sigmf:test",
        rssi_dbm=-80.0,
    )
    assert report.confidence == "unverified"
    assert report.rssi_dbm == -80.0
    assert report.extra["power_calibrated"] is False
