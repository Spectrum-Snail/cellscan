# SPDX-License-Identifier: AGPL-3.0-or-later
"""GSM parser tests with generated frame bytes and synthetic output counters."""

from __future__ import annotations

from pathlib import Path

from cellscan.decoders.gsm.parsers import (
    ParsedSystemInformation3,
    build_cell_report,
    parse_frames,
    parse_system_information_3,
)
from cellscan.model.gsm_constants import CHANNEL_SPACING_HZ
from tests.gsm_si_packer import pack_si3

DATA = Path(__file__).parent / "data"

# Synthetic `grgsm_decode -v` output with 21
# identical SI3 frames among paging and other RR messages.
# Identity: MCC 001 MNC 01, LAC 0x0101, cell identity 0x0102 (invented).
SPIKE_LOG = (DATA / "grgsm_bcch_si3.log").read_text()

# The lines before the first SI3 frame -- other System Information types
# decode fine, just not SI3, so identity fields stay null.
NO_SI3_LOG = (DATA / "grgsm_bcch_no_si3.log").read_text()

NO_FRAMES_LOG = ""

_SYNTHETIC_SI3_FRAME = pack_si3("001", "01", lac=0x0101, cell_identity=0x0102)


def test_parse_frames_from_si3_log_finds_21_si3_frames():
    frames = parse_frames(SPIKE_LOG)
    si3_frames = [f for f in frames if parse_system_information_3(f) is not None]
    assert len(si3_frames) == 21
    assert all(f == _SYNTHETIC_SI3_FRAME for f in si3_frames)


def test_parse_system_information_3_from_synthetic_frame():
    si3 = parse_system_information_3(_SYNTHETIC_SI3_FRAME)
    assert si3 == ParsedSystemInformation3(
        cell_identity=0x0102, mcc="001", mnc="01", lac=0x0101
    )


def test_parse_system_information_3_rejects_non_si3_message():
    # message type byte (index 2) is 0x1a -- System Information Type 2, not 3
    si2_frame = bytes.fromhex(
        "59061a00000000000000000000001efd00000000000000ff780000"
    )
    assert parse_system_information_3(si2_frame) is None


def test_parse_system_information_3_rejects_short_frame():
    assert parse_system_information_3(bytes.fromhex("49061b8215")) is None


def test_build_cell_report_decoded_from_si3_log():
    report = build_cell_report(
        SPIKE_LOG,
        centre_freq_hz=945_800_000.0,
        timestamp_utc="2000-01-01T00:00:00Z",
        decoder="gr-gsm@test",
        source="sigmf:synthetic_gsm_bcch",
        rssi_dbm=-67.5,
    )
    assert report.schema_version == "1.0"
    assert report.technology == "gsm"
    assert report.confidence == "decoded"
    assert report.centre_freq_hz == 945_800_000.0
    assert report.bandwidth_hz == CHANNEL_SPACING_HZ
    assert report.arfcn == 54
    assert report.band is None  # GSM has no numeric band; name lives in extra
    assert report.cell_id == "257-258"
    assert report.pci is None
    assert report.plmn is not None
    assert report.plmn.mcc == "001"
    assert report.plmn.mnc == "01"
    assert report.tac_lac == 0x0101
    assert report.rssi_dbm == -67.5
    assert report.rsrp_dbm is None
    assert report.rsrq_db is None
    assert report.snr_db is None
    assert report.extra["bsic"] is None
    assert report.extra["gsm_band"] == "P-GSM-900"
    assert report.extra["power_calibrated"] is False


def test_build_cell_report_partial_when_no_si3_seen():
    report = build_cell_report(
        NO_SI3_LOG,
        centre_freq_hz=945_800_000.0,
        timestamp_utc="t",
        decoder="d",
        source="s",
    )
    assert report.confidence == "partial"
    assert report.bandwidth_hz == CHANNEL_SPACING_HZ
    assert report.arfcn == 54
    assert report.cell_id is None
    assert report.plmn is None
    assert report.tac_lac is None


def test_build_cell_report_unverified_when_nothing_decoded():
    report = build_cell_report(
        NO_FRAMES_LOG,
        centre_freq_hz=945_800_000.0,
        timestamp_utc="t",
        decoder="d",
        source="s",
    )
    assert report.confidence == "unverified"
    assert report.bandwidth_hz is None
    assert report.arfcn == 54  # geometry-only, independent of decode outcome
    assert report.cell_id is None
    assert report.plmn is None


def test_build_cell_report_band_none_outside_populated_gsm_bands():
    report = build_cell_report(
        NO_FRAMES_LOG,
        centre_freq_hz=100_000_000.0,  # outside every transcribed GSM band
        timestamp_utc="t",
        decoder="d",
        source="s",
    )
    assert report.arfcn is None
    assert "gsm_band" not in report.extra
    assert report.extra["bsic"] is None
