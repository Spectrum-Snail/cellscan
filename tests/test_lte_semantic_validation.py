# SPDX-License-Identifier: AGPL-3.0-or-later
"""D48 (docs/ARCHITECTURE.md, successor to D38/D40(c)): srsue prints
"Found Cell:" the instant a PBCH CRC-16 passes (srsue/src/phy/search.cc:204),
*before* its own `srsran_cell_isvalid()` check runs -- and that CRC is short
enough to pass falsely. A false pass observed live (PCI=1,
PRB=150 -- a dl-Bandwidth codepoint TS 36.331 §6.2.2's MIB `ENUMERATED`
cannot encode) used to become a `partial` CellReport because
`parse_found_cell` took the first "Found Cell:" line unconditionally.

These tests cover `found_cell_violations`, `parse_found_cells`,
`parse_rejected_found_cells`, the now-filtering `parse_found_cell`, and
`build_cell_report`'s `extra["rejected_found_cells"]` diagnostic -- built by
inserting a synthetic out-of-spec "Found Cell:" line, in srsue's exact print
format, ahead of the synthetic fixtures tests/test_lte_parsers.py already uses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cellscan.decoders.lte.parsers import (
    VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,
    VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK,
    VIOLATION_PCI_OUT_OF_RANGE,
    ParsedFoundCell,
    RejectedFoundCell,
    build_cell_report,
    found_cell_violations,
    parse_found_cell,
    parse_found_cells,
    parse_rejected_found_cells,
)
from cellscan.model.lte_constants import (
    LTE_MIB_DL_BANDWIDTH_PRB,
    LTE_PBCH_ANTENNA_PORT_COUNTS,
    LTE_PCI_COUNT,
    LTE_PRB_TO_BANDWIDTH_HZ,
)

DATA = Path(__file__).parent / "data"

M2_LOG = (DATA / "srsue_sib1_decoded.log").read_text()
NO_CELL_LOG = (DATA / "srsue_no_cell_stdrates.log").read_text()
MIB_ONLY_LOG = (DATA / "srsue_synthetic_mib_only.log").read_text()

_BUILD_KW = dict(
    centre_freq_hz=1845000000.0,
    timestamp_utc="2000-01-01T00:00:00Z",
    decoder="srsran_4g@6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16",
    source="sigmf:test",
)


def _found_cell_line(*, pci: int, prb: int, ports: int = 2, mode: str = "FDD",
                      cp: str = "Normal", cfo_khz: float = 0.3) -> str:
    """One line in srsue's exact print format
    (srsue/src/phy/search.cc:204): "Found Cell:  Mode=%s, PCI=%d, PRB=%d,
    Ports=%d, CP=%s, CFO=%.1f KHz"."""
    return (
        f"Found Cell:  Mode={mode}, PCI={pci}, PRB={prb}, Ports={ports}, "
        f"CP={cp}, CFO={cfo_khz:.1f} KHz\n"
    )


# ---------------------------------------------------------------------------
# 1. valid log -- accepted unchanged
# ---------------------------------------------------------------------------


def test_valid_log_accepted_unchanged():
    report = build_cell_report(M2_LOG, **_BUILD_KW)
    assert report.confidence == "decoded"
    assert report.pci == 100
    assert report.bandwidth_hz == 15e6
    assert "rejected_found_cells" not in report.extra


# ---------------------------------------------------------------------------
# 2. valid MIB-only log -- still partial
# ---------------------------------------------------------------------------


def test_mib_only_log_still_partial():
    report = build_cell_report(MIB_ONLY_LOG, **_BUILD_KW)
    assert report.confidence == "partial"
    assert report.pci == 100
    assert report.bandwidth_hz == LTE_PRB_TO_BANDWIDTH_HZ[50]
    assert "rejected_found_cells" not in report.extra


# ---------------------------------------------------------------------------
# 3. single out-of-spec Found Cell line, PRB=150 / PRB=125, nothing else
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_prb", [150, 125])
def test_single_invalid_prb_line_yields_unverified_report(bad_prb):
    text = _found_cell_line(pci=1, prb=bad_prb)
    report = build_cell_report(text, **_BUILD_KW)

    assert report.confidence == "unverified"
    assert report.pci is None
    assert report.bandwidth_hz is None
    assert report.plmn is None

    rejected = report.extra["rejected_found_cells"]
    assert len(rejected) == 1
    assert rejected[0]["violations"] == [VIOLATION_DL_PRB_NOT_MIB_ENCODABLE]
    assert rejected[0]["pci"] == 1
    assert rejected[0]["prb"] == bad_prb

    assert "dl_prb" not in report.extra
    assert "n_ports" not in report.extra


# ---------------------------------------------------------------------------
# 4. every standard PRB accepted; various invalid PRBs rejected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prb", sorted(LTE_MIB_DL_BANDWIDTH_PRB))
def test_every_standard_prb_accepted(prb):
    text = _found_cell_line(pci=1, prb=prb)
    report = build_cell_report(text, **_BUILD_KW)
    assert report.confidence == "partial"
    assert report.pci == 1
    assert report.bandwidth_hz == LTE_PRB_TO_BANDWIDTH_HZ[prb]
    assert "rejected_found_cells" not in report.extra


@pytest.mark.parametrize("prb", [0, 1, 7, 101, 110, 125, 150])
def test_invalid_prb_rejected(prb):
    text = _found_cell_line(pci=1, prb=prb)
    report = build_cell_report(text, **_BUILD_KW)
    assert report.confidence == "unverified"
    assert report.pci is None


# ---------------------------------------------------------------------------
# 5/6. PCI range
# ---------------------------------------------------------------------------


def test_pci_504_rejected_out_of_range():
    text = _found_cell_line(pci=LTE_PCI_COUNT, prb=50)
    report = build_cell_report(text, **_BUILD_KW)
    assert report.confidence == "unverified"
    assert report.extra["rejected_found_cells"][0]["violations"] == [
        VIOLATION_PCI_OUT_OF_RANGE
    ]


@pytest.mark.parametrize("pci", [0, LTE_PCI_COUNT - 1])
def test_pci_boundary_values_accepted(pci):
    text = _found_cell_line(pci=pci, prb=50)
    report = build_cell_report(text, **_BUILD_KW)
    assert report.confidence == "partial"
    assert report.pci == pci


# ---------------------------------------------------------------------------
# 7. antenna port count
# ---------------------------------------------------------------------------


def test_three_ports_rejected():
    text = _found_cell_line(pci=1, prb=50, ports=3)
    report = build_cell_report(text, **_BUILD_KW)
    assert report.confidence == "unverified"
    assert report.extra["rejected_found_cells"][0]["violations"] == [
        VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK
    ]


@pytest.mark.parametrize("ports", list(LTE_PBCH_ANTENNA_PORT_COUNTS))
def test_valid_port_counts_accepted(ports):
    text = _found_cell_line(pci=1, prb=50, ports=ports)
    report = build_cell_report(text, **_BUILD_KW)
    assert report.confidence == "partial"
    assert report.extra["n_ports"] == ports


# ---------------------------------------------------------------------------
# 8. invalid line followed by a valid Found Cell + Found PLMN
# ---------------------------------------------------------------------------


def test_invalid_line_before_valid_log_uses_only_the_valid_one():
    bad_line = _found_cell_line(pci=1, prb=150, ports=2)
    text = bad_line + M2_LOG

    report = build_cell_report(text, **_BUILD_KW)

    # Built from the fixture's own valid line, not the injected one.
    assert report.confidence == "decoded"
    assert report.pci == 100
    assert report.bandwidth_hz == 15e6
    assert report.plmn is not None
    assert report.plmn.mcc == "001"

    rejected = report.extra["rejected_found_cells"]
    assert len(rejected) == 1
    assert rejected[0]["pci"] == 1
    assert rejected[0]["prb"] == 150

    # The invalid line's fields appear nowhere else.
    assert report.pci != 1
    assert report.extra["dl_prb"] != 150


# ---------------------------------------------------------------------------
# 9. bandwidth-consistency invariant for every accepted report
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prb", sorted(LTE_MIB_DL_BANDWIDTH_PRB))
def test_bandwidth_matches_extra_dl_prb_by_construction(prb):
    text = _found_cell_line(pci=1, prb=prb)
    report = build_cell_report(text, **_BUILD_KW)
    assert report.bandwidth_hz == LTE_PRB_TO_BANDWIDTH_HZ[report.extra["dl_prb"]]


# ---------------------------------------------------------------------------
# 10. Stage C non-substitution -- the rejected report never seeds a
#     cross-check warning nor a decoded/partial finding.
# ---------------------------------------------------------------------------


def test_stage_c_never_substituted_by_a_rejected_found_cell_line():
    import tools.survey_dispatch_capture as dc

    from cellscan.model.survey_finding import SurveyOutcome
    from cellscan.survey.dispatch import findings_for_reports

    text = _found_cell_line(pci=1, prb=150, ports=2)
    report = build_cell_report(text, **_BUILD_KW)

    assert report.pci is None

    warnings = dc._lte_cross_check_warnings(
        report.centre_freq_hz, 319, 100, [report]
    )
    assert warnings == []

    pairs = findings_for_reports(
        [report],
        tile_index=None,
        surrogate_margin_db=None,
        runner_up=None,
        runner_up_margin_db=None,
        detail={"localized_pci": 319, "n_rb": 100},
    )
    assert len(pairs) == 1
    finding, out_report = pairs[0]
    assert finding.outcome == SurveyOutcome.UNVERIFIED
    assert finding.detail["localized_pci"] == 319
    assert finding.detail["n_rb"] == 100
    assert out_report.pci != 319
    assert out_report.pci is None


# ---------------------------------------------------------------------------
# 11. found_cell_violations -- pure function, including multiple at once
# ---------------------------------------------------------------------------


def test_found_cell_violations_empty_for_valid_cell():
    cell = ParsedFoundCell(mode="FDD", pci=100, prb=75, n_ports=2, cp="Normal", cfo_hz=300.0)
    assert found_cell_violations(cell) == ()


def test_found_cell_violations_single_pci():
    cell = ParsedFoundCell(mode="FDD", pci=504, prb=50, n_ports=2, cp="Normal", cfo_hz=0.0)
    assert found_cell_violations(cell) == (VIOLATION_PCI_OUT_OF_RANGE,)


def test_found_cell_violations_single_prb():
    cell = ParsedFoundCell(mode="FDD", pci=1, prb=150, n_ports=2, cp="Normal", cfo_hz=0.0)
    assert found_cell_violations(cell) == (VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,)


def test_found_cell_violations_single_ports():
    cell = ParsedFoundCell(mode="FDD", pci=1, prb=50, n_ports=3, cp="Normal", cfo_hz=0.0)
    assert found_cell_violations(cell) == (VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK,)


def test_found_cell_violations_all_three_in_order():
    cell = ParsedFoundCell(mode="FDD", pci=504, prb=150, n_ports=3, cp="Normal", cfo_hz=0.0)
    assert found_cell_violations(cell) == (
        VIOLATION_PCI_OUT_OF_RANGE,
        VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,
        VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK,
    )


def test_rejected_found_cell_as_diagnostic():
    cell = ParsedFoundCell(mode="FDD", pci=1, prb=150, n_ports=2, cp="Normal", cfo_hz=-1200.0)
    rejected = RejectedFoundCell(cell=cell, violations=(VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,))
    diag = rejected.as_diagnostic()
    assert diag == {
        "pci": 1,
        "prb": 150,
        "n_ports": 2,
        "cp": "Normal",
        "mode": "FDD",
        "cfo_hz": -1200.0,
        "violations": [VIOLATION_DL_PRB_NOT_MIB_ENCODABLE],
    }


# ---------------------------------------------------------------------------
# parse_found_cells / parse_rejected_found_cells / parse_found_cell ordering
# ---------------------------------------------------------------------------


def test_parse_found_cells_returns_all_lines_in_order():
    bad_line = _found_cell_line(pci=1, prb=150, ports=2)
    text = bad_line + M2_LOG
    cells = parse_found_cells(text)
    assert len(cells) == 2
    assert cells[0].pci == 1 and cells[0].prb == 150
    assert cells[1].pci == 100 and cells[1].prb == 75


def test_parse_rejected_found_cells_only_the_invalid_ones():
    bad_line = _found_cell_line(pci=1, prb=150, ports=2)
    text = bad_line + M2_LOG
    rejected = parse_rejected_found_cells(text)
    assert len(rejected) == 1
    assert rejected[0].cell.pci == 1


def test_parse_found_cell_skips_invalid_and_returns_first_valid():
    bad_line = _found_cell_line(pci=1, prb=150, ports=2)
    text = bad_line + M2_LOG
    cell = parse_found_cell(text)
    assert cell is not None
    assert cell.pci == 100


def test_parse_found_cell_none_when_all_lines_invalid():
    text = _found_cell_line(pci=1, prb=150, ports=2) + _found_cell_line(pci=505, prb=50, ports=2)
    assert parse_found_cell(text) is None


def test_parse_found_cell_absent_in_no_cell_log_unchanged():
    assert parse_found_cell(NO_CELL_LOG) is None


# ---------------------------------------------------------------------------
# 12. srsue_runner timeout/process behaviour is unchanged by this change --
# no new test needed here; confirmed covered by tests/test_srsue_runner.py
# (subprocess timeout handling) and tests/test_lte_plugin.py (the plugin's
# use of srsue_runner). This module never touches srsue_runner.py or the
# subprocess boundary.
# ---------------------------------------------------------------------------

