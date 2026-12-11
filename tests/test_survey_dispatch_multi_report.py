# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-report (LTE thin decoder, M21.2) handling in the dispatch layer:
`_srsue_retry_detail`, `_decode_hint_detail`, `_decode_path_detail` and
`_lte_cross_check_warnings`. Hardware-free; reports are plain stand-ins."""
from __future__ import annotations

from types import SimpleNamespace

import tools.survey_dispatch_capture as dc


def _report(pci=None, extra=None, decoder="test", **kw):
    return SimpleNamespace(pci=pci, extra=extra if extra is not None else {}, decoder=decoder, **kw)


_RETRY = {"enabled": True, "attempted": True, "trigger": "timeout", "retry": {"x": 1}}
_HINT = {"used": True, "path": "hinted"}
_DECODE_PATH = {
    "path": "thin_plus_fallback",
    "fallback": {"trigger": ["no_sib1"]},
    "candidate_search": {"cells": [{"pci": 10, "sources": ["a"]}, {"pci": 20, "sources": ["b"]}]},
}


def test_single_report_retry_and_hint_unchanged():
    r = _report(extra={"srsue_retry": _RETRY, "decode_hint": _HINT})
    assert dc._srsue_retry_detail([r]) == {"attempted": True, "trigger": "timeout", "retry": {"x": 1}}
    assert dc._decode_hint_detail(True, {"n_rb": 75}, [r]) == {
        "offered": True, "used": True, "path": "hinted"}


def test_tool_built_first_srsue_built_second_takes_values_from_second():
    tool = _report(pci=10, extra={"decode_path": _DECODE_PATH})
    srsue = _report(pci=20, extra={"srsue_retry": _RETRY, "decode_hint": _HINT})
    assert dc._srsue_retry_detail([tool, srsue]) == {
        "attempted": True, "trigger": "timeout", "retry": {"x": 1}}
    assert dc._decode_hint_detail(True, None, [tool, srsue]) == {
        "offered": False, "used": True, "path": "hinted"}


def test_no_report_carries_key_same_as_before():
    reports = [_report(pci=10), _report(pci=20)]
    assert dc._srsue_retry_detail(reports) is None
    assert dc._decode_hint_detail(True, None, reports) == {
        "offered": False, "used": False, "path": None}
    assert dc._decode_path_detail(reports) is None


def test_decode_path_detail_only_when_present():
    assert dc._decode_path_detail(None) is None
    tool = _report(pci=10, extra={"decode_path": _DECODE_PATH})
    assert dc._decode_path_detail([tool, _report(pci=20)]) == {
        "path": "thin_plus_fallback", "fallback_trigger": ["no_sib1"],
        "candidate_pcis": [10, 20],
    }
    no_fallback = {"path": "thin", "fallback": None, "candidate_search": {"cells": []}}
    assert dc._decode_path_detail([_report(extra={"decode_path": no_fallback})]) == {
        "path": "thin", "fallback_trigger": None, "candidate_pcis": []}


def test_cross_check_single_report_wording_unchanged():
    w = dc._lte_cross_check_warnings(1841.5e6, 119, 100, [_report(pci=120)])
    assert w == [
        "lte 1841.500 MHz: srsue Found Cell PCI 120 disagrees with the classified "
        "PCI 119 -- recorded, not reconciled"
    ]
    assert dc._lte_cross_check_warnings(1841.5e6, 119, 100, [_report(pci=119)]) == []


def test_cross_check_several_reports_including_classified_pci_no_warning():
    reports = [_report(pci=119, decoder="tool"), _report(pci=7, decoder="srsue")]
    assert dc._lte_cross_check_warnings(1841.5e6, 119, 100, reports) == []


def test_cross_check_several_reports_excluding_classified_pci_one_neutral_warning():
    reports = [_report(pci=5, decoder="tool"), _report(pci=7, decoder="srsue")]
    w = dc._lte_cross_check_warnings(1841.5e6, 119, 100, reports)
    assert len(w) == 1
    assert "decoded PCIs [5, 7]" in w[0] and "srsue, tool" in w[0]
    assert "do not include the classified PCI 119" in w[0]
    assert "Found Cell" not in w[0]


def test_cross_check_several_classified_pcis_any_match_is_enough():
    reports = [_report(pci=5), _report(pci=7)]
    assert dc._lte_cross_check_warnings(1.0e9, None, None, reports, expected_pcis=[7, 9]) == []
    assert len(dc._lte_cross_check_warnings(1.0e9, None, None, reports, expected_pcis=[8, 9])) == 1


# -- M26: timing is counted per capture job, not per cell ----------------------------


def test_several_cells_from_one_capture_count_its_time_once():
    job = {"technology": "wcdma", "capture_job_id": "sigmf:cap1", "capture_s": 7.0, "decode_s": 80.0}
    rows = [dict(job, centre_hz=944.8e6, outcome="decoded") for _ in range(3)]
    rows.append({"technology": "wcdma", "capture_job_id": "sigmf:cap2", "capture_s": 8.0,
                 "decode_s": 20.0, "centre_hz": 957.4e6, "outcome": "decoded"})
    summary = dc._summarize_row_timings(rows)["wcdma"]
    assert summary["count"] == 2 and summary["finding_rows"] == 4
    assert summary["capture_s_total"] == 15.0 and summary["decode_s_total"] == 100.0
    assert summary["raw_capture_s_total"] == 29.0 and summary["raw_decode_s_total"] == 260.0
    assert summary["mean_s"] == 57.5


def test_a_row_without_a_job_id_is_its_own_job_and_technologies_do_not_merge():
    rows = [
        {"technology": "lte", "capture_s": 5.0, "decode_s": None, "outcome": "decode_failed"},
        {"technology": "lte", "capture_s": 5.0, "decode_s": None, "outcome": "decode_failed"},
        {"technology": "gsm", "capture_job_id": "sigmf:x", "capture_s": 1.0, "decode_s": 2.0},
        {"technology": "lte", "capture_job_id": "sigmf:x", "capture_s": 3.0, "decode_s": 4.0},
    ]
    summary = dc._summarize_row_timings(rows)
    assert summary["lte"]["count"] == 3 and summary["lte"]["capture_s_total"] == 13.0
    assert summary["gsm"]["count"] == 1
