# SPDX-License-Identifier: AGPL-3.0-or-later
"""M21.2: `LtePlugin(thin_decoder=True)` -- tool-first decode with the srsue
fallback (docs/ARCHITECTURE.md D61, docs/LTE_THIN_DECODER_STUDY_20261001.md).

No hardware, no tool binary, no IQ. `sib1_tool.run_sib1_tool`,
`lte_cellsearch.scan_capture`, `_resample_to_23p04` and (for the merge tests)
the srsue fallback itself are replaced by fakes; the tool's output is parsed
from the synthetic `tests/data/lte_sib1_*.jsonl` fixtures (invented identities, payloads made by
tools/lte_sib1_file/gen_lte_sib1_synth) with the real `parse_jsonl` / `report_fields`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

import cellscan.decoders.lte.plugin as plugin_module
from cellscan.capture.base import CaptureResult
from cellscan.decoders.lte import sib1_tool
from cellscan.decoders.lte.plugin import LtePlugin
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.survey import lte_cellsearch

_DATA = Path(__file__).parent / "data"
M2_LOG = (_DATA / "srsue_sib1_decoded.log").read_text()

_RATE = {25: 7_680_000.0, 50: 15_360_000.0, 75: 23_040_000.0, 100: 30_720_000.0}

# fixture -> (its own PCI): decoded unless noted
F_DECODED_FDD = "lte_sib1_decoded_fdd.jsonl"          # PCI 101, decoded, 0x0000101, PLMN 001/07
F_DECODED_WITH_REJECTION = "lte_sib1_decoded_with_false_pass.jsonl"  # PCI 121, decoded, 1 rejected MIB
F_SECTOR_A = "lte_sib1_decoded_sector_a.jsonl"            # PCI 111, decoded, 0x0000201, PLMN 001/05
F_SECTOR_B = "lte_sib1_decoded_sector_b.jsonl"            # PCI 112, decoded, 0x0000202
F_DECODED_TDD = "lte_sib1_decoded_tdd.jsonl"      # PCI 102, decoded, TDD
F_PARTIAL = "lte_sib1_mib_only.jsonl"    # PCI 122, partial (MIB confirmed, no SIB1)
F_NOTHING = "lte_sib1_nothing.jsonl"         # PCI 131, unverified
F_WRONG_BANDWIDTH = "lte_sib1_rejected_prb_ne_file_rate.jsonl"  # PCI 141, unverified, 32 rejected


# ---------------------------------------------------------------------------
# Builders and fakes
# ---------------------------------------------------------------------------


def _capture(tmp_path: Path, rate_hz: float, *, centre_hz: float = 1840e6,
             name: str = "cap") -> CaptureResult:
    data_path = tmp_path / f"{name}.sigmf-data"
    data_path.write_bytes(b"\x00" * 64)
    meta_path = data_path.with_suffix(".sigmf-meta")
    meta_path.write_text(json.dumps({
        "global": {"ota:reference_level_readback_dbm": -30.0},
        "captures": [{"core:datetime": "2026-10-02T10:00:00Z", "core:frequency": centre_hz}],
        "annotations": [{"ota:rms_dbfs": -71.0}],
    }))
    return CaptureResult(
        data_path=data_path, meta_path=meta_path, requested_rate_hz=rate_hz,
        actual_rate_hz=rate_hz, rate_verified=True, decimation="1 / 2",
        actual_centre_hz=centre_hz, sample_count=1000, quality_passed=True,
        dropped_sample_count=0, stream_unstable=False,
        reference_level_readback_dbm=0.0, reference_level_verified=True,
    )


def _run(fixture: str, *, pci: int | None = None, frame_type: str | None = None) -> sib1_tool.Sib1ToolRun:
    run = sib1_tool.parse_jsonl((_DATA / fixture).read_text())
    start = run.start
    if pci is not None:
        start = dataclasses.replace(start, pci=pci)
    if frame_type is not None:
        start = dataclasses.replace(start, frame_type=frame_type)
    return dataclasses.replace(run, start=start)


def _result(run: sib1_tool.Sib1ToolRun | None, pci: int, **over: Any) -> sib1_tool.Sib1ToolResult:
    base: dict[str, Any] = dict(
        pci=pci, command=("lte_sib1_file",), returncode=0, timed_out=False, elapsed_s=0.5,
        stderr_tail="", run=run, error=None, wisdom_extended=False,
    )
    base.update(over)
    return sib1_tool.Sib1ToolResult(**base)


class FakeTool:
    """`run_sib1_tool` stand-in. `outcomes[pci]` (or `outcomes[(pci, frame_type)]`)
    is a `sib1_tool.Sib1ToolRun`, the string `"timeout"`, or an exception to raise."""

    def __init__(self, outcomes: dict[Any, Any]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, Any]] = []

    def __call__(self, iq_path: Path, **kwargs: Any) -> sib1_tool.Sib1ToolResult:
        self.calls.append({"iq_path": iq_path, **kwargs})
        pci, ft = kwargs["pci"], kwargs["frame_type"]
        outcome = self.outcomes.get((pci, ft), self.outcomes.get(pci))
        if isinstance(outcome, Exception):
            raise outcome
        if outcome == "timeout":
            return _result(None, pci, timed_out=True, returncode=None,
                           error="timeout after 60 s", elapsed_s=60.0)
        assert outcome is not None, f"unexpected tool call {pci}/{ft}"
        return _result(outcome, pci)


def _helper_cand(pci: int, n_rb: int, *, frame_type: str = "fdd", cfo_hz: float = 275.0,
                 mib_found: bool = True) -> lte_cellsearch.HelperCandidate:
    return lte_cellsearch.HelperCandidate(
        n_id_2=pci % 3, pci=pci, cp="Normal", frame_type=frame_type, peak=1.0, psr=9.0,
        detect_ratio=5.0, cfo_hz=cfo_hz, mib_found=mib_found, n_rb=n_rb, nof_ports=2,
        phich=None, sfn=4, mib_offset_samples=0, confirming_offset_samples=0,
        first_crc_pass=None, crc_passes=2, mib_attempts=3, search_cfo_hz=0.0,
        frames_used=10, samples=1000,
    )


class FakeSearch:
    def __init__(self, cells: list[Any] | None = None, *, error: str | None = None,
                 raises: Exception | None = None) -> None:
        self.cells, self.error, self.raises = cells or [], error, raises
        self.calls: list[dict[str, Any]] = []

    def __call__(self, meta_path: Path, centres_hz: Any, **kwargs: Any) -> list[Any]:
        self.calls.append({"meta_path": meta_path, "centres_hz": list(centres_hz), **kwargs})
        if self.raises is not None:
            raise self.raises
        return [lte_cellsearch.CentreResult(
            centre_hz=float(centres_hz[0]), capture_index=None, capture_id=None,
            input_rate_hz=1e6, decimation=16, offset_hz=0.0, window_s=2.0,
            passband_clipped=False, candidates=list(self.cells), error=self.error,
        )]


def _srsue_report(pci: int | None, confidence: str = "decoded", *, plmn: Plmn | None = None,
                  tac: int | None = None, cell_id: str | None = None) -> CellReport:
    extra: dict[str, Any] = {
        "n_ports": 2, "cp": "normal", "cfo_hz": 300.0, "mode": "FDD", "dl_prb": 25,
        "decode_timing": {"passes": [{"pass": "first", "elapsed_s": 1.5}]},
        "srsue_retry": {"enabled": False, "attempted": False, "trigger": None,
                        "first_pass": {}, "retry_timeout_s": 60.0, "retry": None},
    }
    if cell_id is not None:
        extra.update(enb_id=int(cell_id, 16) >> 8, cell_sector_id=int(cell_id, 16) & 0xFF,
                     cell_barred=False, freq_band_indicator=3)
    return CellReport(
        schema_version=SCHEMA_VERSION, technology="lte", timestamp_utc="2026-10-02T10:00:00Z",
        centre_freq_hz=1840e6, bandwidth_hz=5e6 if pci is not None else None, arfcn=None,
        band=None, cell_id=cell_id, pci=pci, plmn=plmn, tac_lac=tac, rssi_dbm=-101.0,
        rsrp_dbm=None, rsrq_db=None, snr_db=None, decoder=plugin_module._DECODER_VERSION,
        source="sigmf:cap", confidence=confidence, extra=extra,
    )


@pytest.fixture
def env(monkeypatch):
    """Installs a fake tool and a fake cell search; srsue is the *real*
    `_srsue_decode*` unless a test patches it, with `run_srsue_with_reason`
    failing the test if it is reached unexpectedly."""
    class Env:
        tool = FakeTool({})
        search = FakeSearch()
        srsue_calls: list[Any] = []
        resamples: list[Path] = []

    e = Env()

    def install_tool(outcomes: dict[Any, Any]) -> FakeTool:
        e.tool = FakeTool(outcomes)
        monkeypatch.setattr(sib1_tool, "run_sib1_tool", e.tool)
        return e.tool

    def install_search(*args: Any, **kwargs: Any) -> FakeSearch:
        e.search = FakeSearch(*args, **kwargs)
        monkeypatch.setattr(lte_cellsearch, "scan_capture", e.search)
        return e.search

    def forbid_srsue() -> None:
        def boom(*a: Any, **k: Any) -> Any:
            raise AssertionError("srsue must not run")
        monkeypatch.setattr(plugin_module, "run_srsue_with_reason", boom)

    def fake_srsue_report(report: CellReport | Exception) -> list[Any]:
        calls: list[Any] = []

        def fake(self, capture, *hint):  # `_srsue_decode` / `_srsue_decode_with_hint`
            calls.append(hint)
            if isinstance(report, Exception):
                raise report
            return [report]

        monkeypatch.setattr(LtePlugin, "_srsue_decode", lambda self, capture: fake(self, capture))
        monkeypatch.setattr(LtePlugin, "_srsue_decode_with_hint",
                            lambda self, capture, hint: fake(self, capture, hint))
        return calls

    def fake_resample(tmp_path: Path) -> list[Path]:
        calls: list[Path] = []
        resampled_data = tmp_path / "cap_rs.sigmf-data"
        resampled_data.write_bytes(b"\x00" * 64)

        def resample(meta_path: Path) -> Path:
            calls.append(meta_path)
            return tmp_path / "cap_rs.sigmf-meta"

        monkeypatch.setattr(plugin_module, "_resample_to_23p04", resample)
        monkeypatch.setattr(
            plugin_module, "read_capture_result",
            lambda meta: dataclasses.replace(
                _capture(tmp_path, 23_040_000.0, name="cap_rs"), data_path=resampled_data),
        )
        return calls

    e.install_tool, e.install_search = install_tool, install_search
    e.forbid_srsue, e.fake_srsue_report, e.fake_resample = forbid_srsue, fake_srsue_report, fake_resample
    install_tool({})
    install_search()
    return e


def _cells(*specs: tuple[int, int]) -> dict[str, Any]:
    """A decode hint carrying Stage C cells `(pci, n_rb)`."""
    return {"cells": [{"pci": p, "n_rb": n, "cfo_hz": 1250.0, "frame_type": "fdd"} for p, n in specs]}


def _thin(**kw: Any) -> LtePlugin:
    return LtePlugin(thin_decoder=True, **kw)


# ---------------------------------------------------------------------------
# 1. flag off: today's behaviour
# ---------------------------------------------------------------------------


def test_flag_off_never_touches_the_tool_or_the_cell_search_and_adds_no_extra_keys(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not be called with the flag off")

    monkeypatch.setattr(sib1_tool, "run_sib1_tool", boom)
    monkeypatch.setattr(lte_cellsearch, "scan_capture", boom)
    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", lambda *a, **k: (M2_LOG, "stop_markers"))
    capture = _capture(tmp_path, 23_040_000.0)

    plain = LtePlugin().decode(capture)
    hinted = LtePlugin().decode_with_hint(capture, {"n_rb": 75, "cells": [{"pci": 1}]})
    for reports, hint_key in ((plain, False), (hinted, True)):
        assert len(reports) == 1 and reports[0].pci == 100 and reports[0].confidence == "decoded"
        assert reports[0].decoder == plugin_module._DECODER_VERSION
        extra = reports[0].extra
        assert not {"decode_path", "thin_decoder", "rejected_mibs"} & set(extra)
        assert ("decode_hint" in extra) is hint_key
        assert [p["pass"] for p in extra["decode_timing"]["passes"]] == ["first"]
    assert LtePlugin(thin_decoder=False).decode(capture)[0].extra.keys() == plain[0].extra.keys()


# ---------------------------------------------------------------------------
# 2-3. tool-first success
# ---------------------------------------------------------------------------


def test_tool_first_success_single_cell_no_srsue_call(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    capture = _capture(tmp_path, _RATE[50], centre_hz=763.0e6)
    reports = _thin().decode_with_hint(capture, _cells((101, 50)))

    assert len(reports) == 1
    r = reports[0]
    assert (r.pci, r.confidence, r.cell_id, r.tac_lac) == (101, "decoded", "0x0000101", 1)
    assert r.plmn == Plmn(mcc="001", mnc="07")
    assert r.decoder == f"lte_sib1_file+{plugin_module._DECODER_VERSION}"
    assert r.source == "sigmf:cap" and r.centre_freq_hz == 763.0e6
    assert (r.rsrp_dbm, r.rsrq_db, r.snr_db) == (None, None, None)
    assert r.rssi_dbm == -101.0 and r.extra["power_calibrated"] is False
    assert r.band == 28 and r.arfcn is not None
    dp = r.extra["decode_path"]
    assert dp["path"] == "thin" and dp["thin_decoder_enabled"] is True and dp["fallback"] is None
    assert [c["pci"] for c in dp["candidates"]] == [101]
    assert dp["candidates"][0]["sources"] == ["stage_c"]
    assert "thin_decoder" in r.extra and r.extra["rejected_mibs"] == []
    assert len(env.tool.calls) == 1 and env.tool.calls[0]["iq_path"] == capture.data_path
    assert env.search.calls[0]["window_s"] == plugin_module._THIN_CELLSEARCH_WINDOW_S == 2.0
    json.dumps(r.to_dict())  # the whole report, decode_path included, serialises


def test_two_candidates_both_decoded_two_reports_ascending_pci_no_fallback(tmp_path, env):
    env.install_tool({111: _run(F_SECTOR_A), 112: _run(F_SECTOR_B)})
    env.forbid_srsue()
    # hint lists 112 first, the cell search names 111: order is by PCI regardless
    env.install_search([_helper_cand(111, 100)])
    capture = _capture(tmp_path, _RATE[100], centre_hz=1815.1e6)
    reports = _thin().decode_with_hint(capture, _cells((112, 100)))

    assert [r.pci for r in reports] == [111, 112]
    assert [r.cell_id for r in reports] == ["0x0000201", "0x0000202"]
    assert [c["pci"] for c in reports[0].extra["decode_path"]["candidates"]] == [111, 112]
    assert reports[0].extra["decode_path"]["path"] == "thin"
    assert reports[0].extra["decode_path"] == reports[1].extra["decode_path"]
    assert reports[0].extra["decode_path"] is not reports[1].extra["decode_path"]  # no aliasing
    passes = [p["pass"] for p in reports[0].extra["decode_timing"]["passes"]]
    assert passes == ["thin_cellsearch", "thin_sib1_pci111_fdd", "thin_sib1_pci112_fdd"]


# ---------------------------------------------------------------------------
# 4-8. fallback and merge
# ---------------------------------------------------------------------------


def test_no_candidate_decoded_fallback_runs_and_is_emitted(tmp_path, env, monkeypatch):
    env.install_tool({131: _run(F_NOTHING)})
    calls = []
    monkeypatch.setattr(plugin_module, "run_srsue_with_reason",
                        lambda *a, **k: calls.append(k) or (M2_LOG, "stop_markers"))
    capture = _capture(tmp_path, _RATE[75])
    reports = _thin().decode(capture)  # entered through decode(): today's decode() body

    assert len(calls) == 1 and len(reports) == 1
    r = reports[0]
    assert r.pci == 100 and r.decoder == plugin_module._DECODER_VERSION
    assert "decode_hint" not in r.extra and "srsue_retry" in r.extra
    # srsue-path extras are today's; the thin provenance is added
    fb = r.extra["decode_path"]["fallback"]
    assert r.extra["decode_path"]["path"] == "srsue_fallback"
    assert fb["trigger"] == ["no_candidates"] and fb["srsue_report"]["emitted"] is True
    assert [p["pass"] for p in r.extra["decode_timing"]["passes"]] == ["thin_cellsearch", "first"]


def test_no_decoded_cell_trigger_with_candidates(tmp_path, env):
    env.install_tool({131: _run(F_NOTHING)})
    env.fake_srsue_report(_srsue_report(131, "partial"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50)))
    fb = reports[0].extra["decode_path"]["fallback"]
    # M21.3: F_NOTHING is a clean, unverified run, so the second trigger is
    # `confirmed_candidate_unverified` (was `confirmed_candidate_not_decoded`).
    assert fb["trigger"] == ["no_decoded_cell", "confirmed_candidate_unverified"]
    assert fb["pcis_not_decoded"] == [131] and fb["pcis_unverified"] == [131]
    assert fb["pcis_not_evaluated"] == []


def test_two_cell_shape_tool_decodes_A_srsue_decodes_B_two_reports(tmp_path, env):
    env.install_tool({121: _run(F_DECODED_WITH_REJECTION), 122: _run(F_NOTHING, pci=122)})
    plmn = Plmn(mcc="001", mnc="07")
    srsue_calls = env.fake_srsue_report(_srsue_report(122, "decoded", plmn=plmn, tac=1, cell_id="0x0000302"))
    capture = _capture(tmp_path, _RATE[25], centre_hz=942.2e6)
    reports = _thin().decode_with_hint(capture, _cells((121, 25), (122, 25)))

    assert len(srsue_calls) == 1
    assert [(r.pci, r.decoder.startswith("lte_sib1_file")) for r in reports] == [(121, True), (122, False)]
    assert reports[1].cell_id == "0x0000302"
    for r in reports:
        dp = r.extra["decode_path"]
        assert dp["path"] == "thin+srsue_fallback"
        # M21.3: 122 ran cleanly and came back unverified (was `confirmed_candidate_not_decoded`).
        assert dp["fallback"]["trigger"] == ["confirmed_candidate_unverified"]
        assert dp["fallback"]["pcis_not_decoded"] == [122]
        assert dp["fallback"]["pcis_unverified"] == [122]
        assert dp["fallback"]["srsue_report"]["emitted"] is True
        miss = [c for c in dp["candidates"] if c["pci"] == 122][0]
        assert miss["confidence"] == "unverified" and miss["error"] is None
        assert "agreement" not in dp["fallback"] and "identity_conflict" not in dp["fallback"]


def test_fallback_same_pci_same_identity_one_report_agreement_recorded(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD), 131: _run(F_NOTHING)})
    env.fake_srsue_report(_srsue_report(
        101, "decoded", plmn=Plmn(mcc="001", mnc="07"), tac=1, cell_id="0x0000101"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50), (101, 50)))

    assert [r.pci for r in reports] == [101]
    assert reports[0].decoder.startswith("lte_sib1_file")  # srsue report not emitted
    fb = reports[0].extra["decode_path"]["fallback"]
    assert fb["agreement"] is True and "disagreement" not in fb
    assert fb["srsue_report"]["emitted"] is False


def test_fallback_same_pci_different_identity_records_disagreement_both_values(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD), 131: _run(F_NOTHING)})
    env.fake_srsue_report(_srsue_report(
        101, "decoded", plmn=Plmn(mcc="001", mnc="07"), tac=2, cell_id="0x0000103"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50), (101, 50)))

    assert [r.pci for r in reports] == [101]
    assert reports[0].cell_id == "0x0000101"  # the tool's report stands; nothing reconciled
    d = reports[0].extra["decode_path"]["fallback"]["disagreement"]
    assert d["thin"] == {"plmn": {"mcc": "001", "mnc": "07"}, "tac_lac": 1, "cell_id": "0x0000101"}
    assert d["srsue"] == {"plmn": {"mcc": "001", "mnc": "07"}, "tac_lac": 2, "cell_id": "0x0000103"}
    assert reports[0].extra["decode_path"]["fallback"]["agreement"] is False


def test_sector_pair_identity_conflict_withholds_the_foreign_sib1(tmp_path, env):
    env.install_tool({111: _run(F_SECTOR_A), 112: _run(F_NOTHING, pci=112)})
    # srsue says PCI 112 but carries PCI 111's SIB1 (cell_id 0x0000201)
    env.fake_srsue_report(_srsue_report(
        112, "decoded", plmn=Plmn(mcc="001", mnc="05"), tac=2, cell_id="0x0000201"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[100]), _cells((111, 100), (112, 100)))

    by_pci = {r.pci: r for r in reports}
    assert sorted(by_pci) == [111, 112]
    assert by_pci[111].cell_id == "0x0000201" and by_pci[111].confidence == "decoded"
    r = by_pci[112]
    assert (r.plmn, r.tac_lac, r.cell_id, r.confidence) == (None, None, None, "partial")
    assert not {"enb_id", "cell_sector_id", "cell_barred", "freq_band_indicator"} & set(r.extra)
    assert r.extra["n_ports"] == 2  # the MIB-level fields stay
    conflict = r.extra["decode_path"]["fallback"]["identity_conflict"]
    assert conflict["withheld"] == {"plmn": {"mcc": "001", "mnc": "05"}, "tac_lac": 2,
                                    "cell_id": "0x0000201"}
    assert conflict["verified_by_tool_for_pci"] == 111 and conflict["srsue_pci"] == 112


def test_tool_partial_replaced_by_srsue_decoded_same_pci(tmp_path, env):
    env.install_tool({122: _run(F_PARTIAL)})
    srsue = _srsue_report(122, "decoded", plmn=Plmn(mcc="001", mnc="07"), tac=1, cell_id="0x0000102")
    env.fake_srsue_report(srsue)
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[25]), _cells((122, 25)))

    assert len(reports) == 1 and reports[0].decoder == plugin_module._DECODER_VERSION
    assert reports[0].confidence == "decoded" and reports[0].cell_id == "0x0000102"
    fb = reports[0].extra["decode_path"]["fallback"]
    assert fb["replaced_tool_partial_pci"] == 122 and fb["srsue_report"]["emitted"] is True


def test_tool_partial_kept_when_srsue_does_not_decode(tmp_path, env):
    env.install_tool({122: _run(F_PARTIAL)})
    env.fake_srsue_report(_srsue_report(122, "partial"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[25]), _cells((122, 25)))

    assert len(reports) == 1 and reports[0].decoder.startswith("lte_sib1_file")
    assert reports[0].confidence == "partial" and reports[0].pci == 122
    fb = reports[0].extra["decode_path"]["fallback"]
    assert fb["kept_tool_partial_pci"] == 122 and fb["srsue_report"]["emitted"] is False


def test_unverified_srsue_report_not_emitted_when_tool_reports_exist(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD), 131: _run(F_NOTHING)})
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50), (101, 50)))
    assert [r.pci for r in reports] == [101]
    assert reports[0].extra["decode_path"]["fallback"]["srsue_report"]["emitted"] is False


def test_srsue_crash_after_a_tool_decode_keeps_the_tool_report_loudly(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD), 131: _run(F_NOTHING)})
    env.fake_srsue_report(RuntimeError("srsue exploded"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50), (101, 50)))
    assert [r.pci for r in reports] == [101]
    assert "srsue exploded" in reports[0].extra["decode_path"]["fallback"]["error"]
    # nothing found by the tool: the srsue error propagates exactly as it always did
    env.install_tool({131: _run(F_NOTHING)})
    with pytest.raises(RuntimeError, match="srsue exploded"):
        _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50)))


# ---------------------------------------------------------------------------
# 9-10. failures
# ---------------------------------------------------------------------------


def test_binary_missing_is_recorded_and_falls_back(tmp_path, env, caplog):
    env.install_tool({101: sib1_tool.Sib1ToolUnavailable("not built")})
    env.fake_srsue_report(_srsue_report(101, "partial"))
    with caplog.at_level("WARNING"):
        reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert len(reports) == 1 and reports[0].decoder == plugin_module._DECODER_VERSION
    dp = reports[0].extra["decode_path"]
    cand = dp["candidates"][0]
    assert "Sib1ToolUnavailable" in cand["error"] and cand["confidence"] is None
    assert dp["path"] == "srsue_fallback"
    # M21.3: the tool could not run at all -> `candidate_not_evaluated`
    # (was `confirmed_candidate_not_decoded`).
    assert dp["fallback"]["trigger"] == ["no_decoded_cell", "candidate_not_evaluated"]
    assert dp["fallback"]["pcis_not_evaluated"] == [101]
    assert any("not built" in rec.message for rec in caplog.records)


def test_tool_timeout_is_recorded_and_falls_back(tmp_path, env):
    env.install_tool({101: "timeout"})
    env.fake_srsue_report(_srsue_report(101, "partial"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    cand = reports[0].extra["decode_path"]["candidates"][0]
    assert cand["timed_out"] is True and "timeout" in cand["error"] and cand["elapsed_s"] == 60.0
    assert reports[0].extra["decode_path"]["fallback"] is not None


def test_cellsearch_failure_keeps_hint_candidates(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    env.install_search(raises=lte_cellsearch.HelperError("helper not found"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert [r.pci for r in reports] == [101]
    cs = reports[0].extra["decode_path"]["candidate_search"]
    assert "helper not found" in cs["error"] and cs["window_s"] == 2.0
    # an error on the CentreResult is recorded the same way
    env.install_search(error="fir_confirm: exit 1")
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert reports[0].extra["decode_path"]["candidate_search"]["error"] == "fir_confirm: exit 1"


def test_no_hint_and_cellsearch_error_is_a_no_candidates_fallback(tmp_path, env):
    env.install_search(raises=lte_cellsearch.HelperError("helper not found"))
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    for call in (
        lambda p, c: p.decode(c),
        lambda p, c: p.decode_with_hint(c, None),
        lambda p, c: p.decode_with_hint(c, {"n_rb": 75}),  # a flag-off style hint offers no cells
    ):
        reports = call(_thin(), _capture(tmp_path, _RATE[50]))
        assert len(reports) == 1 and reports[0].confidence == "unverified"
        fb = reports[0].extra["decode_path"]["fallback"]
        assert fb["trigger"] == ["no_candidates"] and reports[0].extra["decode_path"]["path"] == "srsue_fallback"
    assert env.tool.calls == []


# ---------------------------------------------------------------------------
# 11. hints and candidate union
# ---------------------------------------------------------------------------


def test_hint_from_row_off_vs_on():
    row = {"detail": {"n_rb": 50, "pci": 101, "cells": [
        {"pci": 101, "n_rb": 50, "cfo_hz": 12.5, "frame_type": "fdd", "peak": 3.0, "psr": 9.0}]}}
    assert LtePlugin().hint_from_row(row) == {"n_rb": 50}
    assert LtePlugin().hint_from_row({"detail": {"n_rb": None, "cells": row["detail"]["cells"]}}) is None
    on = _thin()
    assert on.hint_from_row(row) == {
        "n_rb": 50, "cells": [{"pci": 101, "n_rb": 50, "cfo_hz": 12.5, "frame_type": "fdd"}]}
    # two cells that disagree on n_rb: no scalar n_rb, but both cells survive
    two = {"detail": {"n_rb": None, "cells": [{"pci": 1, "n_rb": 50}, {"pci": 2, "n_rb": 100}]}}
    assert on.hint_from_row(two) == {"cells": [
        {"pci": 1, "n_rb": 50, "cfo_hz": None, "frame_type": None},
        {"pci": 2, "n_rb": 100, "cfo_hz": None, "frame_type": None}]}
    assert on.hint_from_row({"detail": None}) is None and on.hint_from_row({}) is None
    assert on.hint_from_row({"detail": {"n_rb": 75}}) == {"n_rb": 75}
    import pickle
    assert pickle.loads(pickle.dumps(on.hint_from_row(row))) == on.hint_from_row(row)


def test_stage_c_only_and_cellsearch_only_pcis_both_get_a_tool_run(tmp_path, env):
    env.install_tool({100: _run(F_DECODED_FDD, pci=100), 200: _run(F_DECODED_FDD, pci=200)})
    env.forbid_srsue()
    env.install_search([_helper_cand(200, 50, cfo_hz=275.0)])
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((100, 50)))

    assert [r.pci for r in reports] == [100, 200]
    assert [c["pci"] for c in env.tool.calls] == [100, 200]
    cands = {c["pci"]: c for c in reports[0].extra["decode_path"]["candidates"]}
    assert cands[100]["sources"] == ["stage_c"] and cands[200]["sources"] == ["cellsearch"]
    assert cands[100]["cfo_hz_by_source"] == {"stage_c": 1250.0}
    assert cands[200]["cfo_hz_by_source"] == {"cellsearch": 275.0}


def test_no_cfo_seed_is_ever_passed_to_the_tool(tmp_path, env):
    """Distinct synthetic CFO readings retain their sources without seeding the decoder."""
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.install_search([_helper_cand(101, 50, cfo_hz=275.0)])
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert [c["cfo_hz"] for c in env.tool.calls] == [None]
    cand = reports[0].extra["decode_path"]["candidates"][0]
    assert cand["sources"] == ["stage_c", "cellsearch"]
    assert cand["cfo_hz_by_source"] == {"stage_c": 1250.0, "cellsearch": 275.0}
    assert "cfo_hz" not in cand


def test_source_disagreement_on_n_rb_prefers_cellsearch_and_is_recorded(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    helper = _helper_cand(101, 25, frame_type="tdd")
    env.install_search([helper])
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[25]), _cells((101, 50)))
    call = env.tool.calls[0]
    assert (call["prb"], call["frame_type"], call["sample_rate_hz"]) == (25, "tdd", _RATE[25])
    cand = reports[0].extra["decode_path"]["candidates"][0]
    assert cand["n_rb"] == 25 and cand["frame_type"] == "tdd"
    assert cand["source_disagreement"] == {
        "n_rb": {"stage_c": 50, "cellsearch": 25},
        "frame_type": {"stage_c": "fdd", "cellsearch": "tdd"},
    }


def test_a_cellsearch_cell_without_a_confirmed_mib_is_not_a_candidate(tmp_path, env):
    env.install_tool({})
    env.install_search([_helper_cand(7, 50, mib_found=False)])
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _thin().decode(_capture(tmp_path, _RATE[50]))
    assert reports[0].extra["decode_path"]["fallback"]["trigger"] == ["no_candidates"]
    assert env.tool.calls == []


# ---------------------------------------------------------------------------
# 12. rate rule
# ---------------------------------------------------------------------------


def test_75_prb_candidates_on_a_30p72_capture_resample_once_and_run_on_the_resampled_file(tmp_path, env):
    resamples = env.fake_resample(tmp_path)
    env.install_tool({141: _run(F_DECODED_FDD, pci=141), 144: _run(F_DECODED_FDD, pci=144)})
    env.forbid_srsue()
    capture = _capture(tmp_path, _RATE[100], centre_hz=1840e6)
    reports = _thin().decode_with_hint(capture, _cells((141, 75), (144, 75)))

    assert len(resamples) == 1 and resamples[0] == capture.meta_path
    assert [r.pci for r in reports] == [141, 144]
    for call in env.tool.calls:
        assert call["iq_path"].name == "cap_rs.sigmf-data"
        assert call["sample_rate_hz"] == 23_040_000.0 and call["prb"] == 75
    assert all(r.source == "sigmf:cap_rs" for r in reports)
    passes = [p["pass"] for p in reports[0].extra["decode_timing"]["passes"]]
    assert passes == ["thin_cellsearch", "thin_resample", "thin_sib1_pci141_fdd", "thin_sib1_pci144_fdd"]
    assert reports[0].extra["decode_path"]["candidates"][0]["file"] == "cap_rs"


def test_75_prb_candidate_on_a_native_23p04_capture_needs_no_resample(tmp_path, env):
    resamples = env.fake_resample(tmp_path)
    env.install_tool({141: _run(F_DECODED_FDD, pci=141)})
    capture = _capture(tmp_path, 23_040_000.0)
    _thin().decode_with_hint(capture, _cells((141, 75)))
    assert resamples == [] and env.tool.calls[0]["iq_path"] == capture.data_path


def test_rate_mismatch_is_not_run_recorded_and_falls_back(tmp_path, env):
    env.install_tool({})
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 100)))
    assert env.tool.calls == []
    cand = reports[0].extra["decode_path"]["candidates"][0]
    assert cand["error"] == "rate_mismatch"
    assert (cand["capture_rate_hz"], cand["required_rate_hz"]) == (_RATE[50], _RATE[100])
    assert reports[0].extra["decode_path"]["fallback"]["pcis_not_decoded"] == [101]


def test_candidate_without_n_rb_is_recorded_and_not_run(tmp_path, env):
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    hint = {"cells": [{"pci": 101, "n_rb": None, "cfo_hz": None, "frame_type": "fdd"}]}
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), hint)
    assert env.tool.calls == []
    assert reports[0].extra["decode_path"]["candidates"][0]["error"] == "no_n_rb"


def test_resample_failure_is_recorded_per_candidate(tmp_path, env, monkeypatch):
    def broken(meta_path):
        raise RuntimeError("resample_capture.py failed")

    monkeypatch.setattr(plugin_module, "_resample_to_23p04", broken)
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[100]), _cells((141, 75)))
    assert env.tool.calls == []
    assert "resample_failed" in reports[0].extra["decode_path"]["candidates"][0]["error"]


# ---------------------------------------------------------------------------
# 13. frame type
# ---------------------------------------------------------------------------


def test_unknown_frame_type_runs_fdd_then_tdd(tmp_path, env):
    env.install_tool({
        (102, "fdd"): _run(F_NOTHING, pci=102, frame_type="fdd"),
        (102, "tdd"): _run(F_DECODED_TDD),
    })
    env.forbid_srsue()
    hint = {"cells": [{"pci": 102, "n_rb": 100, "cfo_hz": None, "frame_type": None}]}
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[100], centre_hz=2680e6), hint)

    assert [c["frame_type"] for c in env.tool.calls] == ["fdd", "tdd"]
    assert [r.pci for r in reports] == [102]
    cand = reports[0].extra["decode_path"]["candidates"][0]
    assert [(x["frame_type"], x["confidence"]) for x in cand["runs"]] == [
        ("fdd", "unverified"), ("tdd", "decoded")]
    assert cand["frame_type"] == "tdd" and cand["confidence"] == "decoded"
    assert reports[0].extra["tdd_config"]


def test_known_frame_type_runs_once_and_unknown_stops_at_fdd_when_it_decodes(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    hint = {"cells": [{"pci": 101, "n_rb": 50, "cfo_hz": None, "frame_type": None}]}
    _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), hint)
    assert [c["frame_type"] for c in env.tool.calls] == ["fdd"]


def test_unknown_frame_type_both_unverified_is_not_decoded(tmp_path, env):
    env.install_tool({101: _run(F_NOTHING, pci=101)})
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    hint = {"cells": [{"pci": 101, "n_rb": 50, "cfo_hz": None, "frame_type": None}]}
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), hint)
    assert [c["frame_type"] for c in env.tool.calls] == ["fdd", "tdd"]
    assert reports[0].extra["decode_path"]["candidates"][0]["confidence"] == "unverified"


# ---------------------------------------------------------------------------
# 14. rejected MIBs
# ---------------------------------------------------------------------------


def test_rejected_mibs_are_top_level_carrier_wide_and_tagged(tmp_path, env):
    env.install_tool({121: _run(F_DECODED_WITH_REJECTION), 141: _run(F_WRONG_BANDWIDTH)})
    env.fake_srsue_report(_srsue_report(141, "partial"))
    capture = _capture(tmp_path, _RATE[75], centre_hz=1840e6)
    reports = _thin().decode_with_hint(capture, _cells((121, 75), (141, 75)))

    assert [r.pci for r in reports] == [121, 141]
    for r in reports:  # carrier-wide: the same list on the tool report and the srsue report
        rejected = r.extra["rejected_mibs"]
        assert len(rejected) == 33
        assert {m["pci_hypothesis"] for m in rejected} == {121, 141}
        assert sum(m["pci_hypothesis"] == 141 for m in rejected) == 32
        assert all("violations" in m for m in rejected)
    assert "rejected_mibs" not in reports[0].extra["thin_decoder"]
    assert reports[0].extra["thin_decoder"]["rejected_mibs_suppressed"] == 0


# ---------------------------------------------------------------------------
# 15. D57 retry still applies inside the fallback
# ---------------------------------------------------------------------------


def test_srsue_retry_policy_applies_inside_the_fallback(tmp_path, env, monkeypatch):
    seen: list[float] = []

    def fake_run(data_path, base_srate_hz, **kwargs):
        seen.append(kwargs.get("timeout_s"))
        if len(seen) == 1:
            return "Found Cell:  Mode=FDD, PCI=100, PRB=50, Ports=2, CP=Normal, CFO=-1.2 KHz\n", "timeout"
        return M2_LOG, "stop_markers"

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run)
    plugin = _thin(srsue_retry=True, retry_timeout_s=17.5)
    # no candidate at all -> the fallback is today's decode_with_hint with today's n_rb-only hint
    reports = plugin.decode_with_hint(_capture(tmp_path, _RATE[50]), {"n_rb": 50, "cells": []})

    assert seen == [plugin_module.DEFAULT_TIMEOUT_S, 17.5]
    r = reports[0]
    assert r.pci == 100 and r.confidence == "decoded"
    assert r.extra["srsue_retry"]["attempted"] is True
    assert r.extra["decode_hint"]["hint"] == {"n_rb": 50}  # only today's key reaches the srsue path
    assert [p["pass"] for p in r.extra["decode_timing"]["passes"]] == [
        "thin_cellsearch", "first", "first_srsue_retry"]


def test_fallback_with_no_n_rb_gets_no_hint_like_today(tmp_path, env, monkeypatch):
    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", lambda *a, **k: (M2_LOG, "stop_markers"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[75]), _cells())
    assert reports[0].extra["decode_hint"] == {
        "used": False, "hint": None, "path": "unhinted", "reason": "no hint offered"}


# ---------------------------------------------------------------------------
# constructor
# ---------------------------------------------------------------------------


def test_constructor_defaults_and_timeout_reaches_the_tool(tmp_path, env):
    assert LtePlugin()._thin_decoder is False
    assert LtePlugin()._thin_decoder_timeout_s == sib1_tool.DEFAULT_TIMEOUT_S
    env.install_tool({101: _run(F_DECODED_FDD)})
    _thin(thin_decoder_timeout_s=12.0).decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert env.tool.calls[0]["timeout_s"] == 12.0


# ---------------------------------------------------------------------------
# M21.3: fallback trigger rule, tool/cell-search options
# ---------------------------------------------------------------------------


def test_partial_second_cell_with_a_decoded_first_does_not_trigger_the_fallback(tmp_path, env):
    """Two-cell shape: the first PCI decoded, the second MIB confirmed but no SIB1 CRC pass."""
    env.install_tool({101: _run(F_DECODED_FDD), 122: _run(F_PARTIAL)})
    env.forbid_srsue()
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[25]), _cells((101, 25), (122, 25)))

    assert [(r.pci, r.confidence) for r in reports] == [(101, "decoded"), (122, "partial")]
    for r in reports:
        dp = r.extra["decode_path"]
        assert dp["fallback"] is None and dp["path"] == "thin"
        assert dp["partial_pcis_without_fallback"] == [122]
    assert reports[1].plmn is None and reports[1].cell_id is None  # emitted as its own partial


def test_all_decoded_lists_no_partial_pcis(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert reports[0].extra["decode_path"]["partial_pcis_without_fallback"] == []


def test_unverified_second_cell_triggers_the_fallback(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD), 131: _run(F_NOTHING)})
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50), (101, 50)))
    fb = reports[0].extra["decode_path"]["fallback"]
    assert fb["trigger"] == ["confirmed_candidate_unverified"]
    assert fb["pcis_unverified"] == [131] and fb["pcis_not_evaluated"] == []
    assert reports[0].extra["decode_path"]["partial_pcis_without_fallback"] == []


def test_candidate_error_triggers_candidate_not_evaluated_even_beside_a_decoded_cell(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD), 131: "timeout"})
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50), (101, 50)))
    fb = reports[0].extra["decode_path"]["fallback"]
    assert fb["trigger"] == ["candidate_not_evaluated"]
    assert fb["pcis_not_evaluated"] == [131] and fb["pcis_unverified"] == []


@pytest.mark.parametrize("n_rb,rate,why", [
    (None, 50, "no_n_rb"),
    (7, 50, "unsupported_n_rb"),
    (25, 50, "rate_mismatch"),
])
def test_candidate_that_could_not_be_run_is_not_evaluated(tmp_path, env, n_rb, rate, why):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    hint = {"cells": [{"pci": 131, "n_rb": n_rb, "cfo_hz": 1.0, "frame_type": "fdd"},
                      {"pci": 101, "n_rb": 50, "cfo_hz": 1.0, "frame_type": "fdd"}]}
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[rate]), hint)
    dp = reports[0].extra["decode_path"]
    assert why in [c["error"] for c in dp["candidates"] if c["pci"] == 131][0]
    assert dp["fallback"]["trigger"] == ["candidate_not_evaluated"]


def test_tool_is_called_with_harq_combine_and_min_sss_ratio(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert [(c["harq_combine"], c["min_sss_ratio"]) for c in env.tool.calls] == [(True, 2.0)]
    assert plugin_module._THIN_HARQ_COMBINE is True and plugin_module._THIN_MIN_SSS_RATIO == 2.0
    assert reports[0].extra["decode_path"]["tool_options"] == {
        "harq_combine": True, "min_sss_ratio": 2.0}


def test_cell_search_is_called_with_all_pcis_and_detections_are_recorded(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    cand = dataclasses.replace(_helper_cand(101, 50), detections=17, n_detected_frames=50,
                               cell_elapsed_s=0.4)
    env.install_search([cand])
    reports = _thin().decode(_capture(tmp_path, _RATE[50]))
    # The plugin passes its own constant through; it is True since the
    # production helper carries `--all-pcis` (2026-10-02, see the constant's comment).
    expected_all_pcis = plugin_module._THIN_CELLSEARCH_ALL_PCIS
    assert expected_all_pcis is True
    assert env.search.calls[0]["all_pcis"] is expected_all_pcis
    assert "frames" not in env.search.calls[0]  # the default 50 frames is unchanged
    dp = reports[0].extra["decode_path"]
    assert dp["candidate_search"]["all_pcis"] is expected_all_pcis
    assert dp["candidate_search"]["min_detections"] == 1
    assert dp["candidate_search"]["cells"] == [
        {"pci": 101, "sources": ["cellsearch"], "detections": 17}]
    assert dp["candidates"][0]["cellsearch_detections"] == 17
    json.dumps(reports[0].to_dict())


def test_detections_key_is_absent_when_the_search_reports_none(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    env.install_search([_helper_cand(101, 50)])
    reports = _thin().decode(_capture(tmp_path, _RATE[50]))
    dp = reports[0].extra["decode_path"]
    assert dp["candidate_search"]["cells"] == [{"pci": 101, "sources": ["cellsearch"]}]
    assert "cellsearch_detections" not in dp["candidates"][0]


# ---------------------------------------------------------------------------
# Corroboration of `unverified` candidates (fallback trigger, 2026-10-02)
# ---------------------------------------------------------------------------


def _with_detections(pci: int, n_rb: int, detections: int | None):
    cand = _helper_cand(pci, n_rb)
    return dataclasses.replace(cand, detections=detections) if detections is not None else cand


def _decoded_plus_unverified_cellsearch_only(env, tmp_path, detections):
    env.install_tool({101: _run(F_DECODED_FDD), 131: _run(F_NOTHING)})
    env.install_search([_with_detections(131, 50, detections)])
    return _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))


def test_uncorroborated_unverified_does_not_trigger_the_fallback(tmp_path, env):
    env.forbid_srsue()
    reports = _decoded_plus_unverified_cellsearch_only(env, tmp_path, 1)
    for r in reports:
        dp = r.extra["decode_path"]
        assert dp["fallback"] is None and dp["path"] == "thin"
        assert dp["unverified_pcis_without_fallback"] == [131]
        assert dp["partial_pcis_without_fallback"] == []


def test_unverified_with_two_detections_triggers_the_fallback(tmp_path, env):
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _decoded_plus_unverified_cellsearch_only(env, tmp_path, 2)
    dp = reports[0].extra["decode_path"]
    assert dp["fallback"]["trigger"] == ["confirmed_candidate_unverified"]
    assert dp["fallback"]["pcis_unverified_uncorroborated"] == []
    assert dp["unverified_pcis_without_fallback"] == []


def test_unverified_with_unreported_detections_triggers_the_fallback(tmp_path, env):
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _decoded_plus_unverified_cellsearch_only(env, tmp_path, None)
    assert reports[0].extra["decode_path"]["fallback"]["trigger"] == ["confirmed_candidate_unverified"]


def test_unverified_with_stage_c_source_triggers_despite_one_detection(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD), 131: _run(F_NOTHING)})
    env.install_search([_with_detections(131, 50, 1)])
    env.fake_srsue_report(_srsue_report(None, "unverified"))
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((131, 50), (101, 50)))
    dp = reports[0].extra["decode_path"]
    assert [c["sources"] for c in dp["candidates"] if c["pci"] == 131] == [["stage_c", "cellsearch"]]
    assert dp["fallback"]["trigger"] == ["confirmed_candidate_unverified"]
    assert dp["fallback"]["pcis_unverified_uncorroborated"] == []


def test_lone_uncorroborated_unverified_falls_back_via_no_decoded_cell(tmp_path, env):
    env.install_tool({131: _run(F_NOTHING)})
    env.install_search([_with_detections(131, 50, 1)])
    env.fake_srsue_report(_srsue_report(122, "partial"))
    reports = _thin().decode(_capture(tmp_path, _RATE[50]))
    fb = reports[0].extra["decode_path"]["fallback"]
    assert fb["trigger"] == ["no_decoded_cell"]
    assert fb["pcis_unverified"] == [131] and fb["pcis_unverified_uncorroborated"] == [131]
    assert reports[0].extra["decode_path"]["unverified_pcis_without_fallback"] == []


def test_all_decoded_lists_no_unverified_pcis(tmp_path, env):
    env.install_tool({101: _run(F_DECODED_FDD)})
    env.forbid_srsue()
    reports = _thin().decode_with_hint(_capture(tmp_path, _RATE[50]), _cells((101, 50)))
    assert reports[0].extra["decode_path"]["unverified_pcis_without_fallback"] == []
