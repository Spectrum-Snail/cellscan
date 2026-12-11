# SPDX-License-Identifier: AGPL-3.0-or-later
"""NrPlugin(sib1=True) -- the SIB1 stage (M14, docs/ARCHITECTURE.md D83).

Most tests mock the two tool runners and the MIB search; what is under test is the plugin's decision
logic (acceptance rule, disagreement, every-TB verdict, rule 11, nothing fabricated). The one
end-to-end test at the bottom runs the real binaries on a SYNTHETIC signal. No real NR SIB1 has ever
been decoded by this project; every positive here is srsRAN's test-network identity.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from cellscan.capture.base import CaptureResult
from cellscan.decoders.nr import plugin as nr_plugin
from cellscan.decoders.nr import sib1_file_runner as runner
from cellscan.decoders.nr import sib1_stage
from cellscan.decoders.nr.parsers import parse_ssb_file_test
from cellscan.decoders.nr.ssb_file_test_runner import SSB_FILE_TEST_RELATIVE_PATH
from cellscan.decoders.nr.plugin import MibSearchResult, MibWindowDecode, NrPlugin
from cellscan.model.cell_report import Plmn
from cellscan.model.nr_constants import NR_SIB1_CAPTURE_RATE_HZ

_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(__file__).parent / "data" / "nr"
_CENTRE_HZ = 2_668_800_000.0

# srsRAN's own test-network identity (tests/test_nr_sib1.py): MCC 001, MNC 01, TAC 100, NCI 0x001234501.
REF_PLMN = Plmn(mcc="001", mnc="01")
REF_TAC = 100
REF_NCI_HEX = "0x001234501"


def _text(name: str) -> str:
    return (_DATA / name).read_text()


def _mib_result(*, k_ssb: int, coreset0: int, pci: int, scs_khz: int = 30, windows: int = 1) -> MibSearchResult:
    """A MibSearchResult built from ssb_file_test fixture text with the named MIB fields substituted
    (a test-only substitution: the fixtures themselves are the k_SSB 31 cell)."""
    run = parse_ssb_file_test(_text("ssb_file_test_mib_decode_a.log"))
    mib = replace(run.mib, k_ssb=k_ssb, coreset_zero_index=coreset0)
    search = replace(run.search, pci=pci)
    decodes = tuple(
        MibWindowDecode(pci=pci, scs_khz=scs_khz, mib=mib, search=search, window_index=i, duplex="tdd")
        for i in range(windows)
    )
    return MibSearchResult(
        attempted=True, cell_found=True, mib=mib, search=search, duplex_decoded="tdd",
        duplex_tried=("tdd",), n_windows_run=windows, window_index=0, decodes=decodes,
        ss_block={"pattern": "Case C" if scs_khz == 30 else "Case A", "pattern_source": "scs_default"},
    )


def _not_found() -> MibSearchResult:
    return MibSearchResult(attempted=True, cell_found=False, duplex_tried=("tdd", "fdd"))


def _capture(tmp_path: Path, *, rate: float = NR_SIB1_CAPTURE_RATE_HZ, data: bytes | None = b"\0" * 64) -> CaptureResult:
    data_path = tmp_path / "cap.sigmf-data"
    if data is not None:
        data_path.write_bytes(data)
    meta_path = data_path.with_suffix(".sigmf-meta")
    meta_path.write_text(json.dumps({"captures": [{"core:datetime": "2026-10-11T09:00:00Z", "core:frequency": _CENTRE_HZ}]}))
    return CaptureResult(
        data_path=data_path, meta_path=meta_path, requested_rate_hz=rate, actual_rate_hz=rate,
        rate_verified=True, decimation="1 / 1", actual_centre_hz=_CENTRE_HZ, sample_count=len(data or b"") // 8,
        quality_passed=True, dropped_sample_count=0, stream_unstable=False,
        reference_level_readback_dbm=0.0, reference_level_verified=True,
    )


@pytest.fixture
def patched(monkeypatch):
    """Patch the MIB search and both tool runners; returns a state object the test configures."""
    class State:
        search_by_scs: dict = {}
        file_runs: dict = {}      # pci -> Sib1FileResult | callable
        asn1_by_sii: dict = {}    # sii -> json text | Asn1Result
        file_calls: list = []
        asn1_calls: list = []
    st = State()
    st.search_by_scs, st.file_runs, st.asn1_by_sii, st.file_calls, st.asn1_calls = {}, {}, {}, [], []

    def fake_search(data_path, *, ssb_scs_khz, **kw):
        return st.search_by_scs.get(ssb_scs_khz, _not_found())

    def fake_file(data_path, **kw):
        st.file_calls.append(kw)
        res = st.file_runs[kw["pci"]]
        return res(kw) if callable(res) else res

    def fake_asn1(payload_hex, **kw):
        st.asn1_calls.append(payload_hex)
        sii = st.asn1_hex_to_sii[payload_hex]
        out = st.asn1_by_sii[sii]
        return out if isinstance(out, runner.Asn1Result) else runner.Asn1Result(out)

    st.asn1_hex_to_sii = {}
    monkeypatch.setattr(nr_plugin, "search_mib", fake_search)
    monkeypatch.setattr(runner, "run_sib1_file", fake_file)
    monkeypatch.setattr(runner, "run_sib1_asn1", fake_asn1)
    return st


def _file_result(name="nr_sib1_file_synth_i11_decoded.jsonl") -> runner.Sib1FileResult:
    return runner.Sib1FileResult(run=runner.parse_sib1_file_jsonl(_text(name)), command=("nr_sib1_file",))


def _wire_asn1(st, file_result, *, sib1_json: str, other_json: str | None = None) -> None:
    other = other_json if other_json is not None else _text("sib1_not_sib1_message_class_extension.json")
    for tb in file_result.run.tbs:
        st.asn1_hex_to_sii[tb.payload_hex] = tb.sii
    st.asn1_by_sii = {0: sib1_json, 1: other}


def _decode(tmp_path, **plugin_kw):
    return NrPlugin(sib1=True, **plugin_kw).decode(_capture(tmp_path))


# --------------------------------------------------------------------------------------------


def test_declared_rate_follows_the_sib1_option():
    assert NrPlugin().required_sample_rate(None) == 15_360_000.0
    assert NrPlugin(sib1=False).required_sample_rate(None) == 15_360_000.0
    assert NrPlugin(sib1=True).required_sample_rate(None) == NR_SIB1_CAPTURE_RATE_HZ == 30_720_000.0
    assert NrPlugin(sib1=True).required_dwell_s(None) == NrPlugin().required_dwell_s(None)


def test_decoded_identity_is_filled_and_every_tb_is_recorded(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = _file_result()
    _wire_asn1(patched, patched.file_runs[257], sib1_json=_text("sib1_srsran_refvector_pci500.json"))
    [report] = _decode(tmp_path)
    assert report.pci == 257 and report.confidence == "decoded"
    assert report.plmn == REF_PLMN and report.tac_lac == REF_TAC and report.cell_id == REF_NCI_HEX
    sib1 = report.extra["sib1"]
    assert sib1["status"] == "decoded" and sib1["tool_status"] == "decoded"
    assert [(t["index"], t["verdict"]) for t in sib1["tbs"]] == [(0, "accepted_sib1"), (1, "not_sib1")]
    assert sib1["tbs"][0]["occurrences"] == 6 and sib1["tbs"][0]["sii"] == 0
    assert sib1["identity"]["plmns"] == [{"mcc": "001", "mnc": "01"}]
    assert sib1["first_symbol_assumed"] == 0 and sib1["mux_pattern_assumed"] == 1
    assert sib1["coreset0"]["source"] == "TS38213_Table_13-4"
    assert sib1["coreset0"]["explicit_row"] == {"n_rb": 48, "n_symb": 1, "offset_rb": 14}
    assert "synthetic" in sib1["validation"] and "No real NR SIB1" in sib1["validation"]
    assert sib1["counters"]["distinct_tbs"] == 2
    # the tool was asked for this PCI, with Table 13-4's row and the SSB at the capture centre
    call = patched.file_calls[0]
    assert call["pci"] == 257 and call["pattern"] == "C" and call["ssb_freq_hz"] == _CENTRE_HZ
    assert call["geometry"].explicit == (48, 1, 14)
    # the only optional tool arguments the plugin passes (no forced / profile / assume-mib modes)
    assert call["extra_args"] == ("--corr-thr", "-1", "--timing-track", "--max-frames", "2100")
    assert sib1["tool_args"] == ["--corr-thr", "-1", "--timing-track", "--max-frames", "2100"]
    assert sib1["timing_track"] is None          # the synthetic fixture was not run with tracking
    assert "pdcch_skipped_corr" in sib1["counters"]


def test_timing_track_result_is_exposed_when_the_tool_reports_it(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=2, coreset0=0, pci=258)
    patched.file_runs[258] = _file_result("nr_sib1_file_mib_only_timing_track.jsonl")
    [report] = _decode(tmp_path)
    sib1 = report.extra["sib1"]
    assert report.confidence == "partial" and report.plmn is None and sib1["status"] == "mib_only"
    assert sib1["timing_track"]["enabled"] is True and sib1["timing_track"]["inliers"] == 15
    assert sib1["counters"]["pdcch_polar_decoded"] == 2970 and sib1["counters"]["pdcch_crc_passed"] == 0
    assert sib1["coreset0"]["explicit_row"] == {"n_rb": 24, "n_symb": 2, "offset_rb": 0}


def test_single_occurrence_sib1_is_not_filled_in(patched, tmp_path):
    """DERIVED: the synthetic stream with the SIB1 block's occurrences cut to 1."""
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    fr = _file_result()
    once = runner.Sib1FileResult(run=replace(fr.run, tbs=tuple(
        replace(t, occurrences=1) if t.sii == 0 else t for t in fr.run.tbs)))
    patched.file_runs[257] = once
    _wire_asn1(patched, once, sib1_json=_text("sib1_srsran_refvector_pci500.json"))
    [report] = _decode(tmp_path)
    assert report.confidence == "partial" and (report.plmn, report.cell_id, report.tac_lac) == (None, None, None)
    sib1 = report.extra["sib1"]
    assert sib1["status"] == "single_occurrence" and sib1["accepted_occurrences"] == 1
    assert sib1["unconfirmed_identity"]["cell_id"] == REF_NCI_HEX and "identity" not in sib1
    assert sib1["tbs"][0]["verdict"] == "accepted_sib1"


def test_two_single_occurrence_blocks_with_the_same_identity_reach_the_threshold(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    fr = _file_result()
    both = runner.Sib1FileResult(run=replace(fr.run, tbs=tuple(replace(t, sii=0, occurrences=1) for t in fr.run.tbs)))
    patched.file_runs[257] = both
    patched.asn1_hex_to_sii = {t.payload_hex: 0 for t in both.run.tbs}
    patched.asn1_by_sii = {0: _text("sib1_srsran_refvector_pci500.json")}
    [report] = _decode(tmp_path)
    assert report.cell_id == REF_NCI_HEX and report.extra["sib1"]["accepted_occurrences"] == 2


def test_k_ssb_31_cell_stays_partial_and_the_tool_is_not_run(patched, tmp_path):
    run = parse_ssb_file_test(_text("ssb_file_test_mib_decode_a.log"))
    decodes = (MibWindowDecode(pci=201, scs_khz=30, mib=run.mib, search=run.search, window_index=0, duplex="tdd"),)
    patched.search_by_scs[30] = MibSearchResult(
        attempted=True, cell_found=True, mib=run.mib, search=run.search, duplex_decoded="tdd",
        decodes=decodes, ss_block={"pattern": "Case C", "pattern_source": "scs_default"},
    )
    [report] = _decode(tmp_path)
    assert report.pci == 201 and report.confidence == "partial"
    assert (report.plmn, report.cell_id, report.tac_lac) == (None, None, None)
    assert report.extra["sib1"]["status"] == "no_type0_pdcch"
    assert report.extra["sib1"]["tool_ran"] is False and "k_SSB" in report.extra["sib1"]["reason"]
    assert patched.file_calls == []


def test_one_tool_run_per_pci_never_an_argmax(patched, tmp_path):
    first = _mib_result(k_ssb=6, coreset0=11, pci=257)
    second = _mib_result(k_ssb=31, coreset0=11, pci=258)
    patched.search_by_scs[30] = replace(first, decodes=first.decodes + second.decodes)
    patched.file_runs[257] = _file_result()
    _wire_asn1(patched, patched.file_runs[257], sib1_json=_text("sib1_srsran_refvector_pci500.json"))
    reports = _decode(tmp_path)
    assert [r.pci for r in reports] == [257, 258]
    assert reports[0].plmn == REF_PLMN and reports[1].plmn is None
    # 258's MIB differs in k_SSB between windows of the same carrier -> only the first window's fields are used,
    # but each PCI is its own report and 258 (k_SSB 31) never ran the tool
    assert [c["pci"] for c in patched.file_calls] == [257]


def test_decoy_tb_without_an_mcc_does_not_populate_plmn(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = _file_result()
    _wire_asn1(patched, patched.file_runs[257], sib1_json=_text("sib1_misaligned_offset3_decoy.json"))
    [report] = _decode(tmp_path)
    assert report.confidence == "partial" and (report.plmn, report.cell_id, report.tac_lac) == (None, None, None)
    sib1 = report.extra["sib1"]
    assert sib1["status"] == "no_accepted_sib1"
    assert sib1["tbs"][0]["verdict"] == "sib1_without_usable_identity" and "MCC" in sib1["tbs"][0]["reason"]


def test_non_sib1_messages_only_are_not_accepted(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = _file_result()
    other = _text("sib1_not_sib1_message_class_extension.json")
    _wire_asn1(patched, patched.file_runs[257], sib1_json=other, other_json=other)
    [report] = _decode(tmp_path)
    assert report.confidence == "partial" and report.plmn is None
    assert {t["verdict"] for t in report.extra["sib1"]["tbs"]} == {"not_sib1"}


def test_asn1_failure_is_recorded_per_tb(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = _file_result()
    _wire_asn1(patched, patched.file_runs[257], sib1_json=_text("sib1_srsran_refvector_pci500.json"))
    patched.asn1_by_sii[0] = runner.Asn1Result(None, runner.ERROR_BINARY_MISSING, "nr_sib1_asn1 not found")
    [report] = _decode(tmp_path)
    assert report.plmn is None
    assert report.extra["sib1"]["tbs"][0]["verdict"] == "asn1_failed"


def test_disagreeing_sib1_readings_are_not_reconciled(patched, tmp_path):
    """DERIVED: the second reading is the reference SIB1 JSON with its cellIdentity's last bit flipped."""
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    file_result = _file_result()
    # make both TBs SIB1 candidates (sii is not what the plugin trusts)
    both = runner.Sib1FileResult(run=replace(file_result.run, tbs=tuple(replace(t, sii=0) for t in file_result.run.tbs)))
    patched.file_runs[257] = both
    ref = json.loads(_text("sib1_srsran_refvector_pci500.json"))
    flipped = json.loads(json.dumps(ref))
    info = flipped["plmn-IdentityInfoList"][0]
    info["cellIdentity"] = info["cellIdentity"][:-1] + ("0" if info["cellIdentity"][-1] == "1" else "1")
    hexes = [t.payload_hex for t in both.run.tbs]
    patched.asn1_hex_to_sii = {hexes[0]: 0, hexes[1]: 1}
    patched.asn1_by_sii = {0: json.dumps(ref), 1: json.dumps(flipped)}
    [report] = _decode(tmp_path)
    assert report.confidence == "partial" and (report.plmn, report.cell_id, report.tac_lac) == (None, None, None)
    sib1 = report.extra["sib1"]
    assert sib1["status"] == "disagreement" and len(sib1["disagreement"]) == 2
    assert {d["cell_id"] for d in sib1["disagreement"]} == {REF_NCI_HEX, "0x001234500"}


def test_two_tbs_with_the_same_identity_agree(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    file_result = _file_result()
    both = runner.Sib1FileResult(run=replace(file_result.run, tbs=tuple(replace(t, sii=0) for t in file_result.run.tbs)))
    patched.file_runs[257] = both
    ref = _text("sib1_srsran_refvector_pci500.json")
    patched.asn1_hex_to_sii = {t.payload_hex: 0 for t in both.run.tbs}
    patched.asn1_by_sii = {0: ref}
    [report] = _decode(tmp_path)
    assert report.cell_id == REF_NCI_HEX and report.extra["sib1"]["accepted_tbs"] == 2


@pytest.mark.parametrize("name, expected_status", [
    ("nr_sib1_file_synth_mib_only.jsonl", "mib_only"),
    ("nr_sib1_file_synth_unsupported_coreset0_table.jsonl", "unsupported_coreset0_table"),
])
def test_other_tool_statuses_leave_the_report_partial(patched, tmp_path, name, expected_status):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = _file_result(name)
    [report] = _decode(tmp_path)
    assert report.confidence == "partial" and report.plmn is None and report.cell_id is None
    assert report.extra["sib1"]["status"] == expected_status
    assert report.extra["sib1"]["tool_status"] == expected_status


@pytest.mark.parametrize("kind", [runner.ERROR_BINARY_MISSING, runner.ERROR_TIMEOUT, runner.ERROR_EXIT, runner.ERROR_MALFORMED])
def test_tool_failures_are_recorded_not_raised(patched, tmp_path, kind):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = runner.Sib1FileResult(run=None, error_kind=kind, error=f"{kind} happened")
    [report] = _decode(tmp_path)
    assert report.confidence == "partial" and report.plmn is None
    assert report.extra["sib1"]["status"] == kind and report.extra["sib1"]["tool_ran"] is False
    assert kind in report.extra["sib1"]["reason"]


def test_a_tool_that_locked_a_different_pci_is_not_believed(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=300)
    patched.file_runs[300] = _file_result()      # the stream's MIB says PCI 257
    [report] = _decode(tmp_path)
    assert report.plmn is None and report.extra["sib1"]["status"] == "pci_mismatch"


def test_a_tool_mib_that_disagrees_with_the_search_mib_is_not_believed(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=10, pci=257)   # geometry chosen from index 10
    patched.file_runs[257] = _file_result()                                  # tool's MIB says 11
    [report] = _decode(tmp_path)
    assert report.plmn is None and report.extra["sib1"]["status"] == "mib_mismatch"


def test_reserved_table_row_means_no_attempt(patched, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "coreset0_30_30", lambda idx, shared_spectrum=False: None)
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    [report] = _decode(tmp_path)
    assert report.extra["sib1"]["status"] == "geometry_unavailable" and patched.file_calls == []


def test_15_khz_cell_passes_no_geometry_and_case_a(patched, tmp_path):
    res = _mib_result(k_ssb=6, coreset0=6, pci=77, scs_khz=15)
    res = replace(res, decodes=tuple(replace(d, mib=replace(d.mib, subcarrier_spacing_common_khz=15)) for d in res.decodes))
    patched.search_by_scs[15] = res
    patched.file_runs[77] = _file_result("nr_sib1_file_synth_mib_only.jsonl")
    [report] = _decode(tmp_path)
    call = patched.file_calls[0]
    assert call["pattern"] == "A" and call["ssb_scs_khz"] == 15 and call["geometry"].explicit is None
    assert report.extra["sib1"]["coreset0"]["source"] == "srsran_tables"


def test_no_cell_found_runs_no_sib1(patched, tmp_path):
    [report] = _decode(tmp_path)
    assert report.pci is None and report.confidence == "unverified" and "sib1" not in report.extra
    assert patched.file_calls == []


def test_bare_plugin_output_has_no_sib1_key_and_calls_no_tool(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = _file_result()
    [report] = NrPlugin().decode(_capture(tmp_path))
    assert report.confidence == "partial" and "sib1" not in report.extra
    assert (report.plmn, report.cell_id, report.tac_lac) == (None, None, None)
    assert patched.file_calls == []


def test_scs_option_restricts_the_search(patched, tmp_path):
    patched.search_by_scs[15] = _mib_result(k_ssb=31, coreset0=6, pci=9, scs_khz=15)
    assert NrPlugin(scs_khz=30).decode(_capture(tmp_path))[0].pci is None
    assert NrPlugin(scs_khz=15).decode(_capture(tmp_path))[0].pci == 9
    with pytest.raises(ValueError):
        NrPlugin(scs_khz=60)


def test_decode_with_hint_also_runs_the_sib1_stage(patched, tmp_path):
    patched.search_by_scs[30] = _mib_result(k_ssb=6, coreset0=11, pci=257)
    patched.file_runs[257] = _file_result()
    _wire_asn1(patched, patched.file_runs[257], sib1_json=_text("sib1_srsran_refvector_pci500.json"))
    [report] = NrPlugin(sib1=True).decode_with_hint(_capture(tmp_path), {"scs_khz": 30, "duplex": "tdd"})
    assert report.cell_id == REF_NCI_HEX and report.extra["decode_hint"]["path"] == "hinted"


# --------------------------------------------------------------------------------------------
# End to end through the REAL binaries on a SYNTHETIC signal.

_BUILD = _REPO / "build"
_GEN = _BUILD / "nr_sib1_file" / "gen_nr_sib1_synth"
_SIB1_FILE = _BUILD / "nr_sib1_file" / "nr_sib1_file"
_SIB1_ASN1 = _BUILD / "nr_sib1_asn1"
_TOOLS_PRESENT = all(p.is_file() for p in (_GEN, _SIB1_FILE, _SIB1_ASN1, _REPO / SSB_FILE_TEST_RELATIVE_PATH))


@pytest.mark.skipif(not _TOOLS_PRESENT, reason="needs scripts/build_nr_sib1_file.sh, build_nr_sib1_asn1.sh and ssb_file_test")
def test_end_to_end_synthetic_signal_through_the_real_binaries(tmp_path):
    """SYNTHETIC. `gen_nr_sib1_synth` (srsRAN's own transmit functions) writes a {30,30} kHz index-11 cell
    (PCI 257, k_SSB 6) carrying srsRAN's test-network SIB1: MCC 001, MNC 01, TAC 100, NCI 0x001234501.
    That identity is srsRAN's reference-vector content, NOT an observed network, and a pass here shows
    only that srsRAN's encoder, srsRAN's decoder and this project's glue agree with each other."""
    data_path = tmp_path / "cap.sigmf-data"
    subprocess.run(
        [str(_GEN), "-o", str(data_path), "-r", "30.72e6", "-f", "2668.80e6", "-F", "2668.80e6",
         "--ssb-scs", "30", "--pdcch-scs", "30", "--pattern", "C", "--pci", "257", "--ssb-idx", "1",
         "--k-ssb", "6", "--frames", "6", "--delay", "5321", "--cfo-hz", "350", "--n0-db", "-62",
         "--ncrb", "100", "--coreset0-idx", "11", "--coreset0-nrb", "48", "--coreset0-nsymb", "1",
         "--coreset0-offset-rb", "14"],
        check=True, capture_output=True, timeout=60,
    )
    capture = _capture(tmp_path, data=None)
    capture = replace(capture, sample_count=data_path.stat().st_size // 8)
    [report] = NrPlugin(sib1=True, native_windows=False).decode(capture)
    assert report.pci == 257
    assert report.confidence == "decoded"
    assert report.plmn == REF_PLMN and report.tac_lac == REF_TAC and report.cell_id == REF_NCI_HEX
    sib1 = report.extra["sib1"]
    assert sib1["status"] == "decoded"
    assert [t["verdict"] for t in sib1["tbs"]].count("accepted_sib1") >= 1
    assert sib1["coreset0"]["source"] == "TS38213_Table_13-4"


@pytest.mark.skipif(not _TOOLS_PRESENT, reason="needs scripts/build_nr_sib1_file.sh, build_nr_sib1_asn1.sh and ssb_file_test")
def test_end_to_end_synthetic_dmrs_type_a_position_3(tmp_path):
    """SYNTHETIC. Same as the test above but dmrs-TypeA-Position pos3 in the MIB and in the transmitted PDSCH
    (`--typea-pos 3 --prbs 8`). Guards the bug the MATLAB oracle found: the PDSCH DMRS typeA_pos was never set
    from the MIB, so every pos3 cell ended `dci_only`. Identity is srsRAN's test-network identity."""
    data_path = tmp_path / "cap.sigmf-data"
    subprocess.run(
        [str(_GEN), "-o", str(data_path), "-r", "30.72e6", "-f", "2668.80e6", "-F", "2668.80e6",
         "--ssb-scs", "30", "--pdcch-scs", "30", "--pattern", "C", "--pci", "257", "--ssb-idx", "1",
         "--k-ssb", "6", "--frames", "6", "--delay", "5321", "--cfo-hz", "350", "--n0-db", "-62",
         "--ncrb", "100", "--coreset0-idx", "11", "--coreset0-nrb", "48", "--coreset0-nsymb", "1",
         "--coreset0-offset-rb", "14", "--typea-pos", "3", "--prbs", "8"],
        check=True, capture_output=True, timeout=60,
    )
    capture = replace(_capture(tmp_path, data=None), sample_count=data_path.stat().st_size // 8)
    [report] = NrPlugin(sib1=True, native_windows=False).decode(capture)
    assert report.pci == 257 and report.confidence == "decoded"
    assert report.plmn == REF_PLMN and report.tac_lac == REF_TAC and report.cell_id == REF_NCI_HEX
    assert report.extra["dmrs_type_a_position"] == 3
    assert report.extra["sib1"]["accepted_occurrences"] >= 2
