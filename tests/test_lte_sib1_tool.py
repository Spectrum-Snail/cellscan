# SPDX-License-Identifier: AGPL-3.0-or-later
"""tools/lte_sib1_file and cellscan/decoders/lte/sib1_tool.py (M21.1).

No hardware, no real binary and no real IQ: everything here runs by default.

Fixtures: tests/data/lte_sib1_*.jsonl are SYNTHETIC. They keep the event structure of the built tool's
output; every identity value is invented and every payload_hex is made by
tools/lte_sib1_file/gen_lte_sib1_synth (srsRAN's own BCCH-DL-SCH packer, never text-edited). The
`lte_sib1_bad_*` files are derived from `lte_sib1_decoded_fdd.jsonl` and are deliberately malformed.
"""

from __future__ import annotations

import copy
import json
import os
import re
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from cellscan.decoders.lte import sib1_tool as t
from cellscan.model import lte_constants as lc
from cellscan.model.cell_report import Plmn

_DATA = Path(__file__).parent / "data"
_REPO = Path(__file__).resolve().parents[1]
_C_SOURCE = _REPO / "tools" / "lte_sib1_file" / "lte_sib1_file.cc"


def _fixture(name: str) -> str:
    return (_DATA / name).read_text()


# ---------------------------------------------------------------------------
# A small builder for internally consistent tool output
# ---------------------------------------------------------------------------

_PLMN = {"mcc": "001", "mnc": "07", "mcc_present": True, "reserved_for_operator": "notReserved"}


def _sib1_event(**over):
    ev = {
        "event": "sib1", "occasion_index": 2, "sfn": 916, "rv": 3, "plmns": [dict(_PLMN)],
        "tac": 1, "cell_identity": 257, "cell_barred": "notBarred",
        "intra_freq_reselection": "allowed", "freq_band_indicator": 28, "tdd_cfg": None,
        "payload_hex": "4040040f00010000101815b11081044c23a1",
    }
    ev.update(over)
    return ev


def _mib_event(index, sfn, *, prb=50, ports=4, checked=True, event="mib", **over):
    ev = {
        "event": event, "index": index, "sfn": sfn, "prb": prb, "ports": ports,
        "phich_length": "normal", "phich_resources": "1", "cfo_hz": 12.5,
        "sample_offset": 0, "sf0_start_sample": 128 + index, "snr_db": 5.6,
    }
    if event == "mib":
        ev["sfn_checked"] = checked
    ev.update(over)
    return ev


def _attempt_event(index, sfn, *, crc=True):
    return {"event": "sib1_attempt", "index": index, "sfn": sfn, "dci_found": True, "rv": 3,
            "mcs": 2, "tbs": 144, "crc_ok": crc, "snr_db": 6.3}


def make_run(*, prb=50, pci=101, mibs=None, rejected=(), sib1s=None, attempts=None,
             frame_type="fdd", summary_over=None):
    """A consistent run: start, mibs, attempts, sib1s, summary (as dicts)."""
    mibs = mibs if mibs is not None else [_mib_event(1, 915, checked=False), _mib_event(2, 916)]
    sib1s = sib1s if sib1s is not None else [_sib1_event()]
    attempts = attempts if attempts is not None else [
        _attempt_event(i + 1, 916 + 2 * i) for i in range(max(1, len(sib1s)))]
    rate = lc.LTE_PRB_TO_SAMPLE_RATE_HZ[prb]
    start = {"event": "start", "schema": 1, "tool": "lte_sib1_file", "pci": pci, "prb": prb,
             "rate_hz": rate, "frame_type": frame_type, "cfo_hint_hz": None, "max_frames": None,
             "warmup": False}
    first = None
    if mibs:
        m = mibs[0]
        first = {"sfn": m["sfn"], "prb": m["prb"], "ports": m["ports"], "phich_length": m["phich_length"],
                 "phich_resources": m["phich_resources"], "cfo_hz": m["cfo_hz"], "snr_db": m["snr_db"]}
    by_code = {c: 0 for c in t.TOOL_VIOLATION_CODES}
    for r in rejected:
        for c in r["violations"] if isinstance(r["violations"], list) else []:
            if c in by_code:
                by_code[c] += 1
    n_unpacked = len(sib1s)
    summary = {
        "event": "summary", "schema": 1, "pci": pci, "prb": prb, "rate_hz": rate, "frame_type": frame_type,
        "exit_reason": "eof", "subframes_read": 9999, "aligned_subframes": 9990, "sync_losses": 0,
        "mib_attempts": 1000, "mib_crc_pass": len(mibs) + len(rejected), "mib_accepted": len(mibs),
        "mib_rejected": len(rejected), "mib_rejected_by_code": by_code,
        "mib_sfn_agreements": sum(1 for m in mibs if m.get("sfn_checked")),
        "mib_confirmed": any(m.get("sfn_checked") for m in mibs), "mib": first,
        "mib_events_suppressed": 0, "mib_rejected_events_suppressed": 0,
        "sib1_attempts": len(attempts), "sib1_attempt_events_suppressed": 0,
        "dci_found": len(attempts), "pdsch_crc_pass": n_unpacked, "sib1_unpacked": n_unpacked,
        "other_bcch": 0, "unpack_fail": 0, "distinct_sib1_payloads": len(sib1s),
        "sib1_payloads": [{"payload_hex": s["payload_hex"], "count": 1, "first_sfn": s["sfn"]} for s in sib1s],
        "sib1_payloads_dropped": 0, "first_sf0_start_sample": 128 if mibs else None,
        "elapsed_s": 0.42, "peak_rss_kb": 95000,
    }
    if summary_over:
        summary.update(summary_over)
    return [start, *mibs, *rejected, *attempts, *sib1s, summary]


def to_text(lines) -> str:
    return "\n".join(json.dumps(x) for x in lines) + "\n"


def rejected_event(index, *, prb, ports=2, violations, sfn=61):
    return _mib_event(index, sfn, prb=prb, ports=ports, event="mib_rejected", violations=violations,
                      phich_length="extended", phich_resources="2")


# ---------------------------------------------------------------------------
# Parser: valid input
# ---------------------------------------------------------------------------


def test_valid_decoded_run_parses():
    run = t.parse_jsonl(to_text(make_run()))
    assert run.start.pci == 101 and run.start.prb == 50
    assert [m.index for m in run.mibs] == [1, 2]
    assert run.mibs[1].sfn_checked and not run.mibs[0].sfn_checked
    assert run.sib1s[0].cell_identity == 257
    assert run.sib1s[0].cell_id_hex == "0x0000101"
    assert run.sib1s[0].enb_id == 1 and run.sib1s[0].cell_sector_id == 1
    assert run.summary.mib_confirmed is True


def test_blank_lines_are_ignored_and_warmup_parses():
    text = (
        '{"event":"start","schema":1,"tool":"lte_sib1_file","pci":0,"prb":50,"rate_hz":15360000,'
        '"frame_type":"fdd","cfo_hint_hz":null,"max_frames":null,"warmup":true}\n\n'
        '{"event":"summary","schema":1,"exit_reason":"warmup","pci":0,"prb":50}\n'
    )
    run = t.parse_jsonl(text)
    assert run.summary is None and run.start.warmup


def test_rejected_mib_may_be_out_of_domain_but_must_say_why():
    rej = rejected_event(3, prb=150, violations=["dl_prb_not_mib_encodable", "prb_ne_file_rate"])
    run = t.parse_jsonl(to_text(make_run(rejected=[rej])))
    assert run.rejected_mibs[0].prb == 150
    assert run.rejected_mibs[0].violations == ("dl_prb_not_mib_encodable", "prb_ne_file_rate")


# ---------------------------------------------------------------------------
# Parser: every out-of-domain / contradictory input is rejected loudly
# ---------------------------------------------------------------------------


def _mutate(path, value):
    """Return a mutator setting `path` (a list of keys/indices into the line list) to `value`."""

    def apply(lines):
        node = lines
        for key in path[:-1]:
            node = node[key]
        if value is _DELETE:
            del node[path[-1]]
        else:
            node[path[-1]] = value
        return lines

    return apply


_DELETE = object()
# line indices in make_run(): 0 start, 1-2 mibs, 3 attempt, 4 sib1, 5 summary
_S, _M0, _M1, _A, _SB, _SM = 0, 1, 2, 3, 4, 5

_BAD_FIELDS = [
    ("start schema version", _mutate([_S, "schema"], 2)),
    ("start wrong tool", _mutate([_S, "tool"], "srsue")),
    ("start pci 504", _mutate([_S, "pci"], 504)),
    ("start pci negative", _mutate([_S, "pci"], -1)),
    ("start prb 51", _mutate([_S, "prb"], 51)),
    ("start rate not the PRB's standard rate", _mutate([_S, "rate_hz"], 7.68e6)),
    ("start frame_type", _mutate([_S, "frame_type"], "fddd")),
    ("start pci as bool", _mutate([_S, "pci"], True)),
    ("start missing field", _mutate([_S, "warmup"], _DELETE)),
    ("accepted mib prb 125", _mutate([_M0, "prb"], 125)),
    ("accepted mib prb 150", _mutate([_M1, "prb"], 150)),
    ("accepted mib ports 3", _mutate([_M0, "ports"], 3)),
    ("accepted mib sfn 1024", _mutate([_M0, "sfn"], 1024)),
    ("accepted mib sfn negative", _mutate([_M0, "sfn"], -1)),
    ("accepted mib phich length", _mutate([_M0, "phich_length"], "short")),
    ("accepted mib phich resources", _mutate([_M0, "phich_resources"], "3")),
    ("accepted mib cfo not finite", _mutate([_M0, "cfo_hz"], "inf")),
    ("accepted mib sfn_checked missing", _mutate([_M0, "sfn_checked"], _DELETE)),
    ("attempt dci false but rv present", _mutate([_A, "dci_found"], False)),
    ("attempt sfn out of range", _mutate([_A, "sfn"], 2048)),
    ("sib1 mcc two digits", _mutate([_SB, "plmns", 0, "mcc"], "60")),
    ("sib1 mcc not digits", _mutate([_SB, "plmns", 0, "mcc"], "6a2")),
    ("sib1 mcc null on first entry", _mutate([_SB, "plmns", 0, "mcc"], None)),
    ("sib1 mnc one digit", _mutate([_SB, "plmns", 0, "mnc"], "4")),
    ("sib1 mnc four digits", _mutate([_SB, "plmns", 0, "mnc"], "0004")),
    ("sib1 mnc as int", _mutate([_SB, "plmns", 0, "mnc"], 4)),
    ("sib1 first plmn omits mcc", _mutate([_SB, "plmns", 0, "mcc_present"], False)),
    ("sib1 reserved_for_operator", _mutate([_SB, "plmns", 0, "reserved_for_operator"], "maybe")),
    ("sib1 empty plmn list", _mutate([_SB, "plmns"], [])),
    ("sib1 seven plmns", _mutate([_SB, "plmns"], [dict(_PLMN)] * (lc.LTE_MAX_PLMN_ENTRIES + 1))),
    ("sib1 tac 65536", _mutate([_SB, "tac"], 65536)),
    ("sib1 tac negative", _mutate([_SB, "tac"], -1)),
    ("sib1 cell identity 2^28", _mutate([_SB, "cell_identity"], 1 << 28)),
    ("sib1 cell identity as string", _mutate([_SB, "cell_identity"], "0x0000101")),
    ("sib1 cell_barred", _mutate([_SB, "cell_barred"], "maybe")),
    ("sib1 intra_freq_reselection", _mutate([_SB, "intra_freq_reselection"], "sometimes")),
    ("sib1 freq band 0", _mutate([_SB, "freq_band_indicator"], 0)),
    ("sib1 freq band 65", _mutate([_SB, "freq_band_indicator"], 65)),
    ("sib1 tdd sf_assignment 7", _mutate([_SB, "tdd_cfg"], {"sf_assignment": 7, "special_sf_patterns": 7})),
    ("sib1 tdd special pattern 9", _mutate([_SB, "tdd_cfg"], {"sf_assignment": 2, "special_sf_patterns": 9})),
    ("sib1 payload odd length", _mutate([_SB, "payload_hex"], "405")),
    ("sib1 payload upper case", _mutate([_SB, "payload_hex"], "4058AB")),
    ("sib1 payload empty", _mutate([_SB, "payload_hex"], "")),
    ("summary unknown exit_reason", _mutate([_SM, "exit_reason"], "crashed")),
    ("summary schema", _mutate([_SM, "schema"], 3)),
    ("summary count: accepted too high", _mutate([_SM, "mib_accepted"], 3)),
    ("summary count: crc pass", _mutate([_SM, "mib_crc_pass"], 9)),
    ("summary count: attempts", _mutate([_SM, "sib1_attempts"], 5)),
    ("summary count: crc vs unpacked", _mutate([_SM, "pdsch_crc_pass"], 2)),
    ("summary: confirmed flag contradicts agreements", _mutate([_SM, "mib_confirmed"], False)),
    ("summary: pci disagrees with start", _mutate([_SM, "pci"], 202)),
    ("summary: payload set disagrees with sib1 events",
     _mutate([_SM, "sib1_payloads", 0, "payload_hex"], "4058")),
    ("summary: by_code keys", _mutate([_SM, "mib_rejected_by_code"], {"x": 1})),
    ("summary: first-MIB block missing", _mutate([_SM, "mib"], None)),
    ("summary: first-MIB prb is not the file's", _mutate([_SM, "mib", "prb"], 25)),
]


@pytest.mark.parametrize("label,mutator", _BAD_FIELDS, ids=[b[0] for b in _BAD_FIELDS])
def test_parser_rejects_out_of_domain_or_inconsistent_output(label, mutator):
    lines = mutator(copy.deepcopy(make_run()))
    with pytest.raises(t.Sib1ToolParseError):
        t.parse_jsonl(to_text(lines))


def test_parser_rejects_a_mib_accepted_on_a_different_prb_than_the_files():
    lines = make_run()
    lines[_M0]["prb"] = 25
    lines[_M1]["prb"] = 25
    lines[_SM]["mib"]["prb"] = 25
    with pytest.raises(t.Sib1ToolParseError):
        t.parse_jsonl(to_text(lines))


@pytest.mark.parametrize(
    "rej",
    [
        rejected_event(3, prb=150, violations=["prb_ne_file_rate"]),                       # omits the unencodable code
        rejected_event(3, prb=125, violations=["dl_prb_not_mib_encodable"]),               # omits prb_ne_file_rate
        rejected_event(3, prb=50, ports=3, violations=["prb_ne_file_rate"]),               # omits the ports code
        rejected_event(3, prb=25, violations=[]),
        rejected_event(3, prb=25, violations=["prb_made_up"]),
        rejected_event(3, prb=25, violations=["prb_ne_file_rate", "prb_ne_file_rate"]),
        rejected_event(3, prb=25, violations="prb_ne_file_rate"),
    ],
    ids=["150-misses-code", "125-misses-code", "ports-misses-code", "empty", "unknown", "duplicate", "not-a-list"],
)
def test_parser_rejects_a_rejected_mib_that_misstates_its_violations(rej):
    with pytest.raises(t.Sib1ToolParseError):
        t.parse_jsonl(to_text(make_run(rejected=[rej])))


def test_parser_structural_failures():
    good = to_text(make_run())
    lines = good.splitlines()
    cases = {
        "truncated (no summary)": "\n".join(lines[:-1]),
        "empty": "",
        "no start": "\n".join(lines[1:]),
        "second start": lines[0] + "\n" + good,
        "event after summary": good + lines[1] + "\n",
        "malformed json": good + "{not json\n",
        "NaN literal": good.replace("5.6", "NaN", 1),
        "not an object": "[1,2]\n",
        "unknown event": lines[0] + "\n" + '{"event":"mystery"}\n' + "\n".join(lines[1:]),
        "event is not a string": '{"event":3}\n',
    }
    for name, text in cases.items():
        with pytest.raises(t.Sib1ToolParseError):
            t.parse_jsonl(text)
        # one line per failure is enough to name it
        assert name


@pytest.mark.parametrize("reason", ["bad_args", "io_error", "init_failed"])
def test_a_fatal_summary_is_reported_as_such(reason):
    lines = [make_run()[0], {"event": "summary", "schema": 1, "exit_reason": reason, "detail": "boom"}]
    with pytest.raises(t.Sib1ToolReportedFailure) as ei:
        t.parse_jsonl(to_text(lines))
    assert ei.value.exit_reason == reason and ei.value.detail == "boom"


def test_domain_helper_matches_the_c_gate_semantics():
    assert t.mib_domain_violations(50, 2, 50) == ()
    assert t.mib_domain_violations(150, 2, 100) == ("dl_prb_not_mib_encodable", "prb_ne_file_rate")
    assert t.mib_domain_violations(75, 1, 100) == ("prb_ne_file_rate",)
    assert t.mib_domain_violations(100, 3, 100) == ("n_ports_not_pbch_crc_mask",)


# ---------------------------------------------------------------------------
# CellReport field mapping
# ---------------------------------------------------------------------------


def test_decoded_when_mib_and_sib1_both_passed():
    f = t.report_fields(t.parse_jsonl(to_text(make_run())))
    assert f["confidence"] == "decoded"
    assert f["technology"] == "lte"
    assert f["pci"] == 101
    assert f["bandwidth_hz"] == 10e6
    assert f["cell_id"] == "0x0000101"
    assert f["plmn"] == Plmn(mcc="001", mnc="07")
    assert f["tac_lac"] == 1
    ex = f["extra"]
    assert (ex["dl_prb"], ex["n_ports"], ex["phich_length"], ex["phich_resources"]) == (50, 4, "normal", "1")
    assert ex["enb_id"] == 1 and ex["cell_sector_id"] == 1
    assert ex["cell_barred"] is False and ex["freq_band_indicator"] == 28
    assert ex["n_id_1"] == 33 and ex["n_id_2"] == 2
    assert "cp" not in ex  # the tool assumes normal CP; it does not detect it
    assert ex["thin_decoder"]["tool"] == "lte_sib1_file"
    assert ex["thin_decoder"]["sib1"]["payloads"][0]["count"] == 1
    assert "tdd_config" not in ex


def test_mib_only_is_partial_with_no_identity():
    run = t.parse_jsonl(to_text(make_run(sib1s=[], attempts=[_attempt_event(1, 916, crc=False)],
                                         summary_over={"pdsch_crc_pass": 0, "sib1_unpacked": 0})))
    f = t.report_fields(run)
    assert f["confidence"] == "partial"
    assert f["pci"] == 101 and f["bandwidth_hz"] == 10e6
    assert f["cell_id"] is None and f["plmn"] is None and f["tac_lac"] is None
    assert "enb_id" not in f["extra"]


def test_a_single_unconfirmed_mib_is_unverified_and_populates_nothing():
    run = t.parse_jsonl(to_text(make_run(mibs=[_mib_event(1, 915, checked=False)], sib1s=[], attempts=[],
                                         summary_over={"pdsch_crc_pass": 0, "sib1_unpacked": 0})))
    f = t.report_fields(run)
    assert f["confidence"] == "unverified"
    assert all(f[k] is None for k in ("pci", "bandwidth_hz", "cell_id", "plmn", "tac_lac"))
    assert f["extra"]["thin_decoder"]["pci_hypothesis"] == 101
    assert f["extra"]["thin_decoder"]["mib"]["confirmed"] is False


def test_no_mib_at_all_is_unverified_and_rejected_mibs_are_kept_as_diagnostics():
    rej = rejected_event(1, prb=150, violations=["dl_prb_not_mib_encodable", "prb_ne_file_rate"])
    run = t.parse_jsonl(to_text(make_run(mibs=[], sib1s=[], attempts=[], rejected=[rej],
                                         summary_over={"pdsch_crc_pass": 0, "sib1_unpacked": 0})))
    f = t.report_fields(run)
    assert f["confidence"] == "unverified"
    assert f["pci"] is None and f["bandwidth_hz"] is None
    rejected = f["extra"]["rejected_mibs"]
    assert "rejected_mibs" not in f["extra"]["thin_decoder"]  # M21.2: top level, like rejected_found_cells
    pci = f["extra"]["thin_decoder"]["pci_hypothesis"]
    assert rejected == [{"pci_hypothesis": pci, "index": 1, "sfn": 61, "prb": 150, "n_ports": 2, "phich_length": "extended",
                         "phich_resources": "2", "cfo_hz": 12.5,
                         "violations": ["dl_prb_not_mib_encodable", "prb_ne_file_rate"]}]
    assert f["extra"]["thin_decoder"]["mib"]["rejected_by_code"]["dl_prb_not_mib_encodable"] == 1


def test_a_rejected_mib_never_feeds_a_cell_field():
    rej = rejected_event(9, prb=100, ports=1, violations=["prb_ne_file_rate"])
    f = t.report_fields(t.parse_jsonl(to_text(make_run(rejected=[rej]))))
    assert f["bandwidth_hz"] == 10e6 and f["extra"]["dl_prb"] == 50 and f["extra"]["n_ports"] == 4
    assert f["extra"]["rejected_mibs"][0]["prb"] == 100
    assert f["extra"]["rejected_mibs"][0]["pci_hypothesis"] == f["pci"]


def test_sib1_with_a_single_accepted_mib_is_still_decoded():
    # A CRC-24-passing, unpackable SIB1 needs a MIB behind it; the SIB1 is the corroboration.
    run = t.parse_jsonl(to_text(make_run(mibs=[_mib_event(1, 915, checked=False)])))
    assert t.report_fields(run)["confidence"] == "decoded"


def test_conflicting_sib1_identities_are_reported_not_reconciled():
    other = _sib1_event(cell_identity=258, payload_hex="4040040f00010000102815b11081044c23a1", sfn=918)
    run = t.parse_jsonl(to_text(make_run(sib1s=[_sib1_event(), other])))
    f = t.report_fields(run)
    assert f["confidence"] == "partial"
    assert f["cell_id"] is None and f["plmn"] is None and f["tac_lac"] is None
    conflict = f["extra"]["thin_decoder"]["sib1_conflict"]
    assert [c["cell_id"] for c in conflict] == ["0x0000101", "0x0000102"]


def test_two_payloads_with_one_identity_are_not_a_conflict():
    other = _sib1_event(payload_hex="4040040f00010000101815b11081044c23a2", sfn=918)
    f = t.report_fields(t.parse_jsonl(to_text(make_run(sib1s=[_sib1_event(), other]))))
    assert f["confidence"] == "decoded" and f["extra"]["thin_decoder"]["sib1_conflict"] is None


def test_multi_plmn_populates_first_entry_and_lists_all():
    plmns = [dict(_PLMN), {"mcc": "001", "mnc": "99", "mcc_present": False, "reserved_for_operator": "reserved"}]
    f = t.report_fields(t.parse_jsonl(to_text(make_run(sib1s=[_sib1_event(plmns=plmns)]))))
    assert f["plmn"] == Plmn("001", "07")
    assert f["extra"]["plmn_list"][1] == {"mcc": "001", "mnc": "99", "reserved_for_operator": "reserved"}


def test_tdd_config_is_reported_in_extra():
    ev = _sib1_event(tdd_cfg={"sf_assignment": 2, "special_sf_patterns": 7})
    f = t.report_fields(t.parse_jsonl(to_text(make_run(prb=100, sib1s=[ev], frame_type="tdd",
                                                       mibs=[_mib_event(1, 5, prb=100, checked=False),
                                                             _mib_event(2, 6, prb=100)]))))
    assert f["extra"]["tdd_config"] == {"sf_assignment": 2, "special_sf_patterns": 7}
    assert f["bandwidth_hz"] == 20e6


def test_mnc_with_a_leading_zero_stays_a_string():
    ev = _sib1_event(plmns=[{**_PLMN, "mnc": "007"}])
    f = t.report_fields(t.parse_jsonl(to_text(make_run(sib1s=[ev]))))
    assert f["plmn"].mnc == "007"


def test_cell_id_is_seven_hex_digits_zero_padded():
    ev = _sib1_event(cell_identity=0x1A2B03)
    assert t.parse_jsonl(to_text(make_run(sib1s=[ev]))).sib1s[0].cell_id_hex == "0x01A2B03"


def test_report_fields_refuses_a_warmup_run():
    text = (
        '{"event":"start","schema":1,"tool":"lte_sib1_file","pci":0,"prb":50,"rate_hz":15360000,'
        '"frame_type":"fdd","cfo_hint_hz":null,"max_frames":null,"warmup":true}\n'
        '{"event":"summary","schema":1,"exit_reason":"warmup","pci":0,"prb":50}\n'
    )
    with pytest.raises(ValueError):
        t.report_fields(t.parse_jsonl(text))


# ---------------------------------------------------------------------------
# The C source's mirrored constants agree with lte_constants.py
# ---------------------------------------------------------------------------


def test_c_source_constants_match_the_python_constants():
    src = _C_SOURCE.read_text()
    table = re.search(r"PRB_RATE_TABLE\[\] = \{(.*?)\};", src, re.S).group(1)
    pairs = {int(p): float(r) for p, r in re.findall(r"\{(\d+),\s*([0-9.e+]+)\}", table)}
    assert pairs == lc.LTE_PRB_TO_SAMPLE_RATE_HZ
    assert int(re.search(r"PCI_COUNT = (\d+);", src).group(1)) == lc.LTE_PCI_COUNT
    ports = re.search(r"PBCH_PORTS\[\] = \{(.*?)\};", src).group(1)
    assert tuple(int(x) for x in ports.split(",")) == lc.LTE_PBCH_ANTENNA_PORT_COUNTS
    assert int(re.search(r"SFN_MODULUS\s*= (\d+);", src).group(1)) == lc.LTE_SFN_MODULUS
    assert int(re.search(r"SCHEMA_VERSION = (\d+);", src).group(1)) == t.SCHEMA_VERSION
    codes = re.findall(r'V_[A-Z_]+\s*= "([a-z_]+)";', src)
    assert tuple(codes) == t.TOOL_VIOLATION_CODES
    assert set(t.TOOL_VIOLATION_CODES) | {t.VIOLATION_PCI_OUT_OF_RANGE} >= set(codes)


# ---------------------------------------------------------------------------
# Runner (fake executable)
# ---------------------------------------------------------------------------

_FAKE_TEMPLATE = '''#!{python}
import json, os, sys
home = os.environ["HOME"]
wis = os.path.join(home, ".srsran_fftwisdom")
args = sys.argv[1:]
log = os.environ.get("FAKE_LOG")
if log:
    with open(log, "a") as fh:
        fh.write(json.dumps({{"args": args, "home": home,
            "wisdom_in": open(wis, "rb").read().decode("latin1") if os.path.exists(wis) else None}}) + "\\n")
MODE = {mode!r}
def start(warm):
    prb = int(args[args.index("--prb") + 1])
    rate = {{6: 1920000, 15: 3840000, 25: 7680000, 50: 15360000, 75: 23040000, 100: 30720000}}[prb]
    return {{"event": "start", "schema": 1, "tool": "lte_sib1_file", "pci": int(args[args.index("--pci") + 1]) if "--pci" in args else 0,
            "prb": prb, "rate_hz": rate, "frame_type": "fdd", "cfo_hint_hz": None, "max_frames": None, "warmup": warm}}
if "--warmup" in args:
    marker = b"plan%d;" % int(args[args.index("--prb") + 1])
    have = open(wis, "rb").read() if os.path.exists(wis) else b""
    if marker not in have:
        with open(wis, "ab") as fh:
            fh.write(marker)
    print(json.dumps(start(True)))
    print(json.dumps({{"event": "summary", "schema": 1, "exit_reason": "warmup", "pci": 0, "prb": int(args[args.index("--prb") + 1])}}))
    sys.exit(0)
if MODE == "sleep":
    import time; time.sleep(30)
if MODE == "grow_wisdom":
    with open(wis, "ab") as fh:
        fh.write(b"NEWPLAN")
if MODE == "garbage":
    print("this is not json"); sys.exit(0)
if MODE == "rc1":
    sys.stdout.write(open({canned!r}).read()); sys.exit(1)
if MODE == "fatal":
    print(json.dumps(start(False)))
    print(json.dumps({{"event": "summary", "schema": 1, "exit_reason": "io_error", "detail": "cannot open input"}}))
    sys.exit(3)
sys.stdout.write(open({canned!r}).read())
sys.exit(0)
'''


def _make_fake(tmp_path: Path, mode: str = "ok", canned: str | None = None) -> Path:
    canned_path = tmp_path / "canned.jsonl"
    canned_path.write_text(canned if canned is not None else to_text(make_run()))
    exe = tmp_path / f"fake_{mode}"
    exe.write_text(_FAKE_TEMPLATE.format(python=sys.executable, mode=mode, canned=str(canned_path)))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


@pytest.fixture
def operator_home(tmp_path, monkeypatch):
    """A stand-in for the operator's real HOME holding a wisdom file that must never change."""
    home = tmp_path / "operator_home"
    home.mkdir()
    (home / ".srsran_fftwisdom").write_bytes(b"OPERATOR-WISDOM")
    monkeypatch.setenv("HOME", str(home))
    return home


def _run(tmp_path, exe, **kw):
    state = tmp_path / "state"
    args = dict(sample_rate_hz=15.36e6, pci=101, prb=50, binary=exe, state=state)
    args.update(kw)
    return t.run_sib1_tool(tmp_path / "x.cf32", **args)


def test_runner_happy_path_uses_a_private_home_with_the_frozen_wisdom(tmp_path, operator_home, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    exe = _make_fake(tmp_path)
    res = _run(tmp_path, exe, cfo_hz=12.5, max_frames=300, frame_type="tdd")
    assert res.error is None and res.returncode == 0 and not res.timed_out
    assert res.run.start.pci == 101 and res.wisdom_extended is False
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    decode = calls[-1]
    assert decode["args"] == ["--input", str(tmp_path / "x.cf32"), "--rate", "15360000", "--pci", "101",
                              "--prb", "50", "--frame-type", "tdd", "--cfo-hz", "12.5", "--max-frames", "300"]
    assert Path(decode["home"]) != operator_home
    assert decode["wisdom_in"] is not None and decode["wisdom_in"].startswith("plan")
    # the operator's own wisdom is untouched, the frozen copy is as built, and the private HOME is gone
    assert (operator_home / ".srsran_fftwisdom").read_bytes() == b"OPERATOR-WISDOM"
    assert not Path(decode["home"]).exists()
    assert t.WISDOM_FILE_NAME not in [p.name for p in (tmp_path / "state").iterdir()]


def test_frozen_wisdom_is_not_modified_by_a_run_that_grows_it(tmp_path, operator_home):
    exe = _make_fake(tmp_path, "grow_wisdom")
    before = None
    res = _run(tmp_path, exe)
    frozen = tmp_path / "state" / "wisdom.frozen"
    before = frozen.read_bytes()
    assert res.wisdom_extended is True and res.error is None
    res2 = _run(tmp_path, exe)
    assert frozen.read_bytes() == before and res2.wisdom_extended is True


def test_every_run_gets_its_own_home(tmp_path, operator_home, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    exe = _make_fake(tmp_path)
    _run(tmp_path, exe)
    _run(tmp_path, exe)
    homes = [json.loads(x)["home"] for x in log.read_text().splitlines() if "--input" in x]
    assert len(homes) == 2 and homes[0] != homes[1]


def test_warmup_runs_once_per_cpu_and_reruns_when_the_cpu_changes(tmp_path, operator_home, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    exe = _make_fake(tmp_path)

    def warmups():
        return sum(1 for x in log.read_text().splitlines() if "--warmup" in x)

    _run(tmp_path, exe)
    n_first = warmups()
    assert n_first == 2 * len(lc.LTE_PRB_TO_SAMPLE_RATE_HZ)  # two passes over the six N_RB values
    meta = json.loads((tmp_path / "state" / "wisdom.frozen.json").read_text())
    assert meta["stable"] is True and meta["prb_set"] == sorted(lc.LTE_PRB_TO_SAMPLE_RATE_HZ)
    _run(tmp_path, exe)
    assert warmups() == n_first  # cached
    monkeypatch.setattr(t, "cpu_fingerprint", lambda: "a-different-cpu")
    _run(tmp_path, exe)
    assert warmups() == 2 * n_first


def test_frozen_wisdom_key_includes_the_fftw_version(tmp_path, operator_home, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    exe = _make_fake(tmp_path)
    monkeypatch.setattr(t, "fftw_version", lambda binary: "fftw-3.3.10-test")

    def warmups():
        return sum(1 for x in log.read_text().splitlines() if "--warmup" in x)

    _run(tmp_path, exe)
    n_first = warmups()
    meta_path = tmp_path / "state" / "wisdom.frozen.json"
    assert json.loads(meta_path.read_text())["fftw_version"] == "fftw-3.3.10-test"
    _run(tmp_path, exe)
    assert warmups() == n_first  # same CPU, same FFTW: cached
    # A meta file written before the key existed is invalid.
    meta = json.loads(meta_path.read_text())
    del meta["fftw_version"]
    meta_path.write_text(json.dumps(meta))
    _run(tmp_path, exe)
    assert warmups() == 2 * n_first
    assert json.loads(meta_path.read_text())["fftw_version"] == "fftw-3.3.10-test"
    # A different FFTW build re-warms.
    monkeypatch.setattr(t, "fftw_version", lambda binary: "fftw-3.3.11-test")
    _run(tmp_path, exe)
    assert warmups() == 3 * n_first
    assert json.loads(meta_path.read_text())["fftw_version"] == "fftw-3.3.11-test"


def test_fftw_version_reads_the_library_string_then_falls_back(tmp_path, monkeypatch):
    t._fftw_version_cache.clear()
    exe = tmp_path / "tool"
    exe.write_text("x")
    lib = tmp_path / "libfftw3f.so.3"
    lib.write_bytes(b"0123456789")
    monkeypatch.setattr(t, "_resolve_fftw_library", lambda binary: lib)
    monkeypatch.setattr(t, "_read_fftw_version_string", lambda path: "fftw-3.3.10-sse2-avx")
    assert t.fftw_version(exe) == "fftw-3.3.10-sse2-avx"

    t._fftw_version_cache.clear()  # version string unreadable -> real path, size, mtime
    monkeypatch.setattr(t, "_read_fftw_version_string", lambda path: None)
    value = t.fftw_version(exe)
    assert str(lib) in value and "|10|" in value

    t._fftw_version_cache.clear()  # no library resolved -> the literal, with a warning
    monkeypatch.setattr(t, "_resolve_fftw_library", lambda binary: None)
    assert t.fftw_version(exe) == t.FFTW_VERSION_UNKNOWN
    t._fftw_version_cache.clear()


def test_fftw_version_of_the_real_library_is_readable_when_present():
    lib = Path("/lib/x86_64-linux-gnu/libfftw3f.so.3")
    if not lib.is_file():
        pytest.skip("libfftw3f not installed at the usual path")
    assert (t._read_fftw_version_string(lib) or "").startswith("fftw-")


def test_timeout_is_reported_not_retried(tmp_path, operator_home):
    exe = _make_fake(tmp_path, "sleep")
    res = _run(tmp_path, exe, timeout_s=1.0)
    assert res.timed_out and res.run is None and "timeout" in res.error and res.returncode is None


def test_unparseable_output_is_an_error_result(tmp_path, operator_home):
    res = _run(tmp_path, _make_fake(tmp_path, "garbage"))
    assert res.run is None and "not valid JSON" in res.error and res.returncode == 0


def test_nonzero_exit_is_an_error_even_with_a_complete_summary(tmp_path, operator_home):
    res = _run(tmp_path, _make_fake(tmp_path, "rc1"))
    assert res.run is None and "exit status 1" in res.error


def test_a_fatal_summary_is_an_error_result(tmp_path, operator_home):
    res = _run(tmp_path, _make_fake(tmp_path, "fatal"))
    assert res.run is None and "io_error" in res.error and res.returncode == 3


def test_invalid_arguments_raise_before_anything_is_spawned(tmp_path, operator_home):
    exe = _make_fake(tmp_path)
    for kw in ({"pci": 504}, {"pci": -1}, {"prb": 51}, {"sample_rate_hz": 30.72e6}, {"frame_type": "x"}):
        with pytest.raises(ValueError):
            _run(tmp_path, exe, **kw)
    assert not (tmp_path / "state").exists()


def test_missing_binary_raises_unavailable(tmp_path, operator_home):
    with pytest.raises(t.Sib1ToolUnavailable, match="build_lte_sib1_file.sh"):
        _run(tmp_path, tmp_path / "does_not_exist")


def test_one_process_per_pci_in_order_and_duplicates_refused(tmp_path, operator_home, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    exe = _make_fake(tmp_path)
    results = t.run_sib1_tool_for_pcis(tmp_path / "x.cf32", [101, 7], sample_rate_hz=15.36e6, prb=50,
                                       binary=exe, state=tmp_path / "state")
    assert [r.pci for r in results] == [101, 7]
    decodes = [json.loads(x)["args"] for x in log.read_text().splitlines() if "--input" in x]
    assert [a[a.index("--pci") + 1] for a in decodes] == ["101", "7"]
    with pytest.raises(ValueError):
        t.run_sib1_tool_for_pcis(tmp_path / "x.cf32", [7, 7], sample_rate_hz=15.36e6, prb=50, binary=exe,
                                 state=tmp_path / "state")


def test_command_line_is_logged_at_debug(tmp_path, operator_home, caplog):
    exe = _make_fake(tmp_path)
    with caplog.at_level("DEBUG", logger="cellscan.decoders.lte.sib1_tool"):
        _run(tmp_path, exe)
    assert any("--pci 101" in r.getMessage() and "HOME=" in r.getMessage() for r in caplog.records)


def test_cpu_fingerprint_is_stable_hex():
    a = t.cpu_fingerprint()
    assert a == t.cpu_fingerprint() and re.fullmatch(r"[0-9a-f]{64}", a)


def test_default_paths_follow_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(t.BINARY_ENV_VAR, str(tmp_path / "b"))
    monkeypatch.setenv(t.STATE_DIR_ENV_VAR, str(tmp_path / "s"))
    assert t.binary_path() == tmp_path / "b" and t.state_dir() == tmp_path / "s"
    monkeypatch.delenv(t.BINARY_ENV_VAR)
    monkeypatch.delenv(t.STATE_DIR_ENV_VAR)
    assert t.binary_path() == t.DEFAULT_BINARY_PATH and t.state_dir() == t.DEFAULT_STATE_DIR
    assert str(t.DEFAULT_BINARY_PATH).endswith("build/lte_sib1_file/lte_sib1_file")


# ---------------------------------------------------------------------------
# Synthetic tool output (tests/data/lte_sib1_*.jsonl)
# ---------------------------------------------------------------------------

# file, confidence, pci, bandwidth_hz, plmn, tac, cell_id, ports, tdd
_FIXTURES = [
    ("lte_sib1_decoded_fdd.jsonl", "decoded", 101, 10e6, ("001", "07"), 1, "0x0000101", 4, None),
    ("lte_sib1_decoded_tdd.jsonl", "decoded", 102, 20e6, ("001", "07"), 1, "0x0000102", 2,
     {"sf_assignment": 2, "special_sf_patterns": 7}),
    ("lte_sib1_decoded_sector_b.jsonl", "decoded", 112, 20e6, ("001", "05"), 2, "0x0000202", 2, None),
    ("lte_sib1_decoded_sector_a.jsonl", "decoded", 111, 20e6, ("001", "05"), 2, "0x0000201", 2, None),
    ("lte_sib1_mib_only.jsonl", "partial", 122, 5e6, None, None, None, 2, None),
]


@pytest.mark.parametrize("name,conf,pci,bw,plmn,tac,cell_id,ports,tdd", _FIXTURES, ids=[r[0] for r in _FIXTURES])
def test_fixtures_map_to_the_recorded_identity(name, conf, pci, bw, plmn, tac, cell_id, ports, tdd):
    run = t.parse_jsonl(_fixture(name))
    f = t.report_fields(run)
    assert f["confidence"] == conf and f["pci"] == pci and f["bandwidth_hz"] == bw
    assert f["plmn"] == (Plmn(*plmn) if plmn else None)
    assert f["tac_lac"] == tac and f["cell_id"] == cell_id
    assert f["extra"]["n_ports"] == ports
    assert f["extra"].get("tdd_config") == tdd
    assert run.summary.exit_reason == "eof" and run.summary.mib_crc_pass == (
        run.summary.mib_accepted + run.summary.mib_rejected)


def test_the_sector_pair_are_two_cells_with_two_identities_not_one_argmax():
    a = t.report_fields(t.parse_jsonl(_fixture("lte_sib1_decoded_sector_b.jsonl")))
    b = t.report_fields(t.parse_jsonl(_fixture("lte_sib1_decoded_sector_a.jsonl")))
    assert (a["pci"], a["cell_id"]) == (112, "0x0000202")
    assert (b["pci"], b["cell_id"]) == (111, "0x0000201")


def test_mib_only_fixture_has_attempts_but_no_sib1():
    run = t.parse_jsonl(_fixture("lte_sib1_mib_only.jsonl"))
    s = run.summary
    assert s.mib_confirmed and s.sib1_attempts > 0 and s.pdsch_crc_pass == 0 and not run.sib1s


def test_single_unconfirmed_mib_fixture_is_unverified():
    run = t.parse_jsonl(_fixture("lte_sib1_unverified_single_mib.jsonl"))
    assert run.summary.mib_accepted == 1 and not run.summary.mib_confirmed
    f = t.report_fields(run)
    assert f["confidence"] == "unverified" and f["pci"] is None


def test_wrong_bandwidth_hypothesis_is_all_rejections_and_output_is_bounded():
    name = "lte_sib1_rejected_prb_ne_file_rate.jsonl"
    run = t.parse_jsonl(_fixture(name))
    s = run.summary
    assert s.mib_accepted == 0 and s.mib_rejected > 500
    assert s.mib_rejected_by_code["prb_ne_file_rate"] == s.mib_rejected
    assert len(run.rejected_mibs) == 32 and s.mib_rejected_events_suppressed == s.mib_rejected - 32
    assert all(r.prb == 75 and r.violations == ("prb_ne_file_rate",) for r in run.rejected_mibs)
    assert len(_fixture(name)) < 20_000
    f = t.report_fields(run)
    assert f["confidence"] == "unverified" and f["pci"] is None
    assert f["extra"]["thin_decoder"]["rejected_mibs_suppressed"] == s.mib_rejected - 32
    assert len(f["extra"]["rejected_mibs"]) == 32
    assert {r["pci_hypothesis"] for r in f["extra"]["rejected_mibs"]} == {run.start.pci}
    assert "rejected_mibs" not in f["extra"]["thin_decoder"]


def test_unencodable_prb_false_pass_names_both_violations():
    run = t.parse_jsonl(_fixture("lte_sib1_rejected_unencodable.jsonl"))
    assert run.summary.mib_accepted == 0 and run.summary.exit_reason == "eof"
    r = run.rejected_mibs[0]
    assert r.prb == 150 and r.violations == ("dl_prb_not_mib_encodable", "prb_ne_file_rate")


def test_wrong_pci_false_pass_is_rejected_not_fatal():
    run = t.parse_jsonl(_fixture("lte_sib1_wrong_pci.jsonl"))
    assert run.summary.exit_reason == "eof" and run.summary.mib_accepted == 0
    assert run.summary.mib_rejected >= 1 and not run.sib1s
    assert t.report_fields(run)["confidence"] == "unverified"


def test_nothing_found_is_a_clean_unverified_result():
    run = t.parse_jsonl(_fixture("lte_sib1_nothing.jsonl"))
    assert run.summary.mib_crc_pass == 0 and run.summary.exit_reason == "eof"
    assert t.report_fields(run)["confidence"] == "unverified"


def test_multi_plmn_fixture():
    run = t.parse_jsonl(_fixture("lte_sib1_multiplmn.jsonl"))
    assert len(run.sib1s[0].plmns) == 3 and run.sib1s[0].plmns[2].mcc_present is False
    f = t.report_fields(run)
    assert f["confidence"] == "decoded" and f["plmn"] == Plmn("001", "07")
    assert [p["mnc"] for p in f["extra"]["plmn_list"]] == ["07", "05", "101"]


@pytest.mark.parametrize("name", [
    "lte_sib1_bad_truncated.jsonl", "lte_sib1_bad_schema.jsonl", "lte_sib1_bad_unknown_event.jsonl",
    "lte_sib1_bad_prb125_accepted.jsonl", "lte_sib1_bad_tac_out_of_range.jsonl",
])
def test_malformed_fixtures_are_rejected_loudly(name):
    with pytest.raises(t.Sib1ToolParseError):
        t.parse_jsonl(_fixture(name))


def test_every_fixture_is_covered_by_a_test():
    names = {p.name for p in _DATA.glob("lte_sib1_*.jsonl")}
    assert len(names) >= 15
    parsed = 0
    for n in sorted(names):
        if n.startswith("lte_sib1_bad_"):
            continue
        t.parse_jsonl(_fixture(n))
        parsed += 1
    assert parsed >= 10
