# SPDX-License-Identifier: AGPL-3.0-or-later
"""M32 (docs/ARCHITECTURE.md D77): NR conservative reduced-first search.

Unit tests need no IQ and no built binary: the native wrapper is replaced by a
scripted fake that honours `window_offset` / `window_limit` / `-S` semantics and
returns real tool text (tests/data/nr/) with chosen CSI evidence. The
corpus-backed gate test (G1/G5) is in
tests/private/test_nr_reduced_search_corpus.py."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from cellscan import cli
from cellscan.decoders.nr import native_windows as nw
from cellscan.decoders.nr import plugin as plug
from cellscan.decoders.nr import reduced_search as rs
from cellscan.decoders.nr.ssb_file_test_runner import SsbFileTestWindow
from cellscan.model import nr_constants as nc
from cellscan.survey import nr_confirm

DATA = Path(__file__).parent / "data" / "nr"
SYNTH = [json.loads(line) for line in (DATA / "nr_ssb_windows_file_synthetic_5windows.jsonl").read_text().splitlines()]
KO3 = [json.loads(line) for line in (DATA / "nr_ssb_windows_file_crc_ko_3windows.jsonl").read_text().splitlines()]
RATE = 15_360_000.0
WIN = 384_000
KO_TEXT = KO3[0]["text"]

pytestmark = pytest.mark.usefixtures("_thermal_safety_isolated")
OK_TEXT = SYNTH[0]["text"]
CENTRE = 2668.80e6


def ev(pci=201, snr=-9.0, nof_re=254):
    return {"csi_pci": pci, "csi_snr_dB": snr, "csi_nof_re": nof_re}


NO_MEASUREMENT = ev(pci=0, snr=0.0, nof_re=0)


def _data_file(tmp_path: Path, n_windows: int) -> Path:
    path = tmp_path / "x.cf32"
    with path.open("wb") as fh:
        fh.truncate(n_windows * WIN * 8)
    return path


class FakeNative:
    """Scripted `run_native_windowed`: `script` is a list of (text, evidence)."""

    def __init__(self, script):
        self.script = script
        self.calls: list[dict] = []

    def __call__(self, data_path, *, window_offset=0, window_limit=None, stop_on_first_decode=True, **kw):
        self.calls.append({"offset": window_offset, "limit": window_limit, "stop": stop_on_first_decode, **kw})
        end = len(self.script) if window_limit is None else window_offset + window_limit
        out = []
        for i in range(window_offset, min(end, len(self.script))):
            text, evidence = self.script[i]
            out.append(SsbFileTestWindow(i, i * WIN, WIN, text, evidence=evidence))
            if stop_on_first_decode and " crc=OK" in text:
                break
        return out


def _search(tmp_path, n_windows, **kw):
    kw.setdefault("duplex_candidates", ("tdd",))
    return plug.search_mib(
        _data_file(tmp_path, n_windows), sample_rate_hz=RATE, capture_centre_hz=CENTRE,
        ssb_freq_hz=CENTRE, ssb_scs_khz=kw.pop("scs", 30), window_duration_s=0.025, **kw,
    )


def _no_stock(monkeypatch, windows=None):
    stock_calls = []

    def stock(*a, **k):
        stock_calls.append(k)
        if windows is None:
            raise AssertionError("stock path used")
        return windows

    monkeypatch.setattr(plug, "run_ssb_file_test_windowed", stock)
    return stock_calls


def _script(n, *, evidence, crc_at=None):
    out = []
    for i in range(n):
        out.append((OK_TEXT if i == crc_at else KO_TEXT, evidence(i) if callable(evidence) else evidence))
    return out


# --- R1b planning over the (SCS, pattern, Lmax) key (pure; R1a retired by D81) ------------------------------------------------


@pytest.mark.parametrize(
    "scs,centre,expect_run,expect_rules",
    [
        # Below 2.3 GHz both flags give Lmax 4 -> R1b skips the second.
        (30, 1.8e9, ["tdd"], {"fdd": "R1b"}),
        (15, 1.8e9, ["tdd"], {"fdd": "R1b"}),
        # (2.3, 3.0] GHz: tdd Lmax 8, fdd Lmax 4 -> differ. 30 kHz: both run.
        (30, 2.659e9, ["tdd", "fdd"], {}),
        # 15 kHz in that window (D81): Case A ignores the duplex flag, so both labels are one
        # search -> R1b over the (SCS, pattern, Lmax) key, first label kept. (M32 expected R1a,
        # fdd only, because the tool then configured Case C for it.)
        (15, 2.659e9, ["tdd"], {"fdd": "R1b"}),
        # Above 3 GHz both flags give Lmax 8 -> R1b.
        (30, 3.5e9, ["tdd"], {"fdd": "R1b"}),
        (15, 3.5e9, ["tdd"], {"fdd": "R1b"}),
        # Exact boundaries: <= is short.
        (30, 2.3e9, ["tdd"], {"fdd": "R1b"}),
        (15, 3.0e9, ["tdd"], {"fdd": "R1b"}),       # M32: ["fdd"], {"tdd": "R1a"}
    ],
)
def test_plan_hypotheses(scs, centre, expect_run, expect_rules):
    run, skipped = rs.plan_hypotheses(scs, ("tdd", "fdd"), centre)
    assert run == expect_run
    assert {s.duplex: s.rule for s in skipped} == expect_rules
    for s in skipped:
        assert s.reason  # a reason is always recorded


def test_plan_single_hypothesis_is_untouched():
    assert rs.plan_hypotheses(15, ("tdd",), 2.659e9) == (["tdd"], [])
    assert rs.plan_hypotheses(30, ("fdd",), 2.659e9) == (["fdd"], [])


def test_plan_constants_are_the_cited_boundaries():
    assert (nc.SSB_CASE_C_FDD_SHORT_MAX_HZ, nc.SSB_CASE_C_TDD_SHORT_MAX_HZ, nc.SSB_CASE_A_SHORT_MAX_HZ) == (
        3_000_000_000, 2_300_000_000, 3_000_000_000)
    assert nc.ssb_case_c_lmax("tdd", 2.659e9) == 8 and nc.ssb_case_c_lmax("fdd", 2.659e9) == 4
    assert nc.ssb_case_a_lmax(2.659e9) == 4
    with pytest.raises(ValueError):
        nc.ssb_case_c_lmax("half", 1e9)


def test_plan_refuses_rather_than_guesses_when_lmax_is_unavailable(monkeypatch):
    """If a boundary were TODO(spec) (no citation), the rule that needs it is not
    applied: simulate by making the Lmax lookup unavailable for one duplex."""
    def refuse(*args):
        raise ValueError("TODO(spec): boundary not citable")

    monkeypatch.setattr(rs, "ss_block_lmax", refuse)
    with pytest.raises(ValueError):
        rs.plan_hypotheses(30, ("tdd", "fdd"), 1.8e9)
    # search_mib must not turn that into less search: see the next test.


def test_search_mib_skips_recorded_and_runs_only_kept_hypothesis(monkeypatch, tmp_path):
    fake = FakeNative(_script(20, evidence=ev(snr=-9.0)))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = plug.search_mib(
        _data_file(tmp_path, 20), sample_rate_hz=RATE, capture_centre_hz=1.8e9, ssb_freq_hz=1.8e9,
        ssb_scs_khz=30, window_duration_s=0.025, duplex_candidates=("tdd", "fdd"),
        native_windows=True, reduced_search=True,
    )
    assert r.duplex_tried == ("tdd",)
    assert [s["duplex"] for s in r.reduced["skipped"]] == ["fdd"]
    assert r.reduced["skipped"][0]["rule"] == "R1b" and "identical" in r.reduced["skipped"][0]["reason"]
    assert r.reduced["summary"]["hypotheses_skipped"] == 1


# --- evidence rule (pure) -------------------------------------------------------


def test_e1_modal_pci_recurrence():
    e = rs.evaluate_w0([ev(201, -9), ev(201, -9), ev(12, -9), ev(201, -9)])
    assert e.e1 and not e.e2 and e.extended_by == "E1" and e.modal_pci == 201 and e.modal_count == 3


def test_e1_two_of_four_extends_after_g4_change():
    assert rs.NR_REDUCED_PCI_RECURRENCE == 2
    e = rs.evaluate_w0([ev(201, -9), ev(201, -9), ev(12, -9), ev(13, -9)])
    assert e.e1 and not e.e2 and e.extended_by == "E1" and e.modal_count == 2


def test_e1_one_of_four_is_not_enough():
    e = rs.evaluate_w0([ev(201, -9), ev(11, -9), ev(12, -9), ev(13, -9)])
    assert not e.e1 and not e.e2 and not e.extend


def test_two_no_measurement_windows_are_not_a_recurring_pci_zero():
    e = rs.evaluate_w0([NO_MEASUREMENT, NO_MEASUREMENT, ev(12, -9), ev(13, -9)])
    assert not e.e1 and e.modal_count == 1 and e.n_measured == 2
    e = rs.evaluate_w0([NO_MEASUREMENT, NO_MEASUREMENT, ev(12, -9), ev(12, -9)])
    assert e.e1 and e.modal_pci == 12


def test_e2_snr_strictly_above_zero():
    e = rs.evaluate_w0([ev(1, -9), ev(2, 0.5), ev(3, -9), ev(4, -9)])
    assert e.e2 and not e.e1 and e.extended_by == "E2" and e.max_snr_db == 0.5


def test_snr_exactly_zero_with_a_measurement_is_not_evidence():
    e = rs.evaluate_w0([ev(1, 0.0), ev(2, -3.0), ev(3, -9), ev(4, -9)])
    assert not e.e2


def test_no_measurement_windows_count_for_neither_rule():
    # Four windows reporting pci 0 / snr 0.0 / nof_re 0 must not make PCI 0 "recur".
    e = rs.evaluate_w0([NO_MEASUREMENT] * 4)
    assert not e.e1 and not e.e2 and e.n_measured == 0 and e.modal_pci is None and e.max_snr_db is None
    # ... and they do not dilute or inflate a real measurement either.
    e = rs.evaluate_w0([NO_MEASUREMENT, ev(201, -9), ev(201, -9), ev(201, -9)])
    assert e.e1 and e.n_measured == 3


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"csi_pci": 5, "csi_snr_dB": -9.0},                         # nof_re missing
        {"csi_pci": 5, "csi_snr_dB": -9.0, "csi_nof_re": "254"},     # wrong type
        {"csi_pci": 5, "csi_snr_dB": -9.0, "csi_nof_re": -1},
        {"csi_pci": None, "csi_snr_dB": -9.0, "csi_nof_re": 254},
        {"csi_pci": 5000, "csi_snr_dB": -9.0, "csi_nof_re": 254},    # outside 0..1007
        {"csi_pci": 5, "csi_snr_dB": None, "csi_nof_re": 254},       # non-finite -> null
        {"csi_pci": 5, "csi_snr_dB": float("nan"), "csi_nof_re": 254},
        {"csi_pci": 5, "csi_snr_dB": "x", "csi_nof_re": 254},
    ],
)
def test_unreadable_evidence_raises(bad):
    with pytest.raises(rs.EvidenceUnavailable):
        rs.evaluate_w0([ev(), ev(), ev(), bad])


def test_fewer_than_w0_windows_raises():
    with pytest.raises(rs.EvidenceUnavailable, match="fewer than W0"):
        rs.evaluate_w0([ev(), ev(), ev()])


# --- search_mib behaviour --------------------------------------------------------


def test_switch_off_is_identical_call_shape_and_record(monkeypatch, tmp_path):
    fake = FakeNative(_script(20, evidence=ev(), crc_at=None))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 20, native_windows=True)
    assert r.reduced is None and r.n_windows_run == 20
    assert len(fake.calls) == 1 and "window_limit" not in fake.calls[0] and "window_offset" not in fake.calls[0]


def test_crc_inside_w0_stops_there(monkeypatch, tmp_path):
    fake = FakeNative(_script(20, evidence=ev(snr=-9), crc_at=2))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 20, native_windows=True, reduced_search=True)
    assert r.cell_found and r.window_index == 2 and r.n_windows_run == 3
    h = r.reduced["hypotheses"][0]
    assert h["outcome"] == "crc_in_w0" and h["evidence"] is None and h["windows_run"] == 3
    assert len(fake.calls) == 1 and fake.calls[0]["limit"] == rs.NR_REDUCED_W0


def test_extended_by_e1_runs_the_rest_and_finds_a_late_crc(monkeypatch, tmp_path):
    fake = FakeNative(_script(20, evidence=ev(201, -9), crc_at=7))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 20, native_windows=True, reduced_search=True)
    assert r.cell_found and r.window_index == 7 and r.n_windows_run == 8
    h = r.reduced["hypotheses"][0]
    assert h["outcome"] == "extended" and h["extended_by"] == "E1" and h["evidence"]["modal_count"] == 4
    assert [(c["offset"], c["limit"]) for c in fake.calls] == [(0, 4), (4, None)]


def test_extended_by_e2(monkeypatch, tmp_path):
    script = _script(20, evidence=lambda i: ev(100 + i, -9.0 if i != 1 else 3.2), crc_at=9)
    fake = FakeNative(script)
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 20, native_windows=True, reduced_search=True)
    h = r.reduced["hypotheses"][0]
    assert r.cell_found and r.window_index == 9
    assert h["extended_by"] == "E2" and h["evidence"]["e1"] is False and h["evidence"]["e2"] is True


def test_zero_snr_no_measurement_does_not_extend(monkeypatch, tmp_path):
    fake = FakeNative(_script(20, evidence=NO_MEASUREMENT, crc_at=9))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 20, native_windows=True, reduced_search=True)
    assert not r.cell_found and r.n_windows_run == 4
    assert r.reduced["hypotheses"][0]["outcome"] == "stopped"


def test_stop_when_no_evidence(monkeypatch, tmp_path):
    fake = FakeNative(_script(20, evidence=lambda i: ev(10 + i, -12.0), crc_at=15))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 20, native_windows=True, reduced_search=True)
    assert not r.cell_found and r.n_windows_run == 4 and len(fake.calls) == 1
    assert r.reduced["summary"]["stopped"] == 1 and r.reduced["hypotheses"][0]["extended_by"] is None


def test_capture_of_exactly_w0_windows_is_complete_not_a_fallback(monkeypatch, tmp_path):
    fake = FakeNative(_script(4, evidence=ev(201, -9)))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 4, native_windows=True, reduced_search=True)
    assert r.reduced["hypotheses"][0]["outcome"] == "w0_covers_capture" and len(fake.calls) == 1


def test_collect_all_continues_after_crc_in_w0(monkeypatch, tmp_path):
    fake = FakeNative(_script(10, evidence=ev(), crc_at=1))
    # make a second CRC window later so collect_all has something to collect
    fake.script[6] = (OK_TEXT, ev())
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    r = _search(tmp_path, 10, native_windows=True, reduced_search=True, collect_all=True)
    assert [d.window_index for d in r.decodes] == [1, 6]
    h = r.reduced["hypotheses"][0]
    assert h["outcome"] == "extended" and h["extended_by"] == "crc_in_w0"
    assert all(c["stop"] is False for c in fake.calls)


# --- every fallback-to-full reason -------------------------------------------------


def _fallback_run(monkeypatch, tmp_path, fake, *, n=20, stock=None, caplog=None, **kw):
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    stock_calls = _no_stock(monkeypatch, windows=stock)
    with caplog.at_level(logging.WARNING):
        r = _search(tmp_path, n, native_windows=True, reduced_search=True, **kw)
    return r, stock_calls


def test_fallback_native_error_runs_full_via_stock_and_records(monkeypatch, tmp_path, caplog):
    def fail(*a, **k):
        raise nw.NativeWindowsError("native tool exited 4")

    stock = [SsbFileTestWindow(i, i * WIN, WIN, KO_TEXT) for i in range(20)]
    r, stock_calls = _fallback_run(monkeypatch, tmp_path, fail, stock=stock, caplog=caplog)
    h = r.reduced["hypotheses"][0]
    assert h["outcome"] == "full_fallback" and h["fallback_reason"].startswith("native_error")
    assert r.n_windows_run == 20 and len(stock_calls) == 1          # the FULL search ran
    assert r.native["hypotheses_stock_fallback"] == 1
    assert "cannot be evaluated" in caplog.text and "full search" in caplog.text


@pytest.mark.parametrize("bad", [None, {"csi_pci": 201}, {"csi_pci": 201, "csi_snr_dB": None, "csi_nof_re": 254}])
def test_fallback_missing_or_malformed_evidence_runs_the_full_native_search(monkeypatch, tmp_path, caplog, bad):
    fake = FakeNative(_script(20, evidence=bad, crc_at=12))
    r, _ = _fallback_run(monkeypatch, tmp_path, fake, caplog=caplog)
    h = r.reduced["hypotheses"][0]
    assert h["outcome"] == "full_fallback" and h["fallback_reason"].startswith("evidence_unavailable")
    assert r.cell_found and r.window_index == 12                      # today's search found it
    assert "evidence_unavailable" in caplog.text
    # first call was the W0 attempt, second the full (unlimited) run
    assert fake.calls[0]["limit"] == 4 and fake.calls[1]["limit"] is None and fake.calls[1]["offset"] == 0


def test_fallback_fewer_than_w0_windows(monkeypatch, tmp_path, caplog):
    fake = FakeNative(_script(3, evidence=ev()))
    r, _ = _fallback_run(monkeypatch, tmp_path, fake, n=3, caplog=caplog)
    h = r.reduced["hypotheses"][0]
    assert h["outcome"] == "full_fallback" and h["fallback_reason"].startswith("fewer_windows_than_w0")
    assert r.n_windows_run == 3


def test_fallback_error_on_continuation(monkeypatch, tmp_path, caplog):
    inner = FakeNative(_script(20, evidence=ev(201, -9), crc_at=9))

    def flaky(*a, window_offset=0, **k):
        if window_offset:
            raise nw.NativeWindowsError("died at continuation")
        return inner(*a, window_offset=window_offset, **k)

    stock = [SsbFileTestWindow(i, i * WIN, WIN, OK_TEXT if i == 9 else KO_TEXT) for i in range(20)]
    r, stock_calls = _fallback_run(monkeypatch, tmp_path, flaky, stock=stock, caplog=caplog)
    h = r.reduced["hypotheses"][0]
    assert h["fallback_reason"].startswith("native_error_on_continuation")
    # the full search re-ran from scratch through the existing native chain (offset 0, no limit)
    assert r.window_index == 9 and r.native["hypotheses_native"] == 1 and not stock_calls
    assert [(c["offset"], c["limit"]) for c in inner.calls] == [(0, 4), (0, None)]


def test_fallback_native_not_enabled_runs_stock_full_and_records(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(plug, "run_native_windowed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("native used")))
    stock = [SsbFileTestWindow(i, i * WIN, WIN, KO_TEXT) for i in range(20)]
    stock_calls = _no_stock(monkeypatch, windows=stock)
    with caplog.at_level(logging.WARNING):
        r = _search(tmp_path, 20, native_windows=False, reduced_search=True)
    h = r.reduced["hypotheses"][0]
    assert h["outcome"] == "full_fallback" and h["fallback_reason"] == "native_windows_not_enabled"
    assert r.n_windows_run == 20 and len(stock_calls) == 1 and r.native is None
    assert "without the native tool" in caplog.text


# --- recording keys only when ON -----------------------------------------------------


def test_recording_keys_present_only_when_on(monkeypatch, tmp_path):
    fake = FakeNative(_script(20, evidence=ev(201, -9), crc_at=7))
    monkeypatch.setattr(plug, "run_native_windowed", fake)
    _no_stock(monkeypatch)
    seen = {}
    real = plug.search_mib

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(nr_confirm, "search_mib", spy)
    common = dict(sample_rate_hz=RATE, capture_centre_hz=CENTRE, ssb_freq_hz=CENTRE, ssb_scs_khz=30,
                  window_duration_s=0.025, duplex_candidates=("tdd",), native_windows=True)
    f = _data_file(tmp_path, 20)
    off = nr_confirm.confirm(f, **common)
    assert "reduced_search" not in seen and "reduced_search" not in off.as_record()
    on = nr_confirm.confirm(f, reduced_search=True, **common)
    rec = on.as_record()
    assert seen["reduced_search"] is True and rec["reduced_search"]["summary"]["extended"] == 1
    assert on.cell_found and off.cell_found and on.mib == off.mib      # same MIB with the switch on
    assert set(rec["reduced_search"]) == {"requested", "w0", "hypotheses", "skipped", "summary"}


def test_plugin_option_default_off_and_threads_through_search(monkeypatch, tmp_path):
    assert plug.NrPlugin().reduced_search is False and plug.NrPlugin(reduced_search=True).reduced_search is True
    seen = []

    def fake_search(*a, **k):
        seen.append(k)
        return plug.MibSearchResult(attempted=True, cell_found=False, reduced={"requested": True} if k.get("reduced_search") else None)

    monkeypatch.setattr(plug, "search_mib", fake_search)
    import types
    cap = types.SimpleNamespace(
        data_path=tmp_path / "x", meta_path=tmp_path / "x.meta", actual_centre_hz=CENTRE, actual_rate_hz=RATE)
    monkeypatch.setattr(plug, "read_capture_datetime_utc", lambda p: "2026-10-05T00:00:00Z")
    monkeypatch.setattr(plug, "read_rssi_dbm", lambda p: None)
    off_reports, off_searches = plug.NrPlugin()._search(cap, (30,), ("tdd",))
    on_reports, on_searches = plug.NrPlugin(reduced_search=True)._search(cap, (30,), ("tdd",))
    assert "reduced_search" not in seen[0] and seen[1]["reduced_search"] is True
    assert "reduced_search" not in off_searches[0] and on_searches[0]["reduced_search"] == {"requested": True}


def test_register_plugin_forwards_reduced_option():
    from cellscan.decoders import nr
    from cellscan.decoders.registry import get

    nr.register_plugin(native_windows=True, reduced_search=True)
    assert get("nr").reduced_search is True
    nr.register_plugin()
    assert get("nr").reduced_search is False


def test_reports_carry_reduced_mapping_only_when_present():
    win = plug.MibWindowDecode  # noqa: F841 -- shape only
    from cellscan.decoders.nr.parsers import parse_ssb_file_test

    run = parse_ssb_file_test(OK_TEXT)
    wd = plug.MibWindowDecode(pci=run.search.pci, scs_khz=30, mib=run.mib, search=run.search, window_index=0, duplex="tdd")
    base = dict(schema_version=plug.SCHEMA_VERSION, technology="nr", timestamp_utc="2026-10-05T00:00:00Z",
                centre_freq_hz=CENTRE, bandwidth_hz=None, arfcn=None, band=None, cell_id=None, plmn=None,
                tac_lac=None, rssi_dbm=None, rsrp_dbm=None, rsrq_db=None, snr_db=None, decoder="x", source="s")
    for reduced, present in ((None, False), ({"requested": True}, True)):
        res = plug.MibSearchResult(attempted=True, cell_found=True, mib=run.mib, search=run.search,
                                   duplex_decoded="tdd", duplex_tried=("tdd",), decodes=(wd,), reduced=reduced)
        (report,) = plug.reports_from_decodes([(30, res)], base_kwargs=base, rssi_dbm=None)
        assert ("reduced_search" in report.extra) is present


# --- native wrapper: window selection -------------------------------------------------


def test_native_wrapper_window_offset_and_limit(monkeypatch, tmp_path):
    import subprocess

    b = tmp_path / "nr_ssb_windows_file"
    b.write_text("#!/bin/sh\n")
    seen = []

    def fake(command, **kw):
        seen.append(command)
        n = int(command[command.index("-c") + 1])
        first = int(command[command.index("-o") + 1]) // WIN
        lines = []
        for i in range(n):
            rec = dict(KO3[0], window=i, start_sample=(first + i) * WIN, nof_samples=WIN)
            lines.append(json.dumps(rec))
        return subprocess.CompletedProcess(command, 0, "\n".join(lines) + "\n", "")

    monkeypatch.setattr(nw.subprocess, "run", fake)
    data = _data_file(tmp_path, 10)
    kw = dict(sample_rate_hz=RATE, centre_freq_hz=CENTRE, ssb_freq_hz=CENTRE, window_duration_s=0.025, binary=b)
    first = nw.run_native_windowed(data, window_limit=4, **kw)
    rest = nw.run_native_windowed(data, window_offset=4, **kw)
    assert [w.index for w in first] == [0, 1, 2, 3] and [w.index for w in rest] == [4, 5, 6, 7, 8, 9]
    assert seen[0][seen[0].index("-c") + 1] == "4" and seen[1][seen[1].index("-o") + 1] == str(4 * WIN)
    assert first[0].evidence["csi_nof_re"] == 254 and set(first[0].evidence) == set(nw.EVIDENCE_FIELDS)
    assert nw.native_window_count(data, sample_rate_hz=RATE, window_duration_s=0.025) == 10
    with pytest.raises(ValueError):
        nw.run_native_windowed(data, window_limit=0, **kw)


# --- flag threading --------------------------------------------------------------------


def test_cli_flag_defaults_off_and_parses():
    p = cli.build_parser()
    assert p.parse_args(["survey"]).nr_reduced_search is False
    assert p.parse_args(["survey", "--nr-reduced-search"]).nr_reduced_search is True
    assert p.parse_args(["survey", "--no-nr-reduced-search"]).nr_reduced_search is False


def test_dispatch_tool_flag_builds_nr_options(monkeypatch, tmp_path):
    import tools.survey_dispatch_capture as dc

    def captured_for(extra):
        captured: dict = {}

        def fake_register_all(*args):
            captured["args"] = args
            raise RuntimeError("stop-after-register")

        monkeypatch.setattr(dc, "_register_all", fake_register_all)
        argv = ["--scores", str(tmp_path / "s.jsonl"), "--masks-dir", str(tmp_path),
                "--session-dir", str(tmp_path), "--sweep-id", "REDUCED_TEST", *extra]
        with pytest.raises(RuntimeError, match="stop-after-register"):
            dc.main(argv)
        return captured["args"]

    assert captured_for([])[1] == {"native_windows": True}                       # default OFF: unchanged
    assert captured_for(["--no-nr-reduced-search"])[1] == {"native_windows": True}
    assert captured_for(["--nr-reduced-search"])[1] == {"native_windows": True, "reduced_search": True}
    assert captured_for(["--no-nr-native-windows", "--nr-reduced-search"])[1] == {"reduced_search": True}


def test_classify_one_threads_flag_to_classify_capture(monkeypatch):
    import tools.survey_classify as sc

    seen = []
    monkeypatch.setattr(sc, "classify_capture", lambda *a, **k: seen.append((a, k)) or ([], {}))
    sc._classify_one({}, [], (), None)
    sc._classify_one({}, [], (), None, nr_native_windows=True)
    sc._classify_one({}, [], (), None, nr_native_windows=True, nr_reduced_search=True)
    assert seen[0][1] == {}
    assert seen[1][1] == {"nr_native_windows": True}
    assert seen[2][1] == {"nr_native_windows": True, "nr_reduced_search": True}


def test_classify_capture_passes_reduced_flag_to_confirm_only_when_on():
    import inspect
    import tools.survey_classify as sc

    assert inspect.signature(sc.classify_capture).parameters["nr_reduced_search"].default is False
    assert inspect.signature(sc.run_incremental).parameters["nr_reduced_search"].default is False
    assert inspect.signature(nr_confirm.confirm).parameters["reduced_search"].default is False
    assert inspect.signature(plug.search_mib).parameters["reduced_search"].default is False


@pytest.mark.parametrize(
    "flags,on", [([], False), (["--nr-reduced-search"], True), (["--no-nr-reduced-search"], False)]
)
def test_survey_forwards_reduced_flag_to_stage_c_and_stage_e(
    tmp_path, monkeypatch, flags, on, _lte_helper_stand_in
):
    from tests.test_cli import _patch_through_stage_c
    import tools.survey_classify as classify_tool
    import tools.survey_dispatch_capture as dispatch_capture_tool

    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    incremental_kwargs: list[dict] = []

    def fake_run_incremental(session_dir, masks_dir, output, **kwargs):
        incremental_kwargs.append(kwargs)
        return 0, {}

    monkeypatch.setattr(classify_tool, "run_incremental", fake_run_incremental)
    dispatch_argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        dispatch_argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)
    args = cli.build_parser().parse_args(
        ["survey", "--sweep-id", "REDUCED_FLAG_TEST", "--allow-hot-start", "--allow-low-disk", *flags])
    cli._run_survey(args)

    assert dispatch_argvs, "dispatch never ran"
    assert ("--nr-reduced-search" in dispatch_argvs[0]) is on
    assert ("--no-nr-reduced-search" in dispatch_argvs[0]) is (not on)
    assert incremental_kwargs and (incremental_kwargs[0].get("nr_reduced_search") is True) is on
