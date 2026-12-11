# SPDX-License-Identifier: AGPL-3.0-or-later
"""M27: per-PSC identity-extraction stage outcomes in `CellReport.extra`.

`_extract_identity(..., trace=)` is write-only diagnostics: these tests pin
(a) the stage a failure is attributed to for each place the chain can stop,
and (b) that the return value is identical with and without a trace. The DSP
stages (timing, P-CCPCH, BCH) are monkeypatched exactly as
tests/test_wcdma_plugin.py does; `TtiDecode`, `SibOccurrence`,
`SibSchedule` and `IdentityReport` are the real dataclasses so the trace reads
the same attributes it reads in production.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import cellscan.decoders.wcdma.plugin as P
from cellscan.decoders.wcdma import sib_collect
from cellscan.decoders.wcdma.sib_collect import IdentityReport, SibOccurrence, TtiDecode
from cellscan.decoders.wcdma.sib_schedule import SibSchedule
from tests.test_wcdma_plugin import _capture_result, _ssch_cell, _stub_stage_a

FS = 7_680_000.0
SPS = 2


def _schedule(sib_type: str) -> SibSchedule:
    return SibSchedule(
        scheduling_tag="t", sib_type=sib_type, value_tag=None,
        seg_count=1, sib_rep=64, sib_pos=0, sib_off=(),
    )


def _occ(complete: bool, error: str | None = None) -> SibOccurrence:
    return SibOccurrence(
        sib_type=sib_collect.SIB1_TYPE, cycle=0, expected_sfns=(0,), found_sfns=(0,),
        missing_sfns=(), payload=b"x" if complete else None, error=error,
    )


def _patch_chain(monkeypatch, *, n_starts=1, pccpch_error=None, decodes=None, identity=None):
    monkeypatch.setattr(P.timing, "estimate_frame_timing", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(
        P.timing, "frame_starts",
        lambda track, n=None: np.arange(n_starts, dtype=np.int64),
    )
    monkeypatch.setattr(P.timing, "to_chips_tracked", lambda *a, **k: np.zeros(8, dtype=np.complex64))

    def extract(*a, **k):
        if pccpch_error:
            raise ValueError(pccpch_error)
        return SimpleNamespace(frames_soft=np.zeros((4, 540)))

    monkeypatch.setattr(P.pccpch, "extract_from_chips", extract)
    monkeypatch.setattr(
        P.sib_collect, "tti_decodes",
        lambda soft, h: (decodes or {}).get(h, []),
    )
    if identity is not None:
        monkeypatch.setattr(P.sib_collect, "identity_from_decodes", lambda d: identity)


def _run(samples_len=10_000_000, n_frames=3, with_trace=True):
    samples = np.zeros(samples_len, dtype=np.complex64)
    trace: dict = {}
    result = P._extract_identity(
        samples, SPS, FS, 0.0, 0, 0, 139, n_frames, **({"trace": trace} if with_trace else {})
    )
    return result, trace


def test_no_frames_available_is_attributed_to_timing_track(monkeypatch):
    result, trace = _run(n_frames=0)
    assert result is None
    assert trace["failed_stage"] == "timing_track"
    assert trace["failure_reason"] == "no_frames_available"
    assert trace["outcome"] == "timing_track_failed"
    assert trace["last_stage"] == "synchronisation"


def test_no_usable_frame_starts_is_attributed_to_timing_track(monkeypatch):
    _patch_chain(monkeypatch, n_starts=0)
    result, trace = _run()
    assert result is None
    assert (trace["failed_stage"], trace["failure_reason"]) == ("timing_track", "no_usable_frame_starts")
    assert trace["n_frames_tracked"] == 0


def test_pccpch_window_unusable_is_attributed_to_pccpch(monkeypatch):
    _patch_chain(monkeypatch, pccpch_error="window too short")
    result, trace = _run()
    assert result is None
    assert trace["failed_stage"] == "pccpch"
    assert trace["failure_reason"] == "ValueError: window too short"
    assert trace["last_stage"] == "timing_track"


def test_no_crc_pass_in_either_pairing_is_bch_crc_failure(monkeypatch):
    bad = [TtiDecode(0, False), TtiDecode(1, False)]
    _patch_chain(monkeypatch, decodes={0: bad, 1: bad})
    result, trace = _run()
    assert result is None
    assert (trace["failed_stage"], trace["failure_reason"]) == ("bch_crc", "no_crc_pass_in_either_tti_pairing")
    assert trace["selected_tti_hypothesis"] is None
    assert trace["tti_pairings"] == {
        "0": {"n_ttis": 2, "n_crc_pass": 0}, "1": {"n_ttis": 2, "n_crc_pass": 0},
    }
    assert trace["last_stage"] == "pccpch"


def test_crc_pass_in_both_pairings_is_ambiguous_bch_crc_failure(monkeypatch):
    ok = [TtiDecode(0, True)]
    _patch_chain(monkeypatch, decodes={0: ok, 1: ok})
    result, trace = _run()
    assert result is None
    assert trace["failure_reason"] == "crc_pass_in_both_tti_pairings"


@pytest.mark.parametrize(
    "decodes, schedules, sib1, sib3, plmn, lac, ci, failed, reason",
    [
        # CRC passes but no MIB in any TTI
        ([TtiDecode(0, True, sfn_prime=0)], [], [], [], None, None, None, "mib", "no_mib_decoded_in_window"),
        # MIB present, no sfn-Prime on any CRC-passing TTI
        ([TtiDecode(0, True, mib={"m": 1})], [], [], [], None, None, None,
         "sfn_alignment", "no_sfn_prime_on_any_crc_passing_tti"),
        # SIB1 not scheduled
        ([TtiDecode(0, True, sfn_prime=0, mib={"m": 1})], [_schedule(sib_collect.SIB3_TYPE)], [], [], ("001", "05"),
         None, None, "sib1", "sib1_not_scheduled_in_mib"),
        # SIB1 scheduled, never reassembled
        ([TtiDecode(0, True, sfn_prime=0, mib={"m": 1})], [_schedule(sib_collect.SIB1_TYPE)],
         [_occ(False, "1 of 2 segments missing")], [], ("001", "05"), None, None, "sib1", "no_lac_from_any_sib1_cycle"),
        # SIB3 not scheduled
        ([TtiDecode(0, True, sfn_prime=0, mib={"m": 1})], [_schedule(sib_collect.SIB1_TYPE)],
         [_occ(True)], [], ("001", "05"), 258, None, "sib3", "sib3_not_scheduled_in_mib"),
        # SIB3 scheduled, no cell identity
        ([TtiDecode(0, True, sfn_prime=0, mib={"m": 1})],
         [_schedule(sib_collect.SIB1_TYPE), _schedule(sib_collect.SIB3_TYPE)],
         [_occ(True)], [_occ(False, "no segment of this SIB type at any scheduled position")],
         ("001", "05"), 258, None, "sib3", "no_cell_identity_from_any_sib3_cycle"),
        # everything but the PLMN
        ([TtiDecode(0, True, sfn_prime=0, mib={"m": 1})],
         [_schedule(sib_collect.SIB1_TYPE), _schedule(sib_collect.SIB3_TYPE)],
         [_occ(True)], [_occ(True)], None, 258, 0x0000102, "mib", "no_unique_plmn_in_mib"),
    ],
)
def test_identity_failure_stages(monkeypatch, decodes, schedules, sib1, sib3, plmn, lac, ci, failed, reason):
    report = IdentityReport(plmn=plmn, lac=lac, cell_identity=ci, schedules=schedules, sib1=sib1, sib3=sib3)
    _patch_chain(monkeypatch, decodes={0: decodes}, identity=report)
    result, trace = _run()
    assert result is report
    assert trace["failed_stage"] == failed
    assert trace["failure_reason"] == reason
    assert trace["outcome"] == f"{failed}_failed"
    assert trace["selected_tti_hypothesis"] == 0


def test_complete_identity_is_recorded(monkeypatch):
    report = IdentityReport(
        plmn=("001", "05"), lac=258, cell_identity=0x0000102,
        schedules=[_schedule(sib_collect.SIB1_TYPE), _schedule(sib_collect.SIB3_TYPE)],
        sib1=[_occ(True)], sib3=[_occ(True), _occ(False, "x")],
    )
    _patch_chain(monkeypatch, decodes={0: [TtiDecode(0, True, sfn_prime=0, mib={"m": 1})]}, identity=report)
    result, trace = _run()
    assert result is report
    assert trace["outcome"] == "identity_complete"
    assert trace["last_stage"] == "identity"
    assert "failed_stage" not in trace
    assert (trace["sib1_cycles"], trace["sib1_cycles_reassembled"]) == (1, 1)
    assert (trace["sib3_cycles"], trace["sib3_cycles_reassembled"]) == (2, 1)
    assert trace["sib3_cycle_errors"] == ["x"]
    assert trace["n_mib_decoded"] == 1 and trace["lac_read"] and trace["cell_identity_read"]


def test_return_value_identical_with_and_without_trace(monkeypatch):
    report = IdentityReport(plmn=("001", "05"), lac=1, cell_identity=2)
    _patch_chain(monkeypatch, decodes={0: [TtiDecode(0, True)]}, identity=report)
    with_trace, _ = _run(with_trace=True)
    without, empty = _run(with_trace=False)
    assert with_trace is without is report
    assert empty == {}


def test_trace_helper_failure_is_recorded_not_raised(monkeypatch):
    # duck-typed stand-ins without TtiDecode's attributes must not break a decode
    _patch_chain(monkeypatch, decodes={0: [SimpleNamespace(crc_ok=True)]}, identity=IdentityReport())
    monkeypatch.setattr(P, "_trace_identity", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    result, trace = _run()
    assert isinstance(result, IdentityReport)
    assert trace["trace_error"] == "RuntimeError: boom"


def test_decode_puts_stage_trace_in_existing_extra(tmp_path, monkeypatch):
    capture = _capture_result(tmp_path)
    samples = np.zeros(200_000, dtype=np.complex64)
    monkeypatch.setattr(P, "load_samples", lambda meta_path, n: (samples, FS))
    _stub_stage_a(monkeypatch)
    monkeypatch.setattr(P.ssch, "psc_arrivals", lambda profile, sps: [1088])
    monkeypatch.setattr(P, "usable_slots", lambda n, o, sps: 300)
    monkeypatch.setattr(
        P.ssch, "detect_cells",
        lambda samples, sps, fs, cfo, off, n: ([_ssch_cell(17, 10, n)], None, np.zeros((n, 16))),
    )
    monkeypatch.setattr(
        P.cpich, "analyse",
        lambda *a, **k: (SimpleNamespace(cells=(P.cpich.CpichCell(139, 17, 13.1, 9.0),), sample_phase=1), np.zeros(512)),
    )
    bad = [TtiDecode(0, False)]
    _patch_chain(monkeypatch, decodes={0: bad, 1: bad})

    report = P.WcdmaPlugin().decode(capture)[0]

    assert report.confidence == "partial" and report.plmn is None and report.pci == 139
    stages = report.extra["identity_stages"]
    assert stages["failed_stage"] == "bch_crc"
    assert stages["outcome"] == "bch_crc_failed"
    assert "identity_notes" not in report.extra  # unchanged: only set when an identity object exists
