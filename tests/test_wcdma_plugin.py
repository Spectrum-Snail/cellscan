# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/wcdma/plugin.py -- M12 Stage C2.

No hardware, and no re-derivation of Stage A/B/C's own detector maths (that
is `tests/test_wcdma_spike.py`, `tests/test_wcdma_ssch.py` and
`tests/test_wcdma_cpich.py`'s job, against synthetic signal and the live
fixtures already committed). What's under test here is the *wiring*:
`decode()` turning Stage A/B/C's outputs into the `CellReport` list
docs/WCDMA_DECODER.md §6 specifies -- one report per cell, all sharing one
`source`, with `extra.identifier_kind`/`code_group`/`psc_margin_db`/
`n_slots_confirmed`/`cfo_hz`/`frame_start_source` populated correctly, and a
single `unverified` report (not an empty list) when nothing is found.

Stage A (`tools.wcdma_spike.analyse`), Stage B (`ssch.psc_arrivals`,
`ssch.detect_cells`) and Stage C (`cpich.analyse`, `cpich.search_frame_phase`)
are monkeypatched with the shapes their real return types have -- mirroring
`tests/test_gsm_plugin.py`'s monkeypatching of `run_grgsm_decode` at the
plugin's own subprocess boundary.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import cellscan.decoders.wcdma.plugin as plugin_module
from cellscan.capture.base import CaptureResult
from cellscan.decoders.wcdma.cpich import CpichCell
from cellscan.decoders.wcdma.plugin import WcdmaPlugin


def _capture_result(tmp_path: Path, *, centre_hz: float = 947_400_000.0, with_rssi: bool = True) -> CaptureResult:
    data_path = tmp_path / "cellscan_wcdma_947400000_20260823T000000Z.sigmf-data"
    meta_path = data_path.with_suffix(".sigmf-meta")
    meta: dict = {
        "captures": [{"core:datetime": "2026-08-23T00:00:00Z", "core:frequency": centre_hz}],
    }
    if with_rssi:
        meta["global"] = {"ota:reference_level_readback_dbm": -22.0}
        meta["annotations"] = [{"ota:rms_dbfs": -41.2}]
    meta_path.write_text(json.dumps(meta))
    data_path.write_bytes(b"")
    return CaptureResult(
        data_path=data_path,
        meta_path=meta_path,
        requested_rate_hz=7_680_000.0,
        actual_rate_hz=7_680_000.0,
        rate_verified=True,
        decimation="1 / 8",
        actual_centre_hz=centre_hz,
        sample_count=23_040_000,
        quality_passed=True,
        dropped_sample_count=0,
        stream_unstable=False,
        reference_level_readback_dbm=0.0,
        reference_level_verified=True,
    )


def _stub_load_samples(monkeypatch, fs: float = 7_680_000.0) -> None:
    # decode() never inspects sample content directly -- every downstream
    # call is monkeypatched too -- only that `samples`/`fs` are threaded
    # through, so a short stub array is enough.
    samples = np.zeros(4096, dtype=np.complex64)
    monkeypatch.setattr(
        plugin_module, "load_samples", lambda meta_path, n_frames: (samples, fs)
    )


def _stub_stage_a(monkeypatch, *, cfo_hz: float = 1234.0, detected: bool = True) -> None:
    stage_a = SimpleNamespace(best_cfo_hz=cfo_hz, detected=detected)
    monkeypatch.setattr(
        plugin_module, "stage_a_analyse", lambda samples, fs: (stage_a, np.zeros(600))
    )


def _ssch_cell(code_group: int, frame_start_slot_index: int, n_slots: int) -> SimpleNamespace:
    return SimpleNamespace(
        code_group=code_group,
        frame_start_slot_index=frame_start_slot_index,
        n_slots=n_slots,
    )


def test_required_sample_rate_is_fixed_regardless_of_bandwidth_argument():
    plugin = WcdmaPlugin()
    assert plugin.required_sample_rate(5_000_000.0) == 7_680_000.0
    assert plugin.required_sample_rate(20_000_000.0) == 7_680_000.0


def test_two_cells_at_two_arrivals_yield_two_stage_b_reports(tmp_path, monkeypatch):
    """Mirrors docs/WCDMA_DECODER.md §5.4: two PSC
    arrivals, one cell at each, both resolved through Stage B."""
    capture = _capture_result(tmp_path)
    _stub_load_samples(monkeypatch)
    _stub_stage_a(monkeypatch)

    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: [1088, 1601])
    monkeypatch.setattr(
        plugin_module, "usable_slots", lambda n_samples, offset, sps: 300
    )

    def fake_detect_cells(samples, sps, fs, cfo_hz, offset, n_slots):
        group = 12 if offset == 1088 else 2
        cell = _ssch_cell(code_group=group, frame_start_slot_index=10, n_slots=n_slots)
        return [cell], None, np.zeros((n_slots, 16))

    monkeypatch.setattr(plugin_module.ssch, "detect_cells", fake_detect_cells)

    def fake_cpich_analyse(samples, sps, fs, cfo_hz, frame_start, n_frames, stage_b_code_groups=()):
        code = 101 if 12 in stage_b_code_groups else 18
        cell = CpichCell(primary_scrambling_code=code, code_group=code // 8, margin_db=13.1, power=9.0)
        return SimpleNamespace(cells=(cell,), sample_phase=0), np.zeros(512)

    monkeypatch.setattr(plugin_module.cpich, "analyse", fake_cpich_analyse)
    monkeypatch.setattr(
        plugin_module.cpich,
        "search_frame_phase",
        lambda *a, **k: pytest.fail("should not run -- every arrival had a Stage B cell"),
    )

    reports = WcdmaPlugin().decode(capture)

    assert len(reports) == 2
    codes = sorted(r.pci for r in reports)
    assert codes == [18, 101]
    for report in reports:
        assert report.schema_version == "1.0"
        assert report.technology == "wcdma"
        assert report.confidence == "partial"
        assert report.bandwidth_hz == 5_000_000.0
        assert report.plmn is None
        assert report.cell_id is None
        assert report.tac_lac is None
        assert report.rsrp_dbm is None
        assert report.rsrq_db is None
        assert report.snr_db is None
        assert report.rssi_dbm == pytest.approx(-41.2 + -22.0)
        assert report.source == "sigmf:cellscan_wcdma_947400000_20260823T000000Z"
        assert report.extra["identifier_kind"] == "primary_scrambling_code"
        assert report.extra["frame_start_source"] == "stage_b"
        assert report.extra["code_group_source"] == "stage_b"
        assert report.extra["n_slots_confirmed"] == 300
        assert report.extra["cfo_hz"] == 1234.0
        assert report.extra["power_calibrated"] is False
    # Both reports came from one capture -- docs/WCDMA_DECODER.md §6 item 1.
    assert len({r.source for r in reports}) == 1
    by_code = {r.pci: r for r in reports}
    assert by_code[101].extra["code_group"] == 12
    assert by_code[18].extra["code_group"] == 2


def test_stage_c_recovers_a_frame_boundary_stage_b_never_saw(tmp_path, monkeypatch):
    """Mirrors docs/WCDMA_DECODER.md §5.4, round 3: Stage B
    found no cell at the one PSC arrival, but `search_frame_phase` recovers
    the boundary and Stage C still names two scrambling codes there."""
    capture = _capture_result(tmp_path)
    _stub_load_samples(monkeypatch)
    _stub_stage_a(monkeypatch, detected=False)  # 9.05 dB, under Gate A -- still probed

    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: [889])
    monkeypatch.setattr(plugin_module, "usable_slots", lambda n_samples, offset, sps: 300)
    monkeypatch.setattr(
        plugin_module.ssch, "detect_cells",
        lambda samples, sps, fs, cfo_hz, offset, n_slots: ([], None, np.zeros((n_slots, 16))),
    )
    monkeypatch.setattr(
        plugin_module.cpich, "search_frame_phase",
        lambda samples, sps, fs, cfo_hz, offset, n_frames: (5, None, None),
    )

    def fake_cpich_analyse(samples, sps, fs, cfo_hz, frame_start, n_frames, stage_b_code_groups=()):
        assert stage_b_code_groups == ()  # no Stage B group to hand in on this path
        cells = (
            CpichCell(primary_scrambling_code=160, code_group=20, margin_db=11.37, power=1.0),
            CpichCell(primary_scrambling_code=320, code_group=40, margin_db=8.23, power=0.8),
        )
        return SimpleNamespace(cells=cells, sample_phase=0), np.zeros(512)

    monkeypatch.setattr(plugin_module.cpich, "analyse", fake_cpich_analyse)

    reports = WcdmaPlugin().decode(capture)

    assert sorted(r.pci for r in reports) == [160, 320]
    for report in reports:
        assert report.extra["frame_start_source"] == "stage_c_recovered"
        assert report.extra["code_group_source"] == "derived_from_scrambling_code"
        assert report.extra["n_slots_confirmed"] is None


def test_negative_control_yields_one_unverified_report_not_an_empty_list(tmp_path, monkeypatch):
    """docs/REPORTING.md §2 rule 4 / M12 Stage C2 Gate: a run with no WCDMA
    carrier still records one observation against the frequency -- it must
    not silently produce nothing, and it must not mint a cell row (pci is
    null so the store's weak key never fires)."""
    capture = _capture_result(tmp_path, centre_hz=1_845_000_000.0, with_rssi=False)
    _stub_load_samples(monkeypatch)
    _stub_stage_a(monkeypatch, cfo_hz=-38_000.0, detected=False)

    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: [100, 4200])
    monkeypatch.setattr(plugin_module, "usable_slots", lambda n_samples, offset, sps: 300)
    monkeypatch.setattr(
        plugin_module.ssch, "detect_cells",
        lambda samples, sps, fs, cfo_hz, offset, n_slots: ([], None, np.zeros((n_slots, 16))),
    )

    def fail_recovery(samples, sps, fs, cfo_hz, offset, n_frames):
        raise ValueError("no frame phase clears the gate")

    monkeypatch.setattr(plugin_module.cpich, "search_frame_phase", fail_recovery)
    monkeypatch.setattr(
        plugin_module.cpich, "analyse",
        lambda *a, **k: pytest.fail("Stage C must not run with no frame boundary at all"),
    )

    reports = WcdmaPlugin().decode(capture)

    assert len(reports) == 1
    report = reports[0]
    assert report.pci is None
    assert report.bandwidth_hz is None
    assert report.plmn is None
    assert report.confidence == "unverified"
    assert report.rssi_dbm is None
    assert "power_calibrated" not in report.extra
    assert report.extra["cfo_hz"] == -38_000.0


def test_short_arrivals_are_skipped_before_stage_b_runs(tmp_path, monkeypatch):
    """An arrival too close to the end of the capture window to give Stage B
    two whole frames must be skipped, not passed to `detect_cells` with a
    tiny `n_slots` that would just fail its own gate loudly."""
    capture = _capture_result(tmp_path)
    _stub_load_samples(monkeypatch)
    _stub_stage_a(monkeypatch)

    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: [999])
    monkeypatch.setattr(plugin_module, "usable_slots", lambda n_samples, offset, sps: 10)
    monkeypatch.setattr(
        plugin_module.ssch, "detect_cells",
        lambda *a, **k: pytest.fail("must not be called for a too-short arrival"),
    )
    monkeypatch.setattr(
        plugin_module.cpich, "search_frame_phase",
        lambda samples, sps, fs, cfo_hz, offset, n_frames: (0, None, None),
    )
    monkeypatch.setattr(
        plugin_module.cpich, "analyse",
        lambda *a, **k: (SimpleNamespace(cells=(), sample_phase=0), np.zeros(512)),
    )

    reports = WcdmaPlugin().decode(capture)
    assert len(reports) == 1
    assert reports[0].confidence == "unverified"


def test_band_and_arfcn_are_resolved_from_the_tuned_centre():
    band, arfcn = plugin_module._resolve_band_and_arfcn(957_200_000.0)
    assert band == 8
    assert arfcn == 3086


def test_band_and_arfcn_are_null_outside_any_transcribed_utra_band():
    band, arfcn = plugin_module._resolve_band_and_arfcn(1_845_000_000.0)
    assert band is None
    assert arfcn is None


def test_every_emitted_report_round_trips_through_to_dict_and_from_dict(tmp_path, monkeypatch):
    """docs/PLUGIN_CONTRACT.md §1: schema validity, checked the same way
    `cellscan/sinks/jsonl.py` and `cellscan/store.py` actually consume a
    report -- via `to_dict()`, and back via `from_dict()` -- for both the
    multi-cell case and the single unverified-report case."""
    capture = _capture_result(tmp_path)
    _stub_load_samples(monkeypatch)
    _stub_stage_a(monkeypatch)
    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: [1088])
    monkeypatch.setattr(plugin_module, "usable_slots", lambda n_samples, offset, sps: 300)
    monkeypatch.setattr(
        plugin_module.ssch, "detect_cells",
        lambda samples, sps, fs, cfo_hz, offset, n_slots: (
            [_ssch_cell(code_group=12, frame_start_slot_index=10, n_slots=n_slots)],
            None, np.zeros((n_slots, 16)),
        ),
    )
    monkeypatch.setattr(
        plugin_module.cpich, "analyse",
        lambda *a, **k: (
            SimpleNamespace(cells=(CpichCell(101, 12, 13.1, 9.0),), sample_phase=0), np.zeros(512)
        ),
    )

    from cellscan.model.cell_report import CellReport as CR

    for report in WcdmaPlugin().decode(capture):
        round_tripped = CR.from_dict(json.loads(json.dumps(report.to_dict())))
        assert round_tripped == report


def test_decoded_confidence_when_full_identity_is_recovered(tmp_path, monkeypatch):
    """M13 Stage F: wiring an `IdentityReport` with all three fields into the
    `CellReport` -- `plmn`/`cell_id`/`tac_lac` populated and `confidence`
    flips from `partial` to `decoded`. `timing`/`pccpch`/`sib_collect`
    are exercised by their own unit tests. Everything below the Stage
    C boundary result is monkeypatched here, mirroring how Stage A/B/C are
    monkeypatched above.
    """
    capture = _capture_result(tmp_path)
    fs = 7_680_000.0
    # Large enough that `n_frames_available` (samples.size // frame_samples)
    # is non-zero -- `_extract_identity` returns None outright otherwise.
    samples = np.zeros(200_000, dtype=np.complex64)
    monkeypatch.setattr(plugin_module, "load_samples", lambda meta_path, n_frames: (samples, fs))
    _stub_stage_a(monkeypatch)

    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: [1088])
    monkeypatch.setattr(plugin_module, "usable_slots", lambda n_samples, offset, sps: 300)
    monkeypatch.setattr(
        plugin_module.ssch, "detect_cells",
        lambda samples, sps, fs, cfo_hz, offset, n_slots: (
            [_ssch_cell(code_group=12, frame_start_slot_index=10, n_slots=n_slots)],
            None, np.zeros((n_slots, 16)),
        ),
    )
    monkeypatch.setattr(
        plugin_module.cpich, "analyse",
        lambda *a, **k: (
            SimpleNamespace(cells=(CpichCell(101, 12, 13.1, 9.0),), sample_phase=1), np.zeros(512)
        ),
    )

    monkeypatch.setattr(
        plugin_module.timing, "estimate_frame_timing", lambda *a, **k: SimpleNamespace()
    )
    monkeypatch.setattr(
        plugin_module.timing, "frame_starts",
        lambda track, n_frames=None: np.array([0], dtype=np.int64),
    )
    monkeypatch.setattr(
        plugin_module.timing, "to_chips_tracked",
        lambda *a, **k: np.zeros(38400, dtype=np.complex64),
    )
    monkeypatch.setattr(
        plugin_module.pccpch, "extract_from_chips",
        lambda *a, **k: SimpleNamespace(frames_soft=np.zeros((2, 540))),
    )

    fake_decode = SimpleNamespace(crc_ok=True)
    monkeypatch.setattr(
        plugin_module.sib_collect, "tti_decodes",
        lambda frames_soft, hypothesis: [fake_decode] if hypothesis == 0 else [],
    )
    identity = plugin_module.sib_collect.IdentityReport(
        plmn=("001", "05"), lac=258, cell_identity=0x0000102,
    )
    monkeypatch.setattr(
        plugin_module.sib_collect, "identity_from_decodes", lambda decodes: identity
    )

    reports = WcdmaPlugin().decode(capture)

    assert len(reports) == 1
    report = reports[0]
    assert report.confidence == "decoded"
    assert report.plmn.mcc == "001"
    assert report.plmn.mnc == "05"
    assert report.tac_lac == 258
    assert report.cell_id == "0x0000102"
    assert report.extra["identity_notes"] == []


def test_partial_when_identity_extraction_yields_nothing(tmp_path, monkeypatch):
    """The common case on the fixed-size test stub: too little sample data
    for `_extract_identity` to track anything, so identity stays null and
    confidence stays `partial` -- unchanged from M12 Stage C2's behaviour."""
    capture = _capture_result(tmp_path)
    _stub_load_samples(monkeypatch)
    _stub_stage_a(monkeypatch)

    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: [1088])
    monkeypatch.setattr(plugin_module, "usable_slots", lambda n_samples, offset, sps: 300)
    monkeypatch.setattr(
        plugin_module.ssch, "detect_cells",
        lambda samples, sps, fs, cfo_hz, offset, n_slots: (
            [_ssch_cell(code_group=12, frame_start_slot_index=10, n_slots=n_slots)],
            None, np.zeros((n_slots, 16)),
        ),
    )
    monkeypatch.setattr(
        plugin_module.cpich, "analyse",
        lambda *a, **k: (
            SimpleNamespace(cells=(CpichCell(101, 12, 13.1, 9.0),), sample_phase=0), np.zeros(512)
        ),
    )

    reports = WcdmaPlugin().decode(capture)

    assert len(reports) == 1
    report = reports[0]
    assert report.confidence == "partial"
    assert report.plmn is None
    assert report.cell_id is None
    assert report.tac_lac is None
    assert "identity_notes" not in report.extra
