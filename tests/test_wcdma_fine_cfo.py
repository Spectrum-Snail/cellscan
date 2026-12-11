# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/wcdma/fine_cfo.py and its gate in WcdmaPlugin (D87).

Hardware-free. Signals are generated here from `tests/wcdma_tx.py` (the spec-derived
synthetic transmitter): no recorded IQ, no real identities. What is shown:

* the sinc-gain inversion of docs/CAPTURE_INTERFACE_UHD.md section 14 is reproduced
  (a residual offset of a few hundred hertz fails the BCH CRC on every block, and the
  soft bits are exactly inverted) and cured by the estimate;
* the plugin gate: off for `ota`, on for `uhd` and `file`, True/False override;
* the fallback when no estimate can be produced keeps the grid value and says so;
* with the step off, `decode()` output carries no new key and calls the chain with the
  grid value exactly as before.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import cellscan.decoders.wcdma.plugin as plugin_module
from cellscan.capture.base import CaptureResult
from cellscan.decoders.wcdma import fine_cfo, pccpch, timing
from cellscan.decoders.wcdma.cpich import CpichCell
from cellscan.decoders.wcdma.plugin import WcdmaPlugin, _choose_tti_hypothesis
from tests.wcdma_tx import build_frames, to_samples

FS = 7_680_000.0
SPS = 2
N_FRAMES = 40
PSC = 139  # an arbitrary legal primary scrambling code; no identity is implied


def _signal(r_hz: float, *, sttd: bool = False, snr_db: float = 3.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a1, a2, _ = build_frames(N_FRAMES, PSC, sttd=sttd, rng=rng)
    h2 = 0.6j if sttd else 0.0
    x = to_samples(a1, a2, h1=1.0, h2=h2, samples_per_chip=SPS, snr_db=snr_db, rng=rng)
    n = np.arange(x.size, dtype=np.float64)
    return (x * np.exp(2j * np.pi * ((r_hz * n / FS) % 1.0))).astype(np.complex64)


def _chain(x: np.ndarray, cfo_hz: float):
    """The plugin's identity-extraction front half at a given CFO, then its TTI choice."""
    track = timing.estimate_frame_timing(x, SPS, FS, cfo_hz, 0, N_FRAMES, PSC)
    starts = timing.frame_starts(track, N_FRAMES)
    frame_samples = 38400 * SPS
    starts = starts[: int(np.searchsorted(starts + frame_samples + SPS, x.size))]
    chips = timing.to_chips_tracked(x, SPS, FS, cfo_hz, starts, 0)
    tracked = pccpch.extract_from_chips(chips, len(starts), PSC)
    hypothesis, by_h = _choose_tti_hypothesis(tracked.frames_soft)
    return hypothesis, tracked, by_h


def _passes(frames_soft) -> int:
    hyp, _ = _choose_tti_hypothesis(frames_soft)
    return 0 if hyp is None else 1


# --- the mechanism ------------------------------------------------------------------

@pytest.mark.parametrize("r_hz", [570.0, -450.0])
def test_leftover_offset_in_a_negative_gain_lobe_inverts_every_soft_bit(r_hz):
    x = _signal(r_hz)
    hyp, tracked, _ = _chain(x, 0.0)
    assert hyp is None  # the BCH CRC fails on every block ...
    assert _passes(-tracked.frames_soft) == 1  # ... because the polarity is inverted


def test_a_small_leftover_offset_decodes_without_a_fix():
    hyp, _, _ = _chain(_signal(150.0), 0.0)
    assert hyp is not None


@pytest.mark.parametrize("r_hz", [570.0, -450.0, 1355.0, -794.0, 3200.0, -5000.0])
def test_estimate_recovers_the_leftover_and_cures_the_inversion(r_hz):
    x = _signal(r_hz)
    est = fine_cfo.estimate(x, SPS, FS, 0.0, 0, 0, PSC, N_FRAMES)
    assert est.estimate_hz is not None, est.reason
    assert est.estimate_hz == pytest.approx(r_hz, abs=15.0)
    hyp, _, _ = _chain(x, est.estimate_hz)
    assert hyp is not None


def test_estimate_is_relative_to_the_grid_value():
    x = _signal(2570.0)  # 2000 Hz grid pick + 570 Hz leftover
    est = fine_cfo.estimate(x, SPS, FS, 2000.0, 0, 0, PSC, N_FRAMES)
    assert est.estimate_hz == pytest.approx(570.0, abs=15.0)


def test_estimate_works_with_a_second_transmit_antenna():
    x = _signal(570.0, sttd=True)
    est = fine_cfo.estimate(x, SPS, FS, 0.0, 0, 0, PSC, N_FRAMES)
    assert est.estimate_hz == pytest.approx(570.0, abs=20.0)


def test_no_estimate_when_too_few_frames_or_only_noise():
    x = _signal(570.0)
    short = fine_cfo.estimate(x, SPS, FS, 0.0, 0, 0, PSC, fine_cfo.MIN_FRAMES - 1)
    assert short.estimate_hz is None and short.reason.startswith("too_few_frames")
    rng = np.random.default_rng(5)
    noise = (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)).astype(np.complex64)
    n = fine_cfo.estimate(noise, SPS, FS, 0.0, 0, 0, PSC, N_FRAMES)
    assert n.estimate_hz is None and n.reason  # a reason, no invented figure


# --- the gate ---------------------------------------------------------------------

def _capture(tmp_path: Path, backend: str | None) -> CaptureResult:
    data = tmp_path / "x.sigmf-data"
    meta = tmp_path / "x.sigmf-meta"
    meta.write_text(json.dumps({"captures": [{"core:datetime": "2026-08-23T00:00:00Z"}]}))
    data.write_bytes(b"")
    kw = {} if backend is None else {"capture_backend": backend}
    return CaptureResult(
        data_path=data, meta_path=meta, requested_rate_hz=FS, actual_rate_hz=FS,
        rate_verified=True, decimation="x", actual_centre_hz=957_400_000.0,
        sample_count=1, quality_passed=True, dropped_sample_count=0, stream_unstable=False,
        reference_level_readback_dbm=0.0, reference_level_verified=True, **kw,
    )


@pytest.mark.parametrize(
    "backend,arg,expected",
    [
        (None, None, False), ("ota", None, False),
        ("uhd", None, True), ("file", None, True),
        ("ota", True, True), ("uhd", False, False), ("file", False, False),
    ],
)
def test_gate(tmp_path, backend, arg, expected):
    assert WcdmaPlugin(fine_cfo=arg)._fine_cfo_enabled(_capture(tmp_path, backend)) is expected


def _wire_decode(monkeypatch, calls: list[float]):
    samples = np.zeros(200_000, dtype=np.complex64)
    monkeypatch.setattr(plugin_module, "load_samples", lambda m, n: (samples, FS))
    monkeypatch.setattr(
        plugin_module, "stage_a_analyse",
        lambda s, fs: (SimpleNamespace(best_cfo_hz=2000.0), np.zeros(600)),
    )
    monkeypatch.setattr(plugin_module, "_find_cells", lambda *a, **k: [
        plugin_module._FoundCell(PSC, 17, 13.0, 300, "stage_b", "stage_b", 100, 1)
    ])

    def fake_extract(samples, sps, fs, cfo_hz, *rest, **kw):
        calls.append(cfo_hz)
        return None

    monkeypatch.setattr(plugin_module, "_extract_identity", fake_extract)


def test_off_passes_the_grid_value_and_adds_no_key(tmp_path, monkeypatch):
    calls: list[float] = []
    _wire_decode(monkeypatch, calls)
    monkeypatch.setattr(
        plugin_module.fine_cfo, "estimate", lambda *a, **k: pytest.fail("must not run when off")
    )
    (report,) = WcdmaPlugin().decode(_capture(tmp_path, "ota"))
    assert calls == [2000.0]
    assert "fine_cfo" not in report.extra and "fine_cfo_hz" not in report.extra
    assert report.extra["cfo_hz"] == 2000.0


def test_on_adds_the_estimate_to_the_grid_value_and_records_it(tmp_path, monkeypatch):
    calls: list[float] = []
    _wire_decode(monkeypatch, calls)
    monkeypatch.setattr(
        plugin_module.fine_cfo, "estimate",
        lambda *a, **k: fine_cfo.FineCfo(-794.0, coarse_hz=-800.0, fine_hz=6.0, coherence=0.9, n_pairs=900),
    )
    (report,) = WcdmaPlugin().decode(_capture(tmp_path, "uhd"))
    assert calls == [pytest.approx(1206.0)]
    assert report.extra["cfo_hz"] == 2000.0  # the grid value stays as before
    assert report.extra["fine_cfo_hz"] == -794.0
    fc = report.extra["fine_cfo"]
    assert fc["applied"] is True and fc["used_cfo_hz"] == pytest.approx(1206.0)


def test_fallback_keeps_the_grid_value_and_says_so(tmp_path, monkeypatch, caplog):
    calls: list[float] = []
    _wire_decode(monkeypatch, calls)
    monkeypatch.setattr(
        plugin_module.fine_cfo, "estimate",
        lambda *a, **k: fine_cfo.FineCfo(None, reason="low_coherence:0.010"),
    )
    with caplog.at_level(logging.WARNING, logger="cellscan.decoders.wcdma.plugin"):
        (report,) = WcdmaPlugin(fine_cfo=True).decode(_capture(tmp_path, "ota"))
    assert calls == [2000.0]
    assert report.extra["fine_cfo_hz"] is None
    fc = report.extra["fine_cfo"]
    assert fc["applied"] is False and fc["reason"] == "low_coherence:0.010"
    assert fc["used_cfo_hz"] == 2000.0
    assert any("fine CFO estimate unavailable" in r.message for r in caplog.records)


def test_report_with_the_new_keys_round_trips(tmp_path, monkeypatch):
    from cellscan.model.cell_report import CellReport
    calls: list[float] = []
    _wire_decode(monkeypatch, calls)
    monkeypatch.setattr(
        plugin_module.fine_cfo, "estimate",
        lambda *a, **k: fine_cfo.FineCfo(None, reason="too_few_pairs_or_no_energy"),
    )
    (report,) = WcdmaPlugin(fine_cfo=True).decode(_capture(tmp_path, "file"))
    assert CellReport.from_dict(json.loads(json.dumps(report.to_dict()))).extra == report.extra


# --- parity: off is the old chain ---------------------------------------------------

def test_parity_off_equals_the_old_chain_on_a_real_signal_path(tmp_path, monkeypatch):
    """With the step off, decode() reaches `_extract_identity` with the same arguments the
    pre-D87 code passed, and the extra dict has exactly the pre-D87 keys."""
    calls: list[tuple] = []
    samples = np.zeros(200_000, dtype=np.complex64)
    monkeypatch.setattr(plugin_module, "load_samples", lambda m, n: (samples, FS))
    monkeypatch.setattr(
        plugin_module, "stage_a_analyse",
        lambda s, fs: (SimpleNamespace(best_cfo_hz=-2000.0), np.zeros(600)),
    )
    found = plugin_module._FoundCell(PSC, 17, 13.0, 300, "stage_b", "stage_b", 100, 1)
    monkeypatch.setattr(plugin_module, "_find_cells", lambda *a, **k: [found])
    monkeypatch.setattr(
        plugin_module, "_extract_identity", lambda *a, **k: calls.append((a[3:], tuple(sorted(k)))) or None
    )
    for plugin in (WcdmaPlugin(), WcdmaPlugin(fine_cfo=False)):
        (report,) = plugin.decode(_capture(tmp_path, "ota"))
        assert set(report.extra) == {
            "identifier_kind", "code_group", "code_group_source", "psc_margin_db",
            "n_slots_confirmed", "cfo_hz", "frame_start_source", "identity_stages",
        }
    assert calls[0] == calls[1] == ((-2000.0, 100, 1, PSC, 2), ("trace",))
