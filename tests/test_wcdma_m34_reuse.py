# SPDX-License-Identifier: AGPL-3.0-or-later
"""M34 (docs/ARCHITECTURE.md D79): WCDMA front-end work removed, outputs bit-identical.

No hardware. Every removal is pinned the same way: the reduced path returns
exactly what the full path returns for what any consumer reads, the default
path still does everything it did, and nothing reused outlives its call. The
corpus-backed check against retained IQ is in
tests/private/test_wcdma_m34_reuse_corpus.py.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import weakref
from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.wcdma import cpich  # first: importing tools.wcdma_spike before the package is a circular import
from cellscan.decoders.wcdma import plugin as plugin_module
import tools.wcdma_spike as spike_mod
from cellscan.survey.classify import Subband, classify_wcdma
from tests.test_wcdma_cpich import FS, SPS, synthesise
from tests.test_wcdma_spike import SAMPLE_RATE, synth_wcdma

from cellscan.model.wcdma_constants import CHIPS_PER_SLOT, SLOTS_PER_FRAME

GRID = np.array([0.0, 2_000.0])
REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# O7: Stage A minimal mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cfo_hz", [0.0, 2_000.0])
def test_minimal_stage_a_returns_the_full_modes_cfo_and_profile(cfo_hz):
    x = synth_wcdma(n_slots=40, cfo_hz=cfo_hz, snr_db=3.0)
    full, full_profile = spike_mod.analyse(x, SAMPLE_RATE, GRID)
    cfo, profile = spike_mod.analyse_cfo_and_profile(x, SAMPLE_RATE, GRID)
    assert cfo == full.best_cfo_hz
    assert np.array_equal(profile, full_profile)
    assert profile.dtype == full_profile.dtype


def test_minimal_stage_a_runs_none_of_the_work_it_does_not_return(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("minimal Stage A ran work nothing reads")

    for name in ("best_surrogate", "correlate", "measure_peak_spacing", "measure_period",
                 "count_consecutive_slots"):
        monkeypatch.setattr(spike_mod, name, boom)
    cfo, profile = spike_mod.analyse_cfo_and_profile(synth_wcdma(n_slots=40), SAMPLE_RATE, GRID)
    assert isinstance(cfo, float) and profile.size


def test_plugin_stage_a_wrapper_exposes_only_what_decode_reads():
    x = synth_wcdma(n_slots=40, cfo_hz=2_000.0)
    stage_a, profile = plugin_module.stage_a_analyse(x, SAMPLE_RATE)
    full, full_profile = spike_mod.analyse(x, SAMPLE_RATE)
    assert stage_a.best_cfo_hz == full.best_cfo_hz
    assert np.array_equal(profile, full_profile)
    assert set(dataclasses.asdict(stage_a)) == {"best_cfo_hz"}


# ---------------------------------------------------------------------------
# O7b: pre-screen diagnostics flag; the default is the full analysis
# ---------------------------------------------------------------------------

_DIAGNOSTIC_FIELDS = (
    "psc_fold_snr_at_zero_cfo_db", "cfo_gain_db", "median_peak_spacing_chips",
    "peak_spacing_iqr_chips", "n_peaks_found", "fraction_spacings_at_2560",
)


def test_default_analyse_still_computes_every_diagnostic():
    res, _ = spike_mod.analyse(synth_wcdma(n_slots=40), SAMPLE_RATE, GRID)
    assert np.isfinite(res.psc_fold_snr_at_zero_cfo_db)
    assert np.isfinite(res.cfo_gain_db)
    assert res.n_peaks_found > 0 and res.median_peak_spacing_chips is not None


@pytest.mark.parametrize("make", [lambda: synth_wcdma(n_slots=40, snr_db=3.0),
                                  lambda: synth_wcdma(n_slots=40, psc_rel_db=-60.0, seed=9)])
def test_diagnostics_off_changes_only_the_unmeasured_fields(make):
    x = make()
    full, full_profile = spike_mod.analyse(x, SAMPLE_RATE, GRID)
    lite, lite_profile = spike_mod.analyse(x, SAMPLE_RATE, GRID, diagnostics=False)
    assert np.array_equal(full_profile, lite_profile)
    for f in dataclasses.fields(full):
        if f.name in _DIAGNOSTIC_FIELDS:
            continue
        assert getattr(full, f.name) == getattr(lite, f.name), f.name
    assert np.isnan(lite.psc_fold_snr_at_zero_cfo_db) and np.isnan(lite.cfo_gain_db)
    assert lite.median_peak_spacing_chips is None and lite.n_peaks_found == 0


def test_classify_wcdma_score_is_the_same_with_a_handed_in_baseband():
    rate = 15.36e6
    rng = np.random.default_rng(5)
    iq = (rng.normal(size=1_536_000) + 1j * rng.normal(size=1_536_000)).astype(np.complex64)
    band = Subband(iq, rate)
    from cellscan.survey.classify import WCDMA_SUBBAND_RATE_HZ
    a = classify_wcdma(band, 1_853_000_000.0, 1_850_000_000.0)
    b = classify_wcdma(
        band, 1_853_000_000.0, 1_850_000_000.0,
        baseband=band.extract(3.0e6, WCDMA_SUBBAND_RATE_HZ),
    )
    assert dataclasses.asdict(a) == dataclasses.asdict(b)


# ---------------------------------------------------------------------------
# O1d / O1b / O1c: phase search without the control, reuse scoped to one call
# ---------------------------------------------------------------------------


def _phase_case(phase: int = 7):
    slot_samples = CHIPS_PER_SLOT * SPS
    lead = SLOTS_PER_FRAME * slot_samples
    samples, frame_start = synthesise(139, n_frames=7, offset=lead)
    return samples, frame_start - phase * slot_samples, phase


def _same(a, b):
    assert a[0] == b[0]
    assert a[1] == b[1]  # CpichResult is a frozen dataclass: field-for-field, incl. wrong-alignment control
    assert np.array_equal(a[2], b[2])


def test_search_frame_phase_without_the_control_returns_the_identical_result():
    samples, slot_offset, phase = _phase_case()
    full = cpich.search_frame_phase(samples, SPS, FS, 0.0, slot_offset, 4, 3)
    lite = cpich.search_frame_phase(
        samples, SPS, FS, 0.0, slot_offset, 4, 3, control_every_phase=False
    )
    assert full[0] == phase
    _same(full, lite)
    assert full[1].best_wrong_alignment_margin_db == lite[1].best_wrong_alignment_margin_db
    assert np.isfinite(lite[1].best_wrong_alignment_margin_db)


def test_search_frame_phase_control_counts(monkeypatch):
    samples, slot_offset, _ = _phase_case()
    calls = []
    real = cpich._wrong_alignment_best_db
    monkeypatch.setattr(cpich, "_wrong_alignment_best_db",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    cpich.search_frame_phase(samples, SPS, FS, 0.0, slot_offset, 4, 3)
    assert len(calls) == SLOTS_PER_FRAME  # default: every phase, as before M34
    calls.clear()
    cpich.search_frame_phase(samples, SPS, FS, 0.0, slot_offset, 4, 3, control_every_phase=False)
    assert len(calls) == 1
    calls.clear()
    with cpich.call_scope(samples, FS, 0.0):
        cpich.search_frame_phase(samples, SPS, FS, 0.0, slot_offset, 4, 3)
    assert len(calls) == 1


def test_scope_reuse_is_bit_identical_and_computes_each_thing_once(monkeypatch):
    samples, slot_offset, phase = _phase_case()
    cfo = 3_000.0
    outside = cpich.search_frame_phase(samples, SPS, FS, cfo, slot_offset, 4, 3)
    boundary = slot_offset + phase * CHIPS_PER_SLOT * SPS
    outside_final = cpich.analyse(samples, SPS, FS, cfo, boundary, 4, (), 3)

    n_derot, n_sweep = [], []
    real_d, real_s = cpich.derotate, cpich._sweep
    monkeypatch.setattr(cpich, "derotate", lambda *a, **k: n_derot.append(1) or real_d(*a, **k))
    monkeypatch.setattr(cpich, "_sweep", lambda *a, **k: n_sweep.append(1) or real_s(*a, **k))
    with cpich.call_scope(samples, FS, cfo):
        inside = cpich.search_frame_phase(samples, SPS, FS, cfo, slot_offset, 4, 3)
        sweeps_after_search = len(n_sweep)
        inside_final = cpich.analyse(samples, SPS, FS, cfo, boundary, 4, (), 3)
        assert len(n_sweep) == sweeps_after_search  # the winner was reused, not recomputed
        # a boundary nobody searched is computed, from the same single de-rotation
        other = cpich.analyse(samples, SPS, FS, cfo, boundary + CHIPS_PER_SLOT * SPS, 4, (), 3)
        assert len(n_sweep) == sweeps_after_search + 1
    assert len(n_derot) == 1
    _same(outside, inside)
    _same((0, outside_final[0], outside_final[1]), (0, inside_final[0], inside_final[1]))
    assert other[0] == cpich.analyse(samples, SPS, FS, cfo, boundary + CHIPS_PER_SLOT * SPS, 4, (), 3)[0]


def test_scope_does_not_apply_to_other_samples_cfo_or_groups():
    samples, slot_offset, phase = _phase_case()
    boundary = slot_offset + phase * CHIPS_PER_SLOT * SPS
    other_samples = samples.copy()
    with cpich.call_scope(samples, FS, 0.0):
        cpich.search_frame_phase(samples, SPS, FS, 0.0, slot_offset, 4, 3)
        assert cpich._active_scope(other_samples, FS, 0.0) is None
        assert cpich._active_scope(samples, FS, 1.0) is None
        with_groups = cpich.analyse(samples, SPS, FS, 0.0, boundary, 4, (17,), 3)
    assert with_groups[0] == cpich.analyse(samples, SPS, FS, 0.0, boundary, 4, (17,), 3)[0]
    assert with_groups[0].stage_b_groups == (17,)


def test_no_reused_object_outlives_its_call():
    samples, slot_offset, _ = _phase_case()
    with cpich.call_scope(samples, FS, 2_000.0) as scope:
        cpich.search_frame_phase(samples, SPS, FS, 2_000.0, slot_offset, 4, 3)
        assert scope.winners and scope._derotated is not None
        ref = weakref.ref(scope)
        derot_ref = weakref.ref(scope._derotated)
    assert cpich._SCOPE.get() is None
    assert scope.samples is None and scope._derotated is None and not scope.winners
    del scope
    gc.collect()
    assert ref() is None and derot_ref() is None


def test_scope_is_released_when_the_body_raises():
    samples, _, _ = _phase_case()
    with pytest.raises(RuntimeError):
        with cpich.call_scope(samples, FS, 0.0):
            raise RuntimeError("boom")
    assert cpich._SCOPE.get() is None


def test_find_cells_runs_inside_a_scope_that_is_gone_afterwards(monkeypatch):
    seen = []
    monkeypatch.setattr(plugin_module.ssch, "psc_arrivals", lambda profile, sps: seen.append(cpich._SCOPE.get()) or [])
    samples = np.zeros(4096, dtype=np.complex64)
    assert plugin_module._find_cells(samples, 2, FS, 0.0, np.zeros(10)) == []
    assert seen and seen[0] is not None and seen[0].samples is None  # closed after the call
    assert cpich._SCOPE.get() is None
