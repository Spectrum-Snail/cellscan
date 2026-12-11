# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C remediation — the LTE statistic bake-off's harness.

Two things need holding, and they are the two the bake-off's conclusions rest
on (docs/SURVEY.md §9):

1. **The evidence correlator must be the production correlator.** `S0` scored
   from `LtePssEvidenceCorrelator` has to equal `LtePssCorrelator.analyse`'s
   own `surrogate_margin_db` on the same samples, or the comparison is between
   two correlators rather than between two statistics.
2. **The Rule 8 inter-root cross-correlation figures must not drift.** §9.2's
   whole argument — that the weak pair is 25/34 and not 29/34, and why — is a
   property of TS 36.211 §6.11.1.1's root table, so it is checked against the
   closed form rather than against a stored number.

No hardware. Everything here is synthetic or arithmetic.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.lte.sync_signals import pss_sequence
from cellscan.model.lte_constants import (
    LTE_N_ID_2_VALUES,
    LTE_PSS_ROOT_INDICES,
    LTE_PSS_ZC_LENGTH,
    LTE_SUBCARRIER_SPACING_HZ,
)
from cellscan.survey.lte_pss import (
    CORRELATION_RATE_HZ,
    LtePssCorrelator,
    synthesise_pss_train,
)
from cellscan.survey.lte_statistics import (
    HALF_SUBCARRIER_HZ,
    STATISTICS,
    LtePssEvidenceCorrelator,
    StructuralTolerances,
    resolve_n_id_2,
    score_all,
    structural_predicates,
)


@pytest.fixture(scope="module")
def synthetic():
    """A 100 ms synthetic PSS train at 3.84 MS/s, N_ID^(2) = 0, 0 dB in-band."""
    fs = CORRELATION_RATE_HZ
    n = int(round(fs * 0.100))
    iq = synthesise_pss_train(n, fs, offset_hz=0.0, n_id_2=0, snr_db=0.0,
                              rng=np.random.default_rng(20260829))
    return iq, fs


def test_evidence_reproduces_the_production_correlator(synthetic):
    """S0 from the evidence pass equals `LtePssCorrelator.analyse`, exactly.

    This is the harness-fidelity gate of docs/SURVEY.md §9.1 in miniature. If
    it fails, every comparison in §9 is between correlators rather than
    between statistics.
    """
    iq, fs = synthetic
    produced = LtePssCorrelator(iq, fs).analyse(0.0, 0.0)
    ev = LtePssEvidenceCorrelator(iq, fs).evidence(0.0, 0.0, 0.100)
    assert produced is not None and ev is not None
    assert ev.best_n_id_2 == produced.best_n_id_2
    assert ev.best_cfo_hz == produced.best_cfo_hz
    assert round(ev.best_ptf_db, 2) == produced.peak_to_floor_db
    assert round(ev.surrogate_best_db, 2) == produced.surrogate_best_db
    assert ev.fold_period_ms == produced.fold_period_ms
    assert score_all(ev, StructuralTolerances())["S0"].value_db == pytest.approx(
        produced.surrogate_margin_db, abs=0.01
    )


def test_the_correlator_itself_is_not_modified():
    """The evidence correlator inherits the production one and adds only reads.

    docs/SURVEY.md §9 compares statistics over *the same* correlator output:
    the band limit, the oversampling, the reference bank, the CFO grid and the
    sub-band slice must all still be the production class's.
    """
    inherited = ("_slice_length", "_reference_bank", "_sub_band_spectrum",
                 "correlate", "analyse")
    for name in inherited:
        assert name not in vars(LtePssEvidenceCorrelator), (
            f"{name} is overridden; the bake-off would be comparing correlators"
        )
    assert issubclass(LtePssEvidenceCorrelator, LtePssCorrelator)


def test_inter_root_cross_correlation_follows_the_composite_gcd_rule():
    """Rule 8, docs/SURVEY.md §9.2 — measured against the closed form.

    For a Zadoff-Chu sequence of length N, |<d_u, d_v>| / N = sqrt(g / N) with
    g = gcd(u - v, N). N = 63 = 7 x 9 is **composite**, so g is not always 1:
    gcd(25 - 34, 63) = 9, which puts the 25/34 pair 9.5 dB above the
    1/sqrt(63) bound that holds for the other two pairs.
    """
    seqs = {k: pss_sequence(k) for k in LTE_N_ID_2_VALUES}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        u, v = LTE_PSS_ROOT_INDICES[a], LTE_PSS_ROOT_INDICES[b]
        g = math.gcd((u - v) % LTE_PSS_ZC_LENGTH, LTE_PSS_ZC_LENGTH)
        measured = abs(np.vdot(seqs[a], seqs[b])) / len(seqs[a])
        predicted = math.sqrt(g / LTE_PSS_ZC_LENGTH)
        # 0.3 dB of slack for the puncturing: the spec transmits 62 of the
        # 63 (TS 36.211 §6.11.1.1 deletes the middle element), which moves
        # each pair by up to 0.21 dB off the exact length-63 figure.
        assert 20 * abs(math.log10(measured / predicted)) < 0.3

    # And the consequence §9.2 turns on: 25/34 is the weak pair, not 29/34.
    def xc(a, b):
        return abs(np.vdot(seqs[a], seqs[b])) / len(seqs[a])

    # sqrt(9) = 3 exactly for the unpunctured length-63 pair; puncturing
    # brings the measured ratio to 2.98, so 2.9 is the check with slack.
    assert xc(0, 2) > 2.9 * xc(0, 1)
    assert xc(0, 2) > 2.9 * xc(1, 2)


def test_roots_29_and_34_are_complex_conjugates():
    """d_{63-u} = conj(d_u), because n(n+1) is always even. 63 - 34 = 29.

    `SURVEY_GAP_ANALYSIS.md` §9.5 predicted this would make 29/34 the weak
    discriminating pair. It is true, and it does not: the test above shows the
    weak pair is 25/34. Both facts are held here so neither is lost.
    """
    assert np.allclose(pss_sequence(1), np.conj(pss_sequence(2)), atol=1e-9)


def test_second_root_margin_never_looks_at_the_winning_root():
    """S1's runner-up is the best of the *other* two roots, over the whole grid.

    Both sides see the same CFO search, for docs/SURVEY.md §4.4's reason: give
    only one side the grid and its width shows up as sequence specificity.
    """
    iq = np.zeros(int(CORRELATION_RATE_HZ * 0.100), dtype=np.complex64)
    iq[:] = (np.random.default_rng(7).standard_normal(len(iq))
             + 1j * np.random.default_rng(8).standard_normal(len(iq)))
    ev = LtePssEvidenceCorrelator(iq, CORRELATION_RATE_HZ).evidence(0.0, 0.0, 0.100)
    assert ev is not None
    others = [max(ev.ptf_db[r]) for r in LTE_N_ID_2_VALUES if r != ev.best_n_id_2]
    assert ev.second_root_ptf_db == max(others)
    assert ev.best_root_ptf_db >= ev.second_root_ptf_db


def test_structural_clauses_are_specification_derived():
    """§9's frozen rule 1: no clause introduces a number of its own.

    The fold target is TS 36.211 §6.11.1.2's 5 ms, with zero tolerance because
    the fold sweep is a selection over a discrete grid. The CFO bound is half
    the 15 kHz subcarrier spacing of §6.12, which is also the CFO grid's own
    step.
    """
    tol = StructuralTolerances()
    assert tol.fold_period_ms == 5.0
    assert tol.fold_tolerance_ms == 0.0
    assert tol.max_cfo_hz == HALF_SUBCARRIER_HZ == LTE_SUBCARRIER_SPACING_HZ / 2


def test_every_statistic_scores_and_none_carries_its_own_gate(synthetic):
    """Six statistics, one evidence record, and no threshold inside any of them.

    Gates live in `tools/lte_statistic_report.py`, derived from the negative
    controls. §9.0 protection 4 is only enforceable if a gate cannot be
    nudged while looking at a positive, which means it cannot live here.
    """
    iq, fs = synthetic
    ev = LtePssEvidenceCorrelator(iq, fs).evidence(0.0, 0.0, 0.100)
    tol = StructuralTolerances(min_agreeing_occasions=10,
                               min_cfo_agreeing_occasions=10)
    scores = score_all(ev, tol)
    assert set(scores) == set(STATISTICS)
    for name, s in scores.items():
        assert s.name == name
        assert math.isfinite(s.value_db)
    # S3, S4 and S5 share one conjunction; S0, S1 and S2 have none.
    p = structural_predicates(ev, tol)
    for name in ("S3", "S4", "S5"):
        assert scores[name].structural_ok is all(p.values())
    for name in ("S0", "S1", "S2"):
        assert scores[name].structural_ok is True


def test_occasions_resolve_a_real_pss_train_to_a_stable_offset(synthetic):
    """A 5 ms train puts its peak at the same offset in every occasion.

    This is what makes the per-occasion fields mean anything, and it is the
    property docs/SURVEY.md §9.6 reports as the discriminator the bake-off
    surfaced but did not adopt.
    """
    iq, fs = synthetic
    ev = LtePssEvidenceCorrelator(iq, fs).evidence(0.0, 0.0, 0.100)
    assert ev.n_occasions == 20
    offsets = np.asarray(ev.occasion_peak_offset)
    spread = np.median(np.abs(offsets - np.median(offsets)))
    assert spread <= 8, f"synthetic train should be timing-stable, got MAD {spread}"
    assert ev.n_id_2_agreeing_occasions >= 15


def test_resolve_n_id_2_uses_the_per_occasion_plurality_not_the_single_window_argmax():
    """A recorded regression: the per-occasion vote tally of a carrier whose decode reads N_ID^(2) = 1,
    TS 36.211 §6.11: PCI = 3*N_ID^(1) + N_ID^(2) -- while the single-window
    argmax (`LtePssEvidence.best_n_id_2`, which `LtePssCorrelator.analyse`
    also computes) reads 0. The per-occasion vote already had it right, and
    this is a pure-function reproduction of that tally, independent of any
    captured IQ.
    """
    votes_plurality_one = (0,) * 8 + (1,) * 9 + (2,) * 3
    resolved, counts = resolve_n_id_2(votes_plurality_one, argmax_n_id_2=0, n_roots=3)
    assert counts == (8, 9, 3)
    assert resolved == 1, "the plurality is root 1, not the argmax's root 0"


def test_resolve_n_id_2_keeps_the_argmax_on_a_genuine_tie():
    """A tie carries no information the argmax lacks, so it is not overridden."""
    resolved, counts = resolve_n_id_2((0, 0, 0, 0, 0, 1, 1, 1, 1, 1),
                                      argmax_n_id_2=0, n_roots=3)
    assert counts == (5, 5, 0)
    assert resolved == 0


def test_resolve_n_id_2_breaks_a_tie_the_argmax_is_not_part_of_deterministically():
    resolved, counts = resolve_n_id_2((0, 0, 0, 1, 1, 1), argmax_n_id_2=2, n_roots=3)
    assert counts == (3, 3, 0)
    assert resolved == 0, "smallest root index among the tied winners"


def test_resolve_n_id_2_falls_back_to_the_argmax_when_there_are_no_occasions():
    resolved, counts = resolve_n_id_2((), argmax_n_id_2=2, n_roots=3)
    assert resolved == 2
    assert counts == (0, 0, 0)


def test_evidence_populates_the_resolved_n_id_2_alongside_the_frozen_argmax(synthetic):
    """`best_n_id_2` must stay the raw argmax (S0 is indexed by it); the
    corrected value lives in a field of its own."""
    iq, fs = synthetic
    ev = LtePssEvidenceCorrelator(iq, fs).evidence(0.0, 0.0, 0.100)
    assert sum(ev.n_id_2_votes) == ev.n_occasions
    assert ev.n_id_2_votes[ev.best_n_id_2] == max(ev.n_id_2_votes)
    assert ev.resolved_n_id_2 == ev.best_n_id_2, "a clean synthetic train agrees"


def test_accumulation_is_taken_at_the_winning_root_and_cfo(synthetic):
    """Both accumulations are finite and coherent is never below non-coherent
    by more than the folding loss, on a clean synthetic train."""
    iq, fs = synthetic
    ev = LtePssEvidenceCorrelator(iq, fs).evidence(0.0, 0.0, 0.100)
    assert math.isfinite(ev.noncoherent_ptf_db)
    assert math.isfinite(ev.coherent_ptf_db)
    assert ev.coherent_ptf_db > ev.noncoherent_ptf_db


def test_the_sweep_tool_has_explicit_validation_retention_mode():
    """Stage 0 deletes by default but can retain one complete validation sweep."""
    source = (Path(__file__).resolve().parents[1] / "tools" / "survey_sweep.py").read_text()
    assert "_delete_iq(data_path, keep_iq=keep_iq)" in source
    assert "validation retention" in source
    assert "finally:" in source
    assert "IQ survived the sweep, which Gate 0 forbids" in source
    assert 'parser.add_argument("--keep-iq"' in source


@pytest.mark.requires_ota_backend
def test_the_terminated_control_takes_the_sweeps_own_capture_path():
    """The negative control must be captured the way the sweep it stands in
    for was captured, or it is not that sweep's control.

    KNOWN GAP, opened 2026-09-03 by M16 (docs/CAPTURE_INTERFACE.md §13,
    ARCHITECTURE.md D28): `tools/survey_sweep.py`'s gain policy changed from
    "always probe all four `GAIN_LADDER_DB` rungs, `PROBE_DWELL_S` each" to
    "try `GAIN_BACKOFF_LADDER_DB` top-down, one real dwell per attempt, keep
    the first that doesn't clip" -- a mechanism change, not just different
    values, made because three of the old ladder's four rungs (45/60/75 dB)
    request gains past this hardware's confirmed ~55 dB `main/reflevel`
    ceiling and very likely never actually applied. `tools/survey_terminated_iq.py`
    was deliberately NOT migrated in the same change (M16 task 2 named only
    `survey_sweep.py` and `survey_dispatch_capture.py`; touching the
    negative control touches Stage C's frozen bake-off statistics, which
    deserves its own dedicated pass, not a side effect of a speed milestone).
    So this invariant is *currently broken*: the terminated control still
    captures under the old always-probe policy and is a valid negative
    control for a sweep captured that way (which is what it was built for
    and validated against), but is no longer a valid control for a NEW sweep
    run under the new gain-backoff policy. Asserting the old equality here
    would either fail outright (the two modules no longer share the same
    constant names) or, worse, silently pass on a coincidence -- so this
    test instead documents the gap directly. Whoever next runs Stage C
    remediation against a post-M16 sweep must either migrate
    `survey_terminated_iq.py` to match first, or capture a fresh control
    under the same new policy, before trusting the comparison.
    """
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "tools" / "survey_terminated_iq.py"
    spec = importlib.util.spec_from_file_location("_terminated_iq", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_terminated_iq"] = mod
    spec.loader.exec_module(mod)

    sweep = importlib.util.spec_from_file_location(
        "_survey_sweep", Path(__file__).resolve().parents[1] / "tools" / "survey_sweep.py"
    )
    assert sweep is not None and sweep.loader is not None
    sweep_mod = importlib.util.module_from_spec(sweep)
    sys.modules["_survey_sweep"] = sweep_mod
    sweep.loader.exec_module(sweep_mod)

    # Still true, and still worth guarding: the labelling/operator assertions
    # never diverged, only the gain-selection mechanism did.
    assert mod.LABEL == sweep_mod.SURVEY_LABEL
    assert mod.BAND == sweep_mod.SURVEY_BAND
    assert mod.ANTENNA == sweep_mod.SURVEY_ANTENNA
    assert mod.ENVIRONMENT == sweep_mod.SURVEY_ENVIRONMENT

    # The part of the invariant that is now known-broken, confirmed rather
    # than silently assumed: survey_sweep.py no longer has these names at
    # all (migrated to GAIN_BACKOFF_LADDER_DB / GAIN_CEILING_DB, and every
    # backoff attempt is a real DWELL_S capture, not a separate PROBE_DWELL_S
    # probe), while survey_terminated_iq.py still does.
    assert not hasattr(sweep_mod, "GAIN_LADDER_DB")
    assert not hasattr(sweep_mod, "PROBE_DWELL_S")
    assert hasattr(mod, "GAIN_LADDER_DB") and hasattr(mod, "PROBE_DWELL_S")
    assert sweep_mod.GAIN_BACKOFF_LADDER_DB[0] == sweep_mod.GAIN_CEILING_DB == 55.0

    # Stage C's dwell, deliberately, and it was the one thing that differed
    # even before this gap opened.
    assert mod.DWELL_S == 0.25 and sweep_mod.DWELL_S == 0.5


def test_terminated_grid_centres_keep_the_pss_band_inside_the_passband():
    """A test centre whose PSS band reaches the anti-alias skirt measures the
    skirt, which is the defect `SURVEY_GAP_ANALYSIS.md` §9.3 diagnosed at
    763.000 MHz. Every grid centre clears both edges and the DC spur.
    """
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "tools" / "lte_statistic_bakeoff.py"
    spec = importlib.util.spec_from_file_location("_bakeoff", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_bakeoff"] = mod
    spec.loader.exec_module(mod)

    capture = {"tune_hz": 782_600_000.0, "passband_hz": 49_200_000.0}
    centres = mod.control_grid_centres(capture)
    assert centres, "a 49.2 MHz passband should hold hundreds of EARFCN centres"
    half_band = mod.PSS_BAND_HZ / 2.0
    low = capture["tune_hz"] - capture["passband_hz"] / 2.0
    high = capture["tune_hz"] + capture["passband_hz"] / 2.0
    for f in centres:
        assert f - half_band >= low - 1e-6, f"{f} reaches below the passband"
        assert f + half_band <= high + 1e-6, f"{f} reaches above the passband"
        assert abs(f - capture["tune_hz"]) >= mod.DC_GUARD_HZ + half_band
        assert abs(round(f / mod.EARFCN_RASTER_HZ) * mod.EARFCN_RASTER_HZ - f) < 1e-6
