# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C remediation — clustering, localisation and the weak-candidate
band (docs/SURVEY.md §9V.9).

No hardware, no decode. `cluster_candidates`, `tier_evidence` and
`resolve_outcome` are pure functions of already-computed evidence rows, so
every case here is fabricated rather than captured.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "_lte_candidate_pipeline", _REPO_ROOT / "tools" / "lte_candidate_pipeline.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_lte_candidate_pipeline"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load()


def _row(centre_hz: float, margin_db: float, fold_period_ms: float = 5.0,
         ptf_db: float = 20.0) -> dict:
    return {
        "centre_hz": centre_hz,
        "best_ptf_db": ptf_db,
        "surrogate_best_db": ptf_db - margin_db,
        "fold_period_ms": fold_period_ms,
    }


def test_tier_evidence_reproduces_candidate_tier(mod):
    rows = [_row(800.0e6, 2.5), _row(801.0e6, 1.7), _row(802.0e6, 0.5),
            _row(803.0e6, 3.0, fold_period_ms=20.0)]
    tiered = mod.tier_evidence(rows)
    tiers = {r["centre_hz"]: r["tier"] for r in tiered}
    assert tiers[800.0e6] == "normal"
    assert tiers[801.0e6] == "weak"
    assert tiers[802.0e6] == "none"
    assert tiers[803.0e6] == "none", "the fold clause excludes this even at 3.0 dB"


def test_cluster_candidates_groups_the_800mhz_style_response(mod):
    """A 799.400-800.700 MHz style cluster, reproduced: 100-200 kHz
    steps, ragged margin (799.600 > 800.000), midpoint lands near true centre.
    """
    members = [
        (799.4e6, 2.15), (799.5e6, 3.40), (799.6e6, 3.42), (799.7e6, 2.54),
        (799.9e6, 3.25), (800.0e6, 2.74), (800.2e6, 2.37), (800.3e6, 3.39),
        (800.4e6, 2.54), (800.5e6, 3.08), (800.6e6, 3.02), (800.7e6, 2.37),
    ]
    rows = mod.tier_evidence([_row(f, m) for f, m in members])
    clusters = mod.cluster_candidates(rows)
    assert len(clusters) == 1, "one contiguous run must not fragment"
    c = clusters[0]
    assert c["n_members"] == 12
    assert abs(c["centre_hz"] - 800.0e6) <= 100e3, (
        "the span midpoint must land within one EARFCN step of the true centre"
    )
    # the margin argmax would have picked 799.600 MHz -- 400 kHz off -- which
    # is exactly why localisation uses the span midpoint and not the margin.
    argmax_centre = max(members, key=lambda pair: pair[1])[0]
    assert argmax_centre != 800.0e6
    assert abs(c["centre_hz"] - 800.0e6) < abs(argmax_centre - 800.0e6)


def test_cluster_candidates_does_not_merge_unrelated_carriers(mod):
    rows = mod.tier_evidence([_row(800.0e6, 2.5), _row(800.1e6, 2.6),
                              _row(810.0e6, 2.4), _row(810.1e6, 2.5)])
    clusters = mod.cluster_candidates(rows)
    assert len(clusters) == 2
    assert {c["n_members"] for c in clusters} == {2}


def test_cluster_gap_boundary_is_inclusive_at_exactly_500khz(mod):
    rows = mod.tier_evidence([_row(942.1e6, 2.3), _row(942.6e6, 2.2)])
    clusters = mod.cluster_candidates(rows, gap_hz=mod.CLUSTER_GAP_HZ)
    assert len(clusters) == 1
    assert mod.CLUSTER_GAP_HZ == 500_000.0


def test_a_cluster_is_normal_if_any_member_is_normal(mod):
    rows = mod.tier_evidence([_row(1844.9e6, 1.6), _row(1845.0e6, 2.55)])
    clusters = mod.cluster_candidates(rows)
    assert len(clusters) == 1
    assert clusters[0]["tier"] == "normal"


def test_a_cluster_of_only_weak_members_stays_weak(mod):
    rows = mod.tier_evidence([_row(1844.9e6, 1.6), _row(1845.0e6, 1.7)])
    clusters = mod.cluster_candidates(rows)
    assert clusters[0]["tier"] == "weak"


def test_scan_cluster_tries_members_margin_descending_and_stops_on_success(mod):
    """§9V.9's corrected design: the span midpoint is never decoded.

    A stub `decode_fn` stands in for srsue, so the ordering and stop
    condition are checked without hardware, IQ, or a captures manifest.
    """
    members = [(799.5e6, 3.4), (799.6e6, 3.42), (800.0e6, 2.74)]
    candidates = mod.tier_evidence([_row(f, m) for f, m in members])
    cluster = mod.cluster_candidates(candidates)[0]
    assert cluster["centre_hz"] not in cluster["member_centres_hz"], (
        "the midpoint is a synthesised point, not one of the real raster "
        "members -- it must never be handed to decode_fn"
    )

    tried = []

    def decode_fn(centre_hz: float) -> dict:
        tried.append(centre_hz)
        found = centre_hz == 800.0e6
        return {"centre_hz": centre_hz, "outcome": "cell_found" if found else "no_cell",
                "elapsed_s": 1.5 if found else 15.0}

    row = mod.scan_cluster(cluster, candidates, decode_fn)
    # margin-descending: the three members tried in order of descending margin
    assert tried == [799.6e6, 799.5e6, 800.0e6]
    assert row["n_attempts"] == 3
    assert row["centre_hz"] == 800.0e6, "the row's centre_hz is overwritten by the decode result"
    assert row["outcome"] == "cell_found"
    assert row["resolution"] == "confirmed"
    assert row["attempts_elapsed_s"] == pytest.approx(15.0 + 15.0 + 1.5, abs=1e-6)


def test_scan_cluster_reports_the_last_attempt_when_nothing_decodes(mod):
    members = [(2549.5e6, 3.74), (2549.6e6, 3.11)]
    candidates = mod.tier_evidence([_row(f, m) for f, m in members])
    cluster = mod.cluster_candidates(candidates)[0]

    tried = []

    def decode_fn(centre_hz: float) -> dict:
        tried.append(centre_hz)
        return {"centre_hz": centre_hz, "outcome": "no_cell", "elapsed_s": 15.0}

    row = mod.scan_cluster(cluster, candidates, decode_fn)
    assert tried == [2549.5e6, 2549.6e6], "every member is tried when none succeed"
    assert row["n_attempts"] == 2
    assert row["outcome"] == "no_cell"
    assert row["resolution"] == "unresolved"


def test_resolve_outcome_confirms_on_a_decoded_cell(mod, monkeypatch):
    control_hz = 919.5e6
    monkeypatch.setattr(mod, "FROZEN_NEGATIVE_CONTROLS_HZ", {control_hz: "synthetic"})
    assert mod.resolve_outcome(805.0e6, "cell_found") == "confirmed"
    assert mod.resolve_outcome(control_hz, "cell_found") == "confirmed"


def test_resolve_outcome_disproves_only_at_a_frozen_negative_control(mod, monkeypatch):
    control_hz = 919.5e6
    monkeypatch.setattr(mod, "FROZEN_NEGATIVE_CONTROLS_HZ", {control_hz: "synthetic"})
    tolerance = mod.DISPROOF_TOLERANCE_HZ
    assert mod.resolve_outcome(control_hz, "no_cell") == "disproved"
    assert mod.resolve_outcome(control_hz + tolerance, "no_cell") == "disproved"
    assert mod.resolve_outcome(control_hz + tolerance + 1, "no_cell") == "unresolved"


def test_resolve_outcome_is_unresolved_not_a_false_positive_by_default(mod):
    """Task D's whole point: a decode failure at an unlabelled frequency is
    not claimed as disproof of anything."""
    for outcome in ("no_cell", "no_capture", "off_grid", "srsue_error"):
        assert mod.resolve_outcome(2549.5e6, outcome) == "unresolved"
