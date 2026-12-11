# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage E -- decoder dispatch, without hardware.

Every registry lookup here uses toy plugins registered and torn down inside
each test, so nothing depends on the real LTE/GSM/WCDMA plugins or on which
technologies happen to be registered by import order.
"""

from __future__ import annotations

import pytest

from cellscan.decoders import registry
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.model.survey_finding import SurveyOutcome
from cellscan.survey import dispatch
from cellscan.survey.hypotheses import ChannelHypothesis, RasterKind, Technology


class _FakePlugin:
    def __init__(self, technology: str, sample_rate_hz: float, dwell_s: float):
        self.technology = technology
        self._rate = sample_rate_hz
        self._dwell = dwell_s

    def required_sample_rate(self, bandwidth_hz: float) -> float:
        return self._rate

    def required_dwell_s(self, bandwidth_hz: float) -> float:
        return self._dwell

    def decode(self, capture):
        raise NotImplementedError("not exercised in these tests")


@pytest.fixture(autouse=True)
def _restore_registry():
    """Every test in this module may register throwaway plugins under real
    technology names ("wcdma", "gsm", "nr"). Snapshot and restore the module
    registry so nothing leaks into tests in other files sharing this process."""
    before = dict(registry._REGISTRY)
    yield
    registry._REGISTRY.clear()
    registry._REGISTRY.update(before)


@pytest.fixture
def fake_wcdma_plugin():
    plugin = _FakePlugin("wcdma", 7_680_000.0, 3.0)
    registry.register(plugin)
    yield plugin


def _report(**overrides) -> CellReport:
    base = dict(
        schema_version=SCHEMA_VERSION,
        technology="wcdma",
        timestamp_utc="2026-08-27T10:00:00Z",
        centre_freq_hz=2140.0e6,
        bandwidth_hz=5e6,
        arfcn=10700,
        band=1,
        cell_id=None,
        pci=103,
        plmn=None,
        tac_lac=None,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="test",
        source="sigmf:cap",
        confidence="partial",
        extra={"identifier_kind": "primary_scrambling_code"},
    )
    base.update(overrides)
    return CellReport(**base)


def _hyp(technology: Technology, centre_hz: float, bandwidth_hz: float, **overrides) -> ChannelHypothesis:
    base = dict(
        technology=technology,
        band="1",
        raster_kind=RasterKind.UARFCN,
        raster_index=10700,
        centre_hz=centre_hz,
        channel_bandwidth_hz=bandwidth_hz,
        occupied_bandwidth_hz=bandwidth_hz * 0.9,
        block_low_hz=centre_hz - bandwidth_hz,
        block_high_hz=centre_hz + bandwidth_hz,
        coverage=1.0,
        fill=1.0,
        contains_block_peak=True,
        tier=0,
    )
    base.update(overrides)
    return ChannelHypothesis(**base)


# ---------------------------------------------------------------------------
# No technology branching: dispatch asks the registry, never a literal
# ---------------------------------------------------------------------------


def test_plan_recapture_asks_the_registered_plugin(fake_wcdma_plugin):
    plan = dispatch.plan_recapture("wcdma", bandwidth_hz=5e6)
    assert plan.technology == "wcdma"
    assert plan.sample_rate_hz == 7_680_000.0
    assert plan.dwell_s == 3.0
    assert plan.bandwidth_hz == 5e6


def test_plan_recapture_reflects_whatever_the_plugin_declares():
    """Change the plugin's numbers and plan_recapture's answer changes with
    them -- nothing in dispatch.py hardcodes a rate or a dwell."""
    registry.register(_FakePlugin("gsm", 1_920_000.0, 10.0))
    plan = dispatch.plan_recapture("gsm", bandwidth_hz=200e3)
    assert (plan.sample_rate_hz, plan.dwell_s) == (1_920_000.0, 10.0)

    registry.register(_FakePlugin("gsm", 3_840_000.0, 99.0))
    plan = dispatch.plan_recapture("gsm", bandwidth_hz=200e3)
    assert (plan.sample_rate_hz, plan.dwell_s) == (3_840_000.0, 99.0)


def test_no_technology_branching_anywhere_in_dispatch_module():
    """ROADMAP.md M15 Stage E task 2: no `if technology == "..."` in
    cellscan/survey/. Checked over dispatch.py's own AST -- a string literal
    matching a known technology name compared with `==` inside this module
    would mean the registry was bypassed."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(dispatch))
    known = {"lte", "gsm", "wcdma", "nr"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op, comparator in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comparator, ast.Constant):
                    assert comparator.value not in known, (
                        f"found a technology literal comparison: {ast.dump(node)}"
                    )


def test_the_contract_gap_is_raised_not_special_cased():
    """NR has no registered plugin (docs/PLUGIN_CONTRACT.md §6,
    docs/ARCHITECTURE.md D24). plan_recapture must raise, not guess a rate."""
    registry._REGISTRY.pop("nr", None)  # in case an earlier test registered one
    with pytest.raises(dispatch.NoDecoderRegistered):
        dispatch.plan_recapture("nr", bandwidth_hz=15.36e6)


# ---------------------------------------------------------------------------
# bandwidth_for_candidate
# ---------------------------------------------------------------------------


def test_bandwidth_for_candidate_picks_the_top_ranked_hypothesis():
    hyps = [
        _hyp(Technology.WCDMA, 2140.0e6, 5e6, tier=0),
        _hyp(Technology.LTE, 2140.0e6, 20e6, tier=1),
    ]
    bw = dispatch.bandwidth_for_candidate(hyps, "wcdma", 2140.0e6)
    assert bw == 5e6


def test_bandwidth_for_candidate_none_when_stage_b_never_proposed_it():
    hyps = [_hyp(Technology.LTE, 1840e6, 20e6)]
    assert dispatch.bandwidth_for_candidate(hyps, "wcdma", 2140.0e6) is None


# ---------------------------------------------------------------------------
# The three outcome kinds
# ---------------------------------------------------------------------------


def test_energy_no_match_finding_carries_bandwidth_and_level():
    f = dispatch.energy_no_match_finding(
        timestamp_utc="2026-08-27T10:00:00Z", centre_hz=900e6,
        classifier_outcome="unclassified", tile_index=3,
        block_low_hz=899e6, block_high_hz=901e6, peak_over_floor_db=8.4,
    )
    assert f.outcome is SurveyOutcome.ENERGY_NO_MATCH
    assert f.technology is None
    assert f.occupied_bandwidth_hz == 2e6
    assert f.peak_over_floor_db == 8.4
    assert f.classifier_outcome == "unclassified"


def test_ambiguous_also_collapses_to_energy_no_match_but_says_so():
    f = dispatch.energy_no_match_finding(
        timestamp_utc="2026-08-27T10:00:00Z", centre_hz=900e6,
        classifier_outcome="ambiguous",
    )
    assert f.outcome is SurveyOutcome.ENERGY_NO_MATCH
    assert f.classifier_outcome == "ambiguous"


def test_decode_failed_finding_carries_the_quantified_margin_and_never_none_technology():
    f = dispatch.decode_failed_finding(
        timestamp_utc="2026-08-27T10:00:00Z", centre_hz=2140.0e6,
        technology="wcdma", surrogate_margin_db=7.9,
        runner_up="nr", runner_up_margin_db=1.1,
    )
    assert f.outcome is SurveyOutcome.DECODE_FAILED
    assert f.technology == "wcdma"
    assert f.surrogate_margin_db == 7.9
    assert f.runner_up == "nr"


def test_a_decode_failure_is_never_recorded_as_energy_no_match():
    """decode_failed_finding always sets `technology`; the model itself
    (SurveyFinding.__post_init__) refuses energy_no_match with one."""
    f = dispatch.decode_failed_finding(
        timestamp_utc="t", centre_hz=1e9, technology="nr", surrogate_margin_db=None,
    )
    assert f.outcome is not SurveyOutcome.ENERGY_NO_MATCH
    assert f.technology == "nr"


def test_no_decoder_registered_becomes_a_decode_failed_finding_with_the_reason_in_detail(fake_wcdma_plugin):
    """The dispatch driver's job for an NR-classified candidate: catch
    NoDecoderRegistered and still produce a finding, not silence."""
    registry._REGISTRY.pop("nr", None)
    try:
        dispatch.plan_recapture("nr", bandwidth_hz=15.36e6)
        raised = None
    except dispatch.NoDecoderRegistered as exc:
        raised = exc
    assert raised is not None
    f = dispatch.decode_failed_finding(
        timestamp_utc="2026-08-27T10:00:00Z", centre_hz=2659.35e6,
        technology="nr", surrogate_margin_db=6.1,
        detail={"dispatch_error": str(raised)},
    )
    assert f.outcome is SurveyOutcome.DECODE_FAILED
    assert "dispatch_error" in f.detail


def test_findings_for_reports_is_one_per_report_no_argmax(fake_wcdma_plugin):
    reports = [
        _report(pci=103, source="sigmf:cap_a"),
        _report(pci=238, source="sigmf:cap_a"),
        _report(pci=410, source="sigmf:cap_a"),
    ]
    pairs = dispatch.findings_for_reports(
        reports, tile_index=7, surrogate_margin_db=9.2,
        runner_up="nr", runner_up_margin_db=1.0,
    )
    assert len(pairs) == 3
    assert {r.pci for _, r in pairs} == {103, 238, 410}
    assert all(f.outcome is SurveyOutcome.PARTIAL for f, _ in pairs)
    assert all(f.technology == "wcdma" for f, _ in pairs)
    assert all(f.tile_index == 7 for f, _ in pairs)


def test_findings_for_reports_maps_confidence_to_outcome_per_report():
    reports = [_report(confidence="decoded", cell_id="0x0000101", plmn=Plmn(mcc="001", mnc="07"))]
    pairs = dispatch.findings_for_reports(
        reports, tile_index=None, surrogate_margin_db=10.0,
        runner_up=None, runner_up_margin_db=None,
    )
    (finding, report) = pairs[0]
    assert finding.outcome is SurveyOutcome.DECODED


def test_findings_for_reports_empty_list_is_a_no_op():
    assert dispatch.findings_for_reports(
        [], tile_index=None, surrogate_margin_db=None, runner_up=None, runner_up_margin_db=None,
    ) == []
