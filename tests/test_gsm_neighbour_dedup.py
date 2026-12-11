# SPDX-License-Identifier: AGPL-3.0-or-later
"""GSM neighbour dedup (tools/survey_dispatch_capture.py).

Orchestration only -- no RF/DSP decision is taken here and no threshold is
touched. The measurement that motivates it is in the module's own comment
block: in a full survey sweep, 6 of 16 GSM dispatches came back
`unverified` exactly one 200 kHz ARFCN step from a channel that decoded, each
costing its own 10 s capture.

The rule under test: group classified GSM rows into runs of adjacent ARFCNs,
dispatch in descending surrogate margin, and once a member reaches
`confidence == "decoded"` skip its immediate +/-200 kHz neighbours **only if
their margin is lower**. Nothing is skipped for a member that only reached
`partial` or `unverified`, and nothing is ever dropped silently.
"""

from __future__ import annotations

from cellscan.model.gsm_constants import CHANNEL_SPACING_HZ
from cellscan.survey.dispatch import neighbour_skipped_finding
from cellscan.model.survey_finding import SurveyOutcome
from tools.survey_dispatch_capture import (
    _decoded_identity,
    _gsm_neighbour_runs,
    _is_adjacent,
    _margin_of,
    gsm_run_order,
    gsm_skip_decision,
)


def _row(centre_hz: float, margin_db: float | None = 10.0, capture_index: int = 0) -> dict:
    return {
        "technology": "gsm",
        "centre_hz": centre_hz,
        "margin_db": margin_db,
        "capture_index": capture_index,
        "outcome": "classified",
    }


def _decided(centre_hz: float, margin_db: float, cell_id: str = "257-258") -> dict:
    return {"centre_hz": centre_hz, "margin_db": margin_db, "cell_id": cell_id}


# --- run grouping ---------------------------------------------------------

def test_adjacent_arfcns_form_one_run():
    rows = [_row(929.6e6), _row(929.8e6), _row(930.0e6)]
    runs = _gsm_neighbour_runs(rows)
    assert len(runs) == 1
    assert [r["centre_hz"] for r in runs[0]] == [929.6e6, 929.8e6, 930.0e6]


def test_a_gap_of_more_than_one_channel_splits_the_run():
    # 929.6 and 930.4 are four ARFCN steps apart: two separate runs.
    runs = _gsm_neighbour_runs([_row(929.6e6), _row(930.4e6)])
    assert len(runs) == 2


def test_isolated_candidate_is_a_run_of_one():
    runs = _gsm_neighbour_runs([_row(954.8e6)])
    assert runs == [[_row(954.8e6)]]


def test_runs_are_grouped_regardless_of_input_order():
    rows = [_row(930.0e6), _row(929.6e6), _row(929.8e6)]
    runs = _gsm_neighbour_runs(rows)
    assert len(runs) == 1
    assert [r["centre_hz"] for r in runs[0]] == [929.6e6, 929.8e6, 930.0e6]


def test_float_rounding_does_not_break_a_run():
    # A centre carried through Stage B/C as a float must still find its
    # neighbour; the half-step tolerance is what guarantees that.
    runs = _gsm_neighbour_runs([_row(929_600_000.0), _row(929_800_000.4)])
    assert len(runs) == 1


# --- ordering -------------------------------------------------------------

def test_run_is_dispatched_in_descending_margin():
    run = [_row(929.6e6, 12.0), _row(929.8e6, 11.0), _row(930.2e6, 13.0)]
    order = [r["centre_hz"] for r in gsm_run_order(run)]
    assert order == [930.2e6, 929.6e6, 929.8e6]


def test_ordering_is_deterministic_on_a_margin_tie():
    run = [_row(930.0e6, 9.0), _row(929.8e6, 9.0)]
    assert [r["centre_hz"] for r in gsm_run_order(run)] == [929.8e6, 930.0e6]


def test_row_without_a_margin_sorts_last():
    run = [_row(929.8e6, None), _row(929.6e6, 3.0)]
    assert [r["centre_hz"] for r in gsm_run_order(run)] == [929.6e6, 929.8e6]
    assert _margin_of(_row(929.8e6, None)) == float("-inf")


# --- the skip decision ----------------------------------------------------

def test_lower_margin_neighbour_of_a_decoded_channel_is_skipped():
    row = _row(930.0e6, 12.5)
    blocker = gsm_skip_decision(row, [_decided(930.2e6, 13.0)])
    assert blocker is not None
    assert blocker["centre_hz"] == 930.2e6


def test_higher_margin_neighbour_is_still_dispatched():
    # A stronger synthetic candidate remains eligible for dispatch.
    row = _row(929.6e6, 12.0)
    assert gsm_skip_decision(row, [_decided(929.8e6, 11.0)]) is None


def test_equal_margin_is_dispatched_not_skipped():
    row = _row(930.0e6, 12.0)
    assert gsm_skip_decision(row, [_decided(930.2e6, 12.0)]) is None


def test_non_adjacent_decoded_channel_never_suppresses():
    # A decoded channel far outside the adjacency range does not suppress a candidate.
    row = _row(954.8e6, 8.25)
    assert gsm_skip_decision(row, [_decided(958.4e6, 13.75)]) is None


def test_two_steps_away_is_not_an_immediate_neighbour():
    row = _row(929.6e6, 5.0)
    assert gsm_skip_decision(row, [_decided(930.0e6, 20.0)]) is None


def test_a_row_is_never_its_own_neighbour():
    assert not _is_adjacent(946.4e6, 946.4e6)
    row = _row(946.4e6, 5.0)
    assert gsm_skip_decision(row, [_decided(946.4e6, 20.0)]) is None


def test_partial_and_unverified_members_suppress_nothing():
    # `decided` only ever holds members that reached `decoded`; this asserts
    # the contract from the caller's side -- an empty `decided` skips nothing.
    row = _row(930.0e6, 1.0)
    assert gsm_skip_decision(row, []) is None


def test_strongest_blocker_is_reported_when_both_neighbours_decoded():
    row = _row(929.8e6, 5.0)
    blocker = gsm_skip_decision(
        row, [_decided(929.6e6, 9.0, "a"), _decided(930.0e6, 14.0, "b")]
    )
    assert blocker["cell_id"] == "b"


def test_decided_entry_without_a_margin_suppresses_nothing():
    row = _row(930.0e6, 5.0)
    assert gsm_skip_decision(row, [_decided(930.2e6, None)]) is None


# --- the finding a skip produces -----------------------------------------

def test_skipped_row_still_produces_a_quantified_finding():
    finding = neighbour_skipped_finding(
        timestamp_utc="2026-09-20T10:00:00Z",
        centre_hz=930.0e6,
        technology="gsm",
        surrogate_margin_db=12.5,
        decided_by_centre_hz=930.2e6,
        decided_by_margin_db=13.0,
        decided_by_cell_id="257-259",
        spacing_hz=CHANNEL_SPACING_HZ,
    )
    # Classified, so never energy_no_match -- the classifier did match.
    assert finding.outcome is SurveyOutcome.DECODE_FAILED
    assert finding.technology == "gsm"
    assert finding.classifier_outcome == "classified"
    assert finding.surrogate_margin_db == 12.5
    # No capture was taken, so there are no bytes to cite.
    assert finding.source is None
    skipped = finding.detail["skipped"]
    assert skipped["reason"] == "adjacent_channel_decoded"
    assert skipped["no_capture_taken"] is True
    assert skipped["decided_by_centre_hz"] == 930.2e6
    assert skipped["decided_by_cell_id"] == "257-259"
    assert skipped["spacing_hz"] == CHANNEL_SPACING_HZ


# --- reading the decode result back --------------------------------------

class _Report:
    def __init__(self, confidence, cell_id):
        self.confidence = confidence
        self.cell_id = cell_id


def test_decoded_identity_reads_a_full_decode():
    pairs = [(object(), _Report("decoded", "257-258"))]
    assert _decoded_identity(pairs) == "257-258"


def test_decoded_identity_ignores_partial_and_unverified():
    pairs = [
        (object(), _Report("partial", None)),
        (object(), _Report("unverified", None)),
    ]
    assert _decoded_identity(pairs) is None


def test_decoded_identity_ignores_findings_with_no_report():
    assert _decoded_identity([(object(), None)]) is None


# --- end to end over a synthetic sweep pattern -------------------------

def test_replays_the_synthetic_sweep_pattern():
    """Four synthetic adjacent GSM channels with assigned dispatch outcomes. One of the four captures is saved; the two that the
    rule deliberately does not save are the unverified 929.6 MHz (a *higher*
    margin than its decoded neighbour) and the decoded 929.8 MHz itself."""
    outcomes = {
        930.2e6: ("decoded", "257-259"),
        930.0e6: ("unverified", None),
        929.6e6: ("unverified", None),
        929.8e6: ("decoded", "257-260"),
    }
    run = [
        _row(929.6e6, 12.0), _row(929.8e6, 11.0),
        _row(930.0e6, 12.5), _row(930.2e6, 13.0),
    ]
    decided: list[dict] = []
    dispatched: list[float] = []
    skipped: list[float] = []
    for row in gsm_run_order(run):
        if gsm_skip_decision(row, decided) is not None:
            skipped.append(row["centre_hz"])
            continue
        dispatched.append(row["centre_hz"])
        confidence, cell_id = outcomes[row["centre_hz"]]
        if confidence == "decoded":
            decided.append(_decided(row["centre_hz"], _margin_of(row), cell_id))

    assert skipped == [930.0e6]
    assert sorted(dispatched) == [929.6e6, 929.8e6, 930.2e6]
    # Every member is still accounted for: nothing vanished.
    assert len(skipped) + len(dispatched) == len(run)
