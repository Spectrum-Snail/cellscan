# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage D -- sweeps, survey findings, and the five outcome states.

No hardware, no DSP: pure SQLite plus record fixtures. docs/ARCHITECTURE.md
D21/D22, docs/REPORTING.md §8, docs/SURVEY.md §5.
"""

from __future__ import annotations

import pytest

from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.model.survey_finding import (
    CELL_REPORT_CONFIDENCES,
    Sweep,
    SurveyFinding,
    SurveyOutcome,
    outcome_for_confidence,
)
from cellscan.store import (
    Location,
    compare_sweeps,
    findings_for_sweep,
    finish_sweep,
    get_sweep,
    import_finding,
    list_sweeps,
    open_store,
    outcome_counts,
    start_sweep,
)

TILE_PLAN = [
    {"index": 0, "centre_hz": 935_000_000, "passband_hz": 49_192_960.0},
    {"index": 1, "centre_hz": 974_360_000, "passband_hz": 49_192_960.0},
]


def _sweep(sweep_id: str = "M15SD", **overrides) -> Sweep:
    base = dict(
        sweep_id=sweep_id,
        started_utc="2026-08-27T09:00:00Z",
        lat=0.125,
        lon=-130.875,
        location_label="test site",
        location_source="manual",
        tile_plan=TILE_PLAN,
    )
    base.update(overrides)
    return Sweep(**base)


def _report(**overrides) -> CellReport:
    base = dict(
        schema_version=SCHEMA_VERSION,
        technology="lte",
        timestamp_utc="2026-08-27T09:01:00Z",
        centre_freq_hz=1840000000.0,
        bandwidth_hz=15000000.0,
        arfcn=1550,
        band=3,
        cell_id="0x0000101",
        pci=7,
        plmn=Plmn(mcc="001", mnc="07"),
        tac_lac=1,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="srsran_4g@test",
        source="sigmf:cap1",
        confidence="decoded",
        extra={},
    )
    base.update(overrides)
    return CellReport(**base)


def _finding(outcome: SurveyOutcome, **overrides) -> SurveyFinding:
    base = dict(
        outcome=outcome,
        timestamp_utc="2026-08-27T09:01:00Z",
        centre_freq_hz=1840000000.0,
        technology=None if outcome is SurveyOutcome.ENERGY_NO_MATCH else "lte",
        tile_index=1,
        block_low_hz=1845e6,
        block_high_hz=1860e6,
        occupied_bandwidth_hz=13.5e6,
        peak_over_floor_db=21.4,
    )
    base.update(overrides)
    return SurveyFinding(**base)


def _store(tmp_path, sweep_id: str = "M15SD"):
    conn = open_store(tmp_path / "store.sqlite3")
    start_sweep(conn, _sweep(sweep_id))
    return conn


# ---------------------------------------------------------------------------
# The outcome model itself
# ---------------------------------------------------------------------------


def test_five_states_and_only_five():
    assert [o.value for o in SurveyOutcome] == [
        "decoded", "partial", "unverified", "energy_no_match", "decode_failed",
    ]


def test_the_two_new_states_are_distinct_from_unverified_and_each_other():
    new = {SurveyOutcome.ENERGY_NO_MATCH, SurveyOutcome.DECODE_FAILED}
    assert len(new) == 2
    assert SurveyOutcome.UNVERIFIED not in new
    assert all(o.is_survey_only for o in new)
    assert SurveyOutcome.UNVERIFIED.has_cell_report


def test_cell_report_confidences_map_onto_outcomes_and_nothing_else_does():
    for confidence in CELL_REPORT_CONFIDENCES:
        assert outcome_for_confidence(confidence).value == confidence
    for bad in ("energy_no_match", "decode_failed", "", "DECODED"):
        with pytest.raises(ValueError):
            outcome_for_confidence(bad)


def test_energy_no_match_cannot_carry_a_technology():
    with pytest.raises(ValueError):
        SurveyFinding(
            outcome=SurveyOutcome.ENERGY_NO_MATCH,
            timestamp_utc="2026-08-27T09:00:00Z",
            centre_freq_hz=1e9,
            technology="lte",
        )


def test_decode_failed_requires_a_technology():
    with pytest.raises(ValueError):
        SurveyFinding(
            outcome=SurveyOutcome.DECODE_FAILED,
            timestamp_utc="2026-08-27T09:00:00Z",
            centre_freq_hz=1e9,
            technology=None,
        )


def test_finding_round_trips_through_dict():
    f = _finding(SurveyOutcome.DECODE_FAILED, surrogate_margin_db=8.2, runner_up="nr")
    assert SurveyFinding.from_dict(f.to_dict()) == f


def test_plugin_contract_schema_version_is_untouched():
    """M15 Stage D changes no plugin-emitted field. PLUGIN_CONTRACT.md is frozen."""
    assert SCHEMA_VERSION == "1.0"
    assert set(CellReport.__dataclass_fields__) == {
        "schema_version", "technology", "timestamp_utc", "centre_freq_hz", "bandwidth_hz",
        "arfcn", "band", "cell_id", "pci", "plmn", "tac_lac", "rssi_dbm", "rsrp_dbm",
        "rsrq_db", "snr_db", "decoder", "source", "confidence", "extra",
    }


# ---------------------------------------------------------------------------
# Sweeps as first-class objects (D22)
# ---------------------------------------------------------------------------


def test_sweep_records_identity_time_location_and_tile_plan(tmp_path):
    conn = _store(tmp_path)
    row = get_sweep(conn, "M15SD")
    assert row["sweep_id"] == "M15SD"
    assert row["started_utc"] == "2026-08-27T09:00:00Z"
    assert (row["lat"], row["lon"]) == (0.125, -130.875)
    assert row["location_label"] == "test site"
    assert row["location_source"] == "manual"
    assert row["tile_count"] == 2
    assert row["tile_plan_fingerprint"] == _sweep().tile_plan_fingerprint
    finish_sweep(conn, "M15SD", "2026-08-27T09:20:00Z")
    assert get_sweep(conn, "M15SD")["finished_utc"] == "2026-08-27T09:20:00Z"


def test_start_sweep_is_idempotent_so_a_resume_does_not_mint_a_second_run(tmp_path):
    conn = _store(tmp_path)
    again = start_sweep(conn, _sweep())
    assert again == get_sweep(conn, "M15SD")["id"]
    assert len(list_sweeps(conn)) == 1


def test_tile_plan_fingerprint_differs_when_the_plan_does():
    other = _sweep(tile_plan=TILE_PLAN[:1])
    assert other.tile_plan_fingerprint != _sweep().tile_plan_fingerprint


def test_finding_needs_a_sweep(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    with pytest.raises(ValueError):
        import_finding(conn, "nonexistent", _finding(SurveyOutcome.ENERGY_NO_MATCH))


# ---------------------------------------------------------------------------
# Storable and queryable, in all five states
# ---------------------------------------------------------------------------


def test_all_five_states_store_and_query(tmp_path):
    conn = _store(tmp_path)
    for confidence in CELL_REPORT_CONFIDENCES:
        report = _report(
            confidence=confidence,
            source=f"sigmf:{confidence}",
            cell_id="0x0000101" if confidence == "decoded" else None,
            pci=None if confidence == "unverified" else 7,
            plmn=Plmn(mcc="001", mnc="07") if confidence == "decoded" else None,
        )
        import_finding(
            conn, "M15SD",
            _finding(outcome_for_confidence(confidence), centre_freq_hz=report.centre_freq_hz),
            report,
        )
    import_finding(conn, "M15SD", _finding(SurveyOutcome.ENERGY_NO_MATCH, centre_freq_hz=2.1e9))
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.DECODE_FAILED, centre_freq_hz=2.14e9,
                 technology="wcdma", surrogate_margin_db=7.9),
    )

    counts = outcome_counts(conn, "M15SD")
    assert counts == {
        "decoded": 1, "partial": 1, "unverified": 1,
        "energy_no_match": 1, "decode_failed": 1,
    }
    for outcome in SurveyOutcome:
        assert len(findings_for_sweep(conn, "M15SD", outcome)) == 1


def test_outcome_counts_report_all_five_states_even_when_empty(tmp_path):
    conn = _store(tmp_path)
    assert outcome_counts(conn, "M15SD") == {o.value: 0 for o in SurveyOutcome}


def test_decode_failed_carries_the_quantified_margin(tmp_path):
    conn = _store(tmp_path)
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.DECODE_FAILED, technology="wcdma",
                 surrogate_margin_db=7.9, classifier_outcome="classified",
                 runner_up="nr", runner_up_margin_db=1.2),
    )
    row = findings_for_sweep(conn, "M15SD", SurveyOutcome.DECODE_FAILED)[0]
    assert row["surrogate_margin_db"] == 7.9
    assert row["runner_up"] == "nr"
    assert row["technology"] == "wcdma"


def test_energy_no_match_carries_bandwidth_and_level_above_the_floor(tmp_path):
    conn = _store(tmp_path)
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.ENERGY_NO_MATCH, classifier_outcome="unclassified"),
    )
    row = findings_for_sweep(conn, "M15SD", SurveyOutcome.ENERGY_NO_MATCH)[0]
    assert row["occupied_bandwidth_hz"] == 13.5e6
    assert row["peak_over_floor_db"] == 21.4
    assert row["technology"] is None


def test_outcome_and_report_must_agree(tmp_path):
    conn = _store(tmp_path)
    with pytest.raises(ValueError):  # decoded outcome, no report
        import_finding(conn, "M15SD", _finding(SurveyOutcome.DECODED))
    with pytest.raises(ValueError):  # survey-only outcome, report supplied
        import_finding(conn, "M15SD", _finding(SurveyOutcome.ENERGY_NO_MATCH), _report())
    with pytest.raises(ValueError):  # confidence disagrees with outcome
        import_finding(conn, "M15SD", _finding(SurveyOutcome.PARTIAL), _report(confidence="decoded"))


def test_finding_import_is_idempotent_within_a_sweep(tmp_path):
    conn = _store(tmp_path)
    f = _finding(SurveyOutcome.ENERGY_NO_MATCH)
    first = import_finding(conn, "M15SD", f)
    second = import_finding(conn, "M15SD", f)
    assert first.finding_created is True
    assert second.finding_created is False
    assert second.finding_row_id == first.finding_row_id
    assert len(findings_for_sweep(conn, "M15SD")) == 1


def test_a_second_sweep_of_the_same_frequency_is_a_second_finding(tmp_path):
    conn = _store(tmp_path)
    start_sweep(conn, _sweep("M15SD2", started_utc="2026-08-28T09:00:00Z"))
    f = _finding(SurveyOutcome.ENERGY_NO_MATCH)
    import_finding(conn, "M15SD", f)
    import_finding(conn, "M15SD2", f)
    assert len(findings_for_sweep(conn, "M15SD")) == 1
    assert len(findings_for_sweep(conn, "M15SD2")) == 1
    assert conn.execute("SELECT COUNT(*) FROM survey_findings").fetchone()[0] == 2


# ---------------------------------------------------------------------------
# Fan-out: one tile -> many candidates -> many cells
# ---------------------------------------------------------------------------


def test_one_tile_fans_out_to_many_candidates_to_many_cells(tmp_path):
    """docs/WCDMA_DECODER.md §6 item 1: a capture yields several cells, so one
    candidate produces several CellReports and each is stored independently.
    No argmax, no second key."""
    conn = _store(tmp_path)
    # Two candidates from one tile; the WCDMA one carries three cells.
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.ENERGY_NO_MATCH, tile_index=4, centre_freq_hz=1815.07e6),
    )
    for psc in (103, 238, 410):
        report = _report(
            technology="wcdma", centre_freq_hz=2140.0e6, bandwidth_hz=5e6,
            cell_id=None, plmn=None, tac_lac=None, pci=psc, band=1, arfcn=10700,
            confidence="partial", source="sigmf:wcdma_cap",
            extra={"identifier_kind": "primary_scrambling_code"},
        )
        import_finding(
            conn, "M15SD",
            _finding(SurveyOutcome.PARTIAL, tile_index=4, centre_freq_hz=2140.0e6,
                     technology="wcdma", source="sigmf:wcdma_cap"),
            report,
        )

    findings = findings_for_sweep(conn, "M15SD")
    assert len(findings) == 4
    tile_4 = [f for f in findings if f["tile_index"] == 4]
    assert len(tile_4) == 4
    # three cells, one per scrambling code, all on one carrier
    pscs = {r["pci"] for r in conn.execute("SELECT pci FROM cells WHERE technology = 'wcdma'")}
    assert pscs == {103, 238, 410}
    refs = {f["cell_ref"] for f in findings if f["technology"] == "wcdma"}
    assert len(refs) == 3 and None not in refs


def test_fan_out_uses_no_second_deduplication_mechanism(tmp_path):
    """The same three cells seen in a second sweep add observations and
    findings, not cells -- REPORTING.md §2's key ladder, untouched."""
    conn = _store(tmp_path)
    start_sweep(conn, _sweep("M15SD2", started_utc="2026-08-28T09:00:00Z"))

    def sight(sweep_id: str, stamp: str, source: str) -> None:
        for psc in (103, 238, 410):
            report = _report(
                technology="wcdma", centre_freq_hz=2140.0e6, cell_id=None, plmn=None,
                tac_lac=None, pci=psc, confidence="partial", source=source,
                timestamp_utc=stamp,
            )
            import_finding(
                conn, sweep_id,
                _finding(SurveyOutcome.PARTIAL, centre_freq_hz=2140.0e6,
                         technology="wcdma", timestamp_utc=stamp, source=source),
                report,
            )

    sight("M15SD", "2026-08-27T09:01:00Z", "sigmf:a")
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 3
    sight("M15SD2", "2026-08-28T09:01:00Z", "sigmf:b")
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 6
    assert conn.execute("SELECT COUNT(*) FROM survey_findings").fetchone()[0] == 6


def test_a_survey_finding_promotes_a_weak_key_exactly_as_the_cli_path_does(tmp_path):
    conn = _store(tmp_path)
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.PARTIAL, source="sigmf:a"),
        _report(confidence="partial", cell_id=None, plmn=None, source="sigmf:a"),
    )
    assert conn.execute("SELECT key_kind FROM cells").fetchone()[0] == "freq_pci"
    result = import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.DECODED, source="sigmf:b", timestamp_utc="2026-08-27T09:05:00Z"),
        _report(source="sigmf:b", timestamp_utc="2026-08-27T09:05:00Z"),
    )
    assert result.cell_promoted is True
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1
    assert conn.execute("SELECT key_kind FROM cells").fetchone()[0] == "cell_id"


# ---------------------------------------------------------------------------
# The phantom-cell rule, against survey-shaped input (REPORTING.md §2 rule 4)
# ---------------------------------------------------------------------------


def test_a_finding_with_no_technology_has_no_cell_and_no_observation(tmp_path):
    conn = _store(tmp_path)
    result = import_finding(conn, "M15SD", _finding(SurveyOutcome.ENERGY_NO_MATCH))
    assert result.cell_row_id is None
    assert result.observation_row_id is None
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0
    row = findings_for_sweep(conn, "M15SD")[0]
    assert row["cell_ref"] is None and row["observation_ref"] is None


def test_a_decode_failed_finding_has_no_cell_row_either(tmp_path):
    conn = _store(tmp_path)
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.DECODE_FAILED, technology="nr", surrogate_margin_db=6.1),
    )
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0


def test_a_survey_sized_pile_of_unmatched_candidates_mints_no_cells(tmp_path):
    """The volume case M9 item 1 could not exercise. A real sweep proposes
    hundreds of candidates and classifies most of them as nothing; every one of
    those must leave the `cells` table exactly where it found it."""
    conn = _store(tmp_path)
    start_sweep(conn, _sweep("M15SD2", started_utc="2026-08-28T09:00:00Z"))
    for sweep_id, stamp in (("M15SD", "2026-08-27T09:01:00Z"), ("M15SD2", "2026-08-28T09:01:00Z")):
        for tile in range(28):
            for step in range(20):
                centre = 800e6 + tile * 39.36e6 + step * 100e3
                import_finding(
                    conn, sweep_id,
                    _finding(SurveyOutcome.ENERGY_NO_MATCH, tile_index=tile,
                             centre_freq_hz=centre, timestamp_utc=stamp,
                             source=f"sigmf:tile{tile}_{sweep_id}"),
                )
    assert conn.execute("SELECT COUNT(*) FROM survey_findings").fetchone()[0] == 28 * 20 * 2
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0


def test_unverified_survey_reports_still_produce_observations_but_no_cells(tmp_path):
    """`unverified` is the *third* state, not one of the new two: a technology
    was assumed and a decoder ran, so REPORTING.md §2 rule 4's original wording
    applies -- an observation against the frequency, no cell row -- and repeats
    across differently-named captures still mint nothing."""
    conn = _store(tmp_path)
    for n in range(30):
        report = _report(
            confidence="unverified", cell_id=None, pci=None, plmn=None, tac_lac=None,
            centre_freq_hz=799.9e6 + n * 1e6, source=f"sigmf:cap_{n}",
        )
        result = import_finding(
            conn, "M15SD",
            _finding(SurveyOutcome.UNVERIFIED, centre_freq_hz=report.centre_freq_hz,
                     source=report.source),
            report,
        )
        assert result.cell_row_id is None
        assert result.observation_row_id is not None
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 30
    assert all(f["cell_ref"] is None for f in findings_for_sweep(conn, "M15SD"))


def test_mixed_survey_pile_creates_cells_only_where_a_cell_was_found(tmp_path):
    conn = _store(tmp_path)
    for n in range(50):
        import_finding(
            conn, "M15SD",
            _finding(SurveyOutcome.ENERGY_NO_MATCH, centre_freq_hz=900e6 + n * 200e3),
        )
    for n in range(10):
        import_finding(
            conn, "M15SD",
            _finding(SurveyOutcome.DECODE_FAILED, centre_freq_hz=1800e6 + n * 200e3,
                     technology="nr", surrogate_margin_db=5.0 + n),
        )
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.DECODED, centre_freq_hz=1840e6),
        _report(),
    )
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM survey_findings").fetchone()[0] == 61


# ---------------------------------------------------------------------------
# Comparing two sweeps
# ---------------------------------------------------------------------------


def test_compare_sweeps(tmp_path):
    conn = _store(tmp_path)
    start_sweep(conn, _sweep("M15SD2", started_utc="2026-08-28T09:00:00Z"))
    import_finding(conn, "M15SD", _finding(SurveyOutcome.ENERGY_NO_MATCH, centre_freq_hz=900e6))
    import_finding(conn, "M15SD", _finding(SurveyOutcome.ENERGY_NO_MATCH, centre_freq_hz=910e6))
    import_finding(conn, "M15SD2", _finding(SurveyOutcome.ENERGY_NO_MATCH, centre_freq_hz=900e6))
    import_finding(
        conn, "M15SD2",
        _finding(SurveyOutcome.DECODE_FAILED, centre_freq_hz=920e6, technology="nr"),
    )
    diff = compare_sweeps(conn, "M15SD", "M15SD2")
    assert diff["same_tile_plan"] is True
    assert diff["unchanged"] == [(900_000_000, None)]
    assert diff["only_in_a"] == [(910_000_000, None)]
    assert diff["only_in_b"] == [(920_000_000, "nr")]
    assert diff["changed"] == []


def test_compare_sweeps_preserves_all_outcomes_on_a_shared_carrier(tmp_path):
    conn = _store(tmp_path, "before")
    for sweep in ("after", "reordered", "fewer"):
        start_sweep(conn, _sweep(sweep))

    failed = _finding(SurveyOutcome.DECODE_FAILED)
    decoded = _finding(SurveyOutcome.DECODED)
    reports = [_report(), _report(cell_id="0x0000102", pci=8)]
    for sweep in ("before", "after", "reordered"):
        if sweep == "before":
            import_finding(conn, sweep, failed)
        for report in reports:
            import_finding(conn, sweep, decoded, report)
        if sweep == "reordered":
            import_finding(conn, sweep, failed)
    import_finding(conn, "fewer", decoded, reports[0])

    key = (round(decoded.centre_freq_hz), decoded.technology)
    assert compare_sweeps(conn, "before", "reordered")["unchanged"] == [key]
    assert compare_sweeps(conn, "before", "after")["changed"] == [
        (key, ("decode_failed", "decoded", "decoded"), ("decoded", "decoded"))
    ]
    assert compare_sweeps(conn, "after", "fewer")["changed"] == [
        (key, ("decoded", "decoded"), "decoded")
    ]


def test_compare_sweeps_flags_a_different_tile_plan(tmp_path):
    conn = _store(tmp_path)
    start_sweep(conn, _sweep("M15SD3", tile_plan=TILE_PLAN[:1]))
    assert compare_sweeps(conn, "M15SD", "M15SD3")["same_tile_plan"] is False


def test_compare_sweeps_reports_a_changed_outcome(tmp_path):
    conn = _store(tmp_path)
    start_sweep(conn, _sweep("M15SD2", started_utc="2026-08-28T09:00:00Z"))
    import_finding(
        conn, "M15SD",
        _finding(SurveyOutcome.DECODE_FAILED, centre_freq_hz=2140.0e6, technology="wcdma"),
    )
    import_finding(
        conn, "M15SD2",
        _finding(SurveyOutcome.PARTIAL, centre_freq_hz=2140.0e6, technology="wcdma",
                 timestamp_utc="2026-08-28T09:01:00Z", source="sigmf:b"),
        _report(technology="wcdma", centre_freq_hz=2140.0e6, cell_id=None, plmn=None,
                tac_lac=None, pci=103, confidence="partial", source="sigmf:b",
                timestamp_utc="2026-08-28T09:01:00Z"),
    )
    diff = compare_sweeps(conn, "M15SD", "M15SD2")
    assert diff["changed"] == [((2_140_000_000, "wcdma"), "decode_failed", "partial")]


def test_location_flows_from_the_sweep_run_to_the_observation(tmp_path):
    conn = _store(tmp_path)
    import_finding(
        conn, "M15SD", _finding(SurveyOutcome.DECODED), _report(),
        Location(lat=0.125, lon=-130.875, label="test site", source="manual"),
    )
    row = conn.execute("SELECT lat, lon, location_label, location_source FROM observations").fetchone()
    assert (row["lat"], row["lon"], row["location_label"], row["location_source"]) == (
        0.125, -130.875, "test site", "manual",
    )


# ---------------------------------------------------------------------------
# Migration -- the schema change is additive, and must stay so
# ---------------------------------------------------------------------------


def _post_m9_store_without_survey_tables(path):
    """A database written by the M9-era code: current `cells`/`observations`,
    no `sweeps` and no `survey_findings`."""
    import sqlite3

    from cellscan.store import _SCHEMA

    head = _SCHEMA.split("-- M15 Stage D")[0]
    conn = sqlite3.connect(path)
    conn.executescript(head)
    conn.execute(
        "INSERT INTO cells (id, technology, key_kind, weak_key, centre_freq_hz, pci, "
        "first_seen, last_seen) VALUES (1, 'lte', 'freq_pci', 'lte|1840000000|7', "
        "1840000000.0, 7, 't1', 't1')"
    )
    conn.execute(
        "INSERT INTO observations (id, cell_ref, observation_key, schema_version, technology, "
        "timestamp_utc, centre_freq_hz, decoder, source, confidence, extra) VALUES "
        "(1, 1, 'obs1', '1.0', 'lte', 't1', 1840000000.0, 'd', 's1', 'partial', '{}')"
    )
    conn.execute(
        "INSERT INTO observations (id, cell_ref, observation_key, schema_version, technology, "
        "timestamp_utc, centre_freq_hz, decoder, source, confidence, extra) VALUES "
        "(2, NULL, 'obs2', '1.0', 'lte', 't2', 763000000.0, 'd', 's2', 'unverified', '{}')"
    )
    conn.commit()
    conn.close()


def test_pre_stage_d_store_gains_the_survey_tables_without_touching_a_row(tmp_path):
    db = tmp_path / "pre_d.sqlite3"
    _post_m9_store_without_survey_tables(db)

    import sqlite3

    probe = sqlite3.connect(db)
    before = {
        "cells": probe.execute("SELECT COUNT(*) FROM cells").fetchone()[0],
        "observations": probe.execute("SELECT COUNT(*) FROM observations").fetchone()[0],
    }
    tables_before = {
        r[0] for r in probe.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    probe.close()
    assert "sweeps" not in tables_before and "survey_findings" not in tables_before

    conn = open_store(db)
    after = {
        "cells": conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0],
        "observations": conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0],
    }
    assert after == before
    tables_after = {
        r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"sweeps", "survey_findings"} <= tables_after
    # and the new tables are usable straight away
    start_sweep(conn, _sweep())
    import_finding(conn, "M15SD", _finding(SurveyOutcome.ENERGY_NO_MATCH))
    assert len(findings_for_sweep(conn, "M15SD")) == 1
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == before["cells"]


def test_pre_m9_store_migrates_and_gains_survey_tables_pointing_at_the_new_cells(tmp_path):
    """The interaction the ordering in `open_store()` exists for: SQLite
    rewrites foreign-key references when a table is renamed, so if
    `survey_findings` were created before `_migrate_phantom_cells()` renamed
    `cells`, its FK would end up pointing at `cells_old_phantom_migration`."""
    import sqlite3

    db = tmp_path / "pre_m9.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE cells (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            technology TEXT NOT NULL, key_kind TEXT NOT NULL,
            strong_key TEXT, weak_key TEXT, source_key TEXT,
            plmn_mcc TEXT, plmn_mnc TEXT, cell_id TEXT,
            enb_id INTEGER, cell_sector_id INTEGER,
            centre_freq_hz REAL, pci INTEGER, band INTEGER, bandwidth_hz REAL,
            arfcn INTEGER, tac_lac INTEGER, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
        );
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cell_ref INTEGER NOT NULL REFERENCES cells(id),
            observation_key TEXT NOT NULL UNIQUE, schema_version TEXT NOT NULL,
            technology TEXT NOT NULL, timestamp_utc TEXT NOT NULL,
            centre_freq_hz REAL NOT NULL, bandwidth_hz REAL, arfcn INTEGER, band INTEGER,
            cell_id TEXT, pci INTEGER, plmn_mcc TEXT, plmn_mnc TEXT, tac_lac INTEGER,
            rssi_dbm REAL, rsrp_dbm REAL, rsrq_db REAL, snr_db REAL,
            decoder TEXT NOT NULL, source TEXT NOT NULL, confidence TEXT NOT NULL,
            extra TEXT NOT NULL, lat REAL, lon REAL, location_label TEXT, location_source TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO cells (id, technology, key_kind, weak_key, centre_freq_hz, pci, "
        "first_seen, last_seen) VALUES (1, 'lte', 'freq_pci', 'lte|1840000000|7', "
        "1840000000.0, 7, 't1', 't1')"
    )
    conn.execute(
        "INSERT INTO cells (id, technology, key_kind, source_key, first_seen, last_seen) "
        "VALUES (2, 'lte', 'source', 'lte|source|sigmf:a|None|None', 't2', 't2')"
    )
    conn.execute(
        "INSERT INTO observations (id, cell_ref, observation_key, schema_version, technology, "
        "timestamp_utc, centre_freq_hz, decoder, source, confidence, extra) VALUES "
        "(1, 1, 'obs1', '1.0', 'lte', 't1', 1840000000.0, 'd', 's1', 'partial', '{}')"
    )
    conn.commit()
    conn.close()

    store = open_store(db)
    sql = store.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'survey_findings'"
    ).fetchone()["sql"]
    assert "cells_old_phantom_migration" not in sql
    assert "REFERENCES cells(id)" in sql
    assert store.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1

    start_sweep(store, _sweep())
    result = import_finding(
        store, "M15SD",
        _finding(SurveyOutcome.PARTIAL, source="sigmf:c"),
        _report(confidence="partial", cell_id=None, plmn=None, source="sigmf:c"),
    )
    # the surviving weak-keyed cell is reused, not duplicated
    assert result.cell_row_id == 1
    assert store.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1


def test_opening_the_store_twice_is_a_no_op(tmp_path):
    db = tmp_path / "twice.sqlite3"
    conn = open_store(db)
    start_sweep(conn, _sweep())
    import_finding(conn, "M15SD", _finding(SurveyOutcome.ENERGY_NO_MATCH))
    conn.close()
    again = open_store(db)
    assert len(findings_for_sweep(again, "M15SD")) == 1
    assert len(list_sweeps(again)) == 1
