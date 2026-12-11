# SPDX-License-Identifier: AGPL-3.0-or-later
"""import_findings_batch(): batched energy_no_match bookkeeping writes.

Orchestration/bookkeeping only -- no RF/DSP decision. Verifies:

* duplicate imports of the same findings create zero duplicate rows and
  counts are unaffected the second time (idempotency preserved, unchanged
  from import_finding()'s own contract);
* a crash mid-batch rolls back only the batch in flight -- prior committed
  batches, and a row written on the separate per-row import_finding() path,
  survive.
"""

from __future__ import annotations

import sqlite3

import pytest

from cellscan.model.survey_finding import SurveyOutcome
from cellscan.store import (
    findings_for_sweep,
    import_finding,
    import_findings_batch,
    open_store,
    start_sweep,
)

from tests.test_survey_store import _finding, _report, _sweep


def _store(tmp_path, sweep_id: str = "BATCH"):
    conn = open_store(tmp_path / "store.sqlite3")
    start_sweep(conn, _sweep(sweep_id))
    return conn


def _energy_findings(n: int, sweep_id_suffix: str = ""):
    return [
        (
            _finding(
                SurveyOutcome.ENERGY_NO_MATCH,
                centre_freq_hz=900e6 + i * 1e6,
                classifier_outcome="unclassified",
            ),
            None,
        )
        for i in range(n)
    ]


def test_batch_import_creates_one_row_per_finding(tmp_path):
    conn = _store(tmp_path)
    pairs = _energy_findings(5)
    results = import_findings_batch(conn, "BATCH", pairs, batch_size=2)
    assert len(results) == 5
    assert all(r.finding_created for r in results)
    rows = findings_for_sweep(conn, "BATCH", SurveyOutcome.ENERGY_NO_MATCH)
    assert len(rows) == 5


def test_duplicate_batch_import_creates_no_duplicate_rows(tmp_path):
    conn = _store(tmp_path)
    pairs = _energy_findings(5)
    import_findings_batch(conn, "BATCH", pairs, batch_size=2)
    results2 = import_findings_batch(conn, "BATCH", pairs, batch_size=2)
    assert all(not r.finding_created for r in results2)
    rows = findings_for_sweep(conn, "BATCH", SurveyOutcome.ENERGY_NO_MATCH)
    assert len(rows) == 5, "re-importing the same findings must not duplicate rows"


def test_crash_mid_batch_rolls_back_only_that_batch(tmp_path, monkeypatch):
    conn = _store(tmp_path)

    # First batch of 2 commits successfully.
    first_batch = _energy_findings(2)
    import_findings_batch(conn, "BATCH", first_batch, batch_size=2)
    assert len(findings_for_sweep(conn, "BATCH")) == 2

    # A hardware-path finding written on the ordinary per-row commit path
    # (import_finding), simulating a classified row that captured/decoded --
    # this must survive regardless of what happens to a later batch.
    hw_finding = _finding(
        SurveyOutcome.ENERGY_NO_MATCH, centre_freq_hz=999e6, classifier_outcome="ambiguous",
    )
    import_finding(conn, "BATCH", hw_finding, None)
    assert len(findings_for_sweep(conn, "BATCH")) == 3

    # A second batch of 3 findings; force _import_finding_row to raise on the
    # third row, so this batch's transaction rolls back entirely.
    from cellscan import store as store_module

    second_batch = _energy_findings(3, sweep_id_suffix="second")
    # Distinguish these from the first batch/hw finding by using fresh centres.
    second_batch = [
        (
            _finding(
                SurveyOutcome.ENERGY_NO_MATCH,
                centre_freq_hz=2000e6 + i * 1e6,
                classifier_outcome="unclassified",
            ),
            None,
        )
        for i in range(3)
    ]

    real_import_row = store_module._import_finding_row
    call_count = {"n": 0}

    def _flaky(conn_, sweep_id, finding, report, location):
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise RuntimeError("simulated crash mid-batch")
        return real_import_row(conn_, sweep_id, finding, report, location)

    monkeypatch.setattr(store_module, "_import_finding_row", _flaky)

    with pytest.raises(RuntimeError):
        import_findings_batch(conn, "BATCH", second_batch, batch_size=10)

    # Prior committed rows (first batch of 2 + the hw-path finding) survive;
    # none of the second (crashed) batch's rows made it in.
    rows = findings_for_sweep(conn, "BATCH")
    assert len(rows) == 3, "the crashed batch must leave no partial rows behind"
    freqs = {r["centre_freq_hz"] for r in rows}
    assert 999e6 in freqs
    assert all(f < 2000e6 for f in freqs)

def test_report_bearing_batch_failure_rolls_back_cell_observation_and_findings(tmp_path):
    conn = _store(tmp_path)
    decoded = _finding(SurveyOutcome.DECODED)
    with pytest.raises(ValueError, match="requires a CellReport"):
        import_findings_batch(
            conn, "BATCH", _energy_findings(1) + [(decoded, _report()), (decoded, None)]
        )
    assert findings_for_sweep(conn, "BATCH") == []
    for table in ("observations", "cells", "cell_weak_aliases"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_single_finding_failure_rolls_back_its_report(tmp_path):
    conn = _store(tmp_path)
    conn.execute("""
        CREATE TRIGGER reject_finding BEFORE INSERT ON survey_findings
        BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="synthetic failure"):
        import_finding(conn, "BATCH", _finding(SurveyOutcome.DECODED), _report())
    for table in ("survey_findings", "observations", "cells", "cell_weak_aliases"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0

def test_new_collision_unlinks_the_older_weak_finding(tmp_path):
    conn = _store(tmp_path)
    weak_finding = _finding(SurveyOutcome.PARTIAL)
    report = _report(confidence="partial", cell_id=None, source="sigmf:partial")
    weak = import_finding(conn, "BATCH", weak_finding, report)
    assert weak.cell_row_id is not None

    for cell_id in ("0x0000101", "0x0000201"):
        import_finding(conn, "BATCH", _finding(SurveyOutcome.DECODED), _report(cell_id=cell_id))

    duplicate = import_finding(conn, "BATCH", weak_finding, report)
    assert duplicate.finding_row_id == weak.finding_row_id
    assert duplicate.observation_row_id == weak.observation_row_id
    assert duplicate.cell_row_id is None
    assert conn.execute(
        "SELECT cell_ref FROM observations WHERE id = ?", (weak.observation_row_id,)
    ).fetchone()[0] is None
