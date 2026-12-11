# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage E batching equivalence (step 3 pipelining).

The property that matters: splitting the same scores rows across several
batches must produce the same findings, the same checkpoint keys and the same
store contents as the single batch this tool always used. Batching changes
*when* Stage E works, never *what* it concludes.

No hardware. Every row here is a non-classified one, so no capture is ever
planned and no radio is ever touched -- that is enough to exercise the batch
loop, the bookkeeping batch path, the checkpoint and the store, which is what
the refactor put at risk.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import tools.survey_dispatch_capture as dc


def _row(centre_hz: float, outcome: str = "unclassified", technology=None) -> dict:
    return {
        "capture_index": 0,
        "capture_id": "FIXTURE_b000",
        "centre_hz": centre_hz,
        "technology": technology,
        "outcome": outcome,
        "margin_db": None,
        "runner_up": None,
        "runner_up_margin_db": None,
        "block_low_hz": centre_hz - 1e6,
        "block_high_hz": centre_hz + 1e6,
    }


ROWS = [
    _row(929.6e6), _row(929.8e6), _row(930.0e6),
    _row(945.8e6), _row(946.0e6),
    _row(1860.8e6),
]


@pytest.fixture
def session(tmp_path, monkeypatch):
    """The minimum on-disk fixture `main()` reads: a scores file, a masks
    directory and a Stage C session manifest."""
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    (masks_dir / "blocks.jsonl").write_text("")
    (masks_dir / "summary.json").write_text(json.dumps({"psd_dir": str(tmp_path / "psd")}))

    session_dir = tmp_path / "classify"
    session_dir.mkdir()
    (session_dir / "manifest.json").write_text(json.dumps({
        "session_id": "FIXTURE", "dwell_s": 0.25, "completion_status": "completed", "captures": [], "skipped_blocks": [],
    }))
    scores = session_dir / "scores.jsonl"
    scores.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")

    # No hardware may be reached even by accident: opening a session raises.
    def _no_radio(*a, **k):
        raise AssertionError("Stage E touched the radio for a non-classified row")

    monkeypatch.setattr(dc.TechnologySessionPool, "capture", _no_radio)
    monkeypatch.setattr(dc, "default_binary_path", lambda: Path("/nonexistent"))
    return tmp_path, scores, masks_dir, session_dir


def _run(tmp_path, scores, masks_dir, session_dir, sweep_id, *, row_batches=None):
    db = tmp_path / f"{sweep_id}.sqlite3"
    argv = [
        "--scores", str(scores), "--masks-dir", str(masks_dir),
        "--session-dir", str(session_dir), "--sweep-id", sweep_id,
        "--sqlite-output", str(db), "--output-root", str(tmp_path / "ota"),
        "--decode-workers", "0",
        "--checkpoint", str(tmp_path / f"{sweep_id}_checkpoint.json"),
    ]
    rc = dc.main(argv, row_batches=row_batches)
    assert rc == 0
    conn = sqlite3.connect(db)
    findings = conn.execute(
        "select centre_freq_hz, outcome, classifier_outcome from survey_findings "
        "order by centre_freq_hz"
    ).fetchall()
    conn.close()
    return findings


def test_one_batch_and_many_batches_produce_identical_findings(session):
    tmp_path, scores, masks_dir, session_dir = session

    single = _run(tmp_path, scores, masks_dir, session_dir, "SINGLE")
    # The same rows, split the way per-block batching would split them.
    batched = _run(
        tmp_path, scores, masks_dir, session_dir, "BATCHED",
        row_batches=[ROWS[0:3], ROWS[3:5], ROWS[5:6]],
    )

    assert single == batched
    assert len(single) == len(ROWS)
    assert {f[1] for f in single} == {"energy_no_match"}


def test_every_row_survives_batching(session):
    tmp_path, scores, masks_dir, session_dir = session
    findings = _run(
        tmp_path, scores, masks_dir, session_dir, "ALLROWS",
        row_batches=[[r] for r in ROWS],   # one row per batch, the extreme case
    )
    assert sorted(f[0] for f in findings) == sorted(r["centre_hz"] for r in ROWS)


def test_an_empty_batch_is_skipped_without_affecting_the_rest(session):
    tmp_path, scores, masks_dir, session_dir = session
    findings = _run(
        tmp_path, scores, masks_dir, session_dir, "EMPTYBATCH",
        row_batches=[[], ROWS[0:3], [], ROWS[3:]],
    )
    assert len(findings) == len(ROWS)


def test_no_batches_at_all_is_a_clean_empty_run(session):
    tmp_path, scores, masks_dir, session_dir = session
    assert _run(tmp_path, scores, masks_dir, session_dir, "NOBATCH", row_batches=[]) == []


def test_default_reads_the_whole_scores_file_as_one_batch(session):
    """`row_batches=None` must stay bit-for-bit the pre-pipelining path: read
    scores.jsonl, dispatch it all."""
    tmp_path, scores, masks_dir, session_dir = session
    findings = _run(tmp_path, scores, masks_dir, session_dir, "DEFAULT")
    assert len(findings) == len(ROWS)


def test_stage_e_writes_its_own_item_counts(session):
    tmp_path, scores, masks_dir, session_dir = session
    _run(tmp_path, scores, masks_dir, session_dir, "COUNTS",
         row_batches=[ROWS[0:3], ROWS[3:]])
    written = json.loads((session_dir / "dispatch_timings.json").read_text())
    counts = written["counts"]
    assert counts["item_count"] == len(ROWS)
    assert counts["batches"] == 2
    assert counts["outcomes"]["energy_no_match"] == len(ROWS)


# --- the GSM neighbour dedup is opt-in ------------------------------------


def _gsm_row(centre_hz: float, margin: float) -> dict:
    row = _row(centre_hz, outcome="classified", technology="gsm")
    row["margin_db"] = margin
    return row


def _run_with_stubbed_dispatch(tmp_path, scores, masks_dir, session_dir,
                               sweep_id, monkeypatch, rows, *, dedup: bool):
    """Drive main() over classified GSM rows with `dispatch_row` stubbed, so
    the routing decision is observable without any capture. Returns
    (rows offered to the run grouper, centres dispatched)."""
    offered: list[list[dict]] = []
    dispatched: list[float] = []
    real_runs = dc._gsm_neighbour_runs

    def _spy_runs(rs, *a, **k):
        offered.append(list(rs))
        return real_runs(rs, *a, **k)

    def _fake_dispatch_row(row, **kwargs):
        dispatched.append(row["centre_hz"])
        finding = dc.energy_no_match_finding(
            timestamp_utc="2026-09-20T00:00:00Z", centre_hz=row["centre_hz"],
            classifier_outcome="classified",
        )
        return [(finding, None)], []

    monkeypatch.setattr(dc, "_gsm_neighbour_runs", _spy_runs)
    monkeypatch.setattr(dc, "dispatch_row", _fake_dispatch_row)

    argv = [
        "--scores", str(scores), "--masks-dir", str(masks_dir),
        "--session-dir", str(session_dir), "--sweep-id", sweep_id,
        "--sqlite-output", str(tmp_path / f"{sweep_id}.sqlite3"),
        "--output-root", str(tmp_path / "ota"), "--decode-workers", "0",
        "--checkpoint", str(tmp_path / f"{sweep_id}_checkpoint.json"),
    ]
    if dedup:
        argv.append("--gsm-neighbour-dedup")
    assert dc.main(argv, row_batches=[rows]) == 0
    return offered, dispatched


def test_gsm_dedup_is_off_by_default(session, monkeypatch):
    """Adjacent synthetic GSM candidates both dispatch when grouping is disabled."""
    tmp_path, scores, masks_dir, session_dir = session
    rows = [_gsm_row(929.6e6, 12.0), _gsm_row(929.8e6, 11.0)]
    offered, dispatched = _run_with_stubbed_dispatch(
        tmp_path, scores, masks_dir, session_dir, "DEDUPOFF", monkeypatch,
        rows, dedup=False,
    )
    assert offered == [[]]                      # no GSM row reached the grouper
    assert sorted(dispatched) == [929.6e6, 929.8e6]


def test_gsm_dedup_groups_and_skips_when_enabled(session, monkeypatch):
    tmp_path, scores, masks_dir, session_dir = session
    rows = [_gsm_row(929.6e6, 12.0), _gsm_row(929.8e6, 11.0)]
    offered, dispatched = _run_with_stubbed_dispatch(
        tmp_path, scores, masks_dir, session_dir, "DEDUPON", monkeypatch,
        rows, dedup=True,
    )
    assert [r["centre_hz"] for r in offered[0]] == [929.6e6, 929.8e6]
    # The stub never reports a `decoded` report, so nothing is suppressed and
    # both members are still dispatched -- the grouping is what changed.
    assert sorted(dispatched) == [929.6e6, 929.8e6]


# --- M26: rows, carriers, findings and cells are counted apart -------------


def test_multi_cell_row_counts_rows_carriers_findings_and_cells_separately(session, monkeypatch):
    """One classified WCDMA row that yields three cells, one that yields
    nothing decodable. Findings (4) outnumber rows (2); the row invariant
    still adds up, so `_check_stage_counts` has nothing to warn about."""
    from cellscan.model.cell_report import CellReport, SCHEMA_VERSION
    from cellscan.survey.dispatch import decode_failed_finding, findings_for_reports

    tmp_path, scores, masks_dir, session_dir = session

    def _cell(cid: str) -> CellReport:
        return CellReport(
            schema_version=SCHEMA_VERSION, technology="wcdma",
            timestamp_utc="2026-10-04T00:00:00Z", centre_freq_hz=944.8e6, bandwidth_hz=5e6,
            arfcn=None, band=None, cell_id=cid, pci=None, plmn=None, tac_lac=None,
            rssi_dbm=None, rsrp_dbm=None, rsrq_db=None, snr_db=None, decoder="test",
            source="sigmf:one_capture", confidence="partial", extra={},
        )

    def _fake_dispatch_row(row, **kwargs):
        if row["centre_hz"] == 944.8e6:
            reports = [_cell("1"), _cell("2"), _cell("3")]
            return findings_for_reports(
                reports, tile_index=None, surrogate_margin_db=5.0, runner_up=None,
                runner_up_margin_db=None,
                detail={"timing": {"capture_s": 7.0, "decode_s": 80.0}},
            ), []
        if row["outcome"] != "classified":
            return [(dc.energy_no_match_finding(
                timestamp_utc="2026-10-04T00:00:00Z", centre_hz=row["centre_hz"],
                classifier_outcome=row["outcome"]), None)], []
        finding = decode_failed_finding(
            timestamp_utc="2026-10-04T00:00:00Z", centre_hz=row["centre_hz"], technology="wcdma",
            surrogate_margin_db=None, source=None, detail={"x": 1},
        )
        return [(finding, None)], []

    monkeypatch.setattr(dc, "dispatch_row", _fake_dispatch_row)
    rows = [
        _row(944.8e6, outcome="classified", technology="wcdma"),
        _row(957.2e6, outcome="classified", technology="wcdma"),
        _row(2151.25e6),
    ]
    argv = [
        "--scores", str(scores), "--masks-dir", str(masks_dir),
        "--session-dir", str(session_dir), "--sweep-id", "MULTICELL",
        "--sqlite-output", str(tmp_path / "m.sqlite3"), "--output-root", str(tmp_path / "ota"),
        "--decode-workers", "0", "--checkpoint", str(tmp_path / "m_checkpoint.json"),
    ]
    assert dc.main(argv, row_batches=[rows]) == 0
    written = json.loads((session_dir / "dispatch_timings.json").read_text())
    counts = written["counts"]
    assert counts["item_count"] == counts["row_count"] == 3
    assert counts["finding_count"] == 5 and counts["cell_count"] == 3
    assert counts["carrier_count"] == 2
    assert (counts["completed_count"], counts["skipped_count"], counts["failure_count"]) == (2, 0, 1)
    assert counts["completed_count"] + counts["skipped_count"] + counts["failure_count"] == counts["item_count"]
    # Three cells, one capture job: its time is counted once.
    summary = written["summary"]["wcdma"]
    assert summary["capture_s_total"] == 7.0 and summary["raw_capture_s_total"] == 21.0

