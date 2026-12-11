# SPDX-License-Identifier: AGPL-3.0-or-later
"""cellscan.survey.stage_status -- versioned per-stage status records.

Pure orchestration bookkeeping, no RF/DSP. Covers atomic write/read
round-tripping and the is_resumable() gate --resume relies on.
"""

from __future__ import annotations

from cellscan.survey.stage_status import (
    fingerprint_inputs,
    finish,
    is_resumable,
    read_status,
    start,
    write_status,
)


def test_write_then_read_round_trips(tmp_path):
    path = tmp_path / "status.json"
    status, t0 = start("stage0", fingerprint_inputs("a", 1), item_count=3)
    finished = finish(status, t0, completed_count=3, ok=True)
    write_status(path, finished)

    back = read_status(path)
    assert back.stage == "stage0"
    assert back.status == "complete"
    assert back.completed_count == 3
    assert back.wall_clock_s is not None


def test_read_status_missing_file_returns_none(tmp_path):
    assert read_status(tmp_path / "nope.json") is None


def test_read_status_corrupt_file_returns_none(tmp_path):
    path = tmp_path / "status.json"
    path.write_text("{not json")
    assert read_status(path) is None


def test_is_resumable_true_when_complete_and_fingerprint_matches(tmp_path):
    path = tmp_path / "status.json"
    fp = fingerprint_inputs("x", 1)
    status, t0 = start("stageA", fp)
    write_status(path, finish(status, t0, completed_count=1, ok=True))

    skip, reason = is_resumable(path, expected_fingerprint=fp)
    assert skip is True


def test_is_resumable_false_when_no_status_record(tmp_path):
    path = tmp_path / "status.json"
    skip, reason = is_resumable(path, expected_fingerprint="whatever")
    assert skip is False
    assert "no stage-status record" in reason


def test_is_resumable_false_when_status_is_running(tmp_path):
    path = tmp_path / "status.json"
    fp = fingerprint_inputs("x", 1)
    status, _t0 = start("stageA", fp)
    write_status(path, status)  # still 'running', interrupted mid-write

    skip, reason = is_resumable(path, expected_fingerprint=fp)
    assert skip is False
    assert "running" in reason


def test_is_resumable_false_when_fingerprint_differs(tmp_path):
    path = tmp_path / "status.json"
    fp = fingerprint_inputs("bands", "nr:n78")
    status, t0 = start("stage0", fp)
    write_status(path, finish(status, t0, completed_count=1, ok=True))

    other_fp = fingerprint_inputs("bands", "lte:3")
    skip, reason = is_resumable(path, expected_fingerprint=other_fp)
    assert skip is False
    assert "fingerprint" in reason


def test_is_resumable_false_when_status_is_failed(tmp_path):
    path = tmp_path / "status.json"
    fp = fingerprint_inputs("x", 1)
    status, t0 = start("stageA", fp)
    write_status(path, finish(status, t0, completed_count=0, failure_count=1, ok=False))

    skip, reason = is_resumable(path, expected_fingerprint=fp)
    assert skip is False
    assert "failed" in reason


# -- M24: a stage records `running` the moment it starts -----------------------------


def test_begin_stage_publishes_a_running_record_and_tells_the_run_record(tmp_path):
    import cellscan.cli as cli

    class _Recorder:
        stages: list[str] = []

        def set_stage(self, stage: str) -> None:
            self.stages.append(stage)

    path = tmp_path / "classify_stage_status.json"
    fp = fingerprint_inputs("stageC_classify", 1)
    recorder = _Recorder()
    status, t0 = cli._begin_stage("stageC_classify", fp, path, recorder)

    on_disk = read_status(path)
    assert on_disk is not None and on_disk.status == "running"
    assert on_disk.finished_utc is None and on_disk.wall_clock_s is None
    assert on_disk.started_utc == status.started_utc
    assert recorder.stages == ["stageC_classify"]
    # A running record is never resumable, whatever its fingerprint.
    skip, reason = is_resumable(path, expected_fingerprint=fp)
    assert skip is False and "running" in reason
    # The caller's finish() is unchanged and replaces it.
    write_status(path, finish(status, t0, completed_count=2, item_count=2))
    assert read_status(path).status == "complete"
    assert read_status(path).started_utc == status.started_utc


# -- M26: the classify record's start is the real start ------------------------------


def test_classify_record_keeps_its_real_start_and_is_consistent_with_its_wall_clock(tmp_path):
    """The closing record is built from the `running` record written at the
    stage's real start (`dataclasses.replace` only swaps the fingerprint), so
    `started_utc` is the start and `finished_utc - started_utc` agrees with
    `wall_clock_s`. Before M24/M26 the start was taken after Stage E returned
    (2026-10-03: start and finish 17 microseconds apart, wall clock 1,699 s)."""
    import dataclasses
    import time
    from datetime import datetime

    status, t0 = start("stageC_classify", fingerprint_inputs("pending"))
    time.sleep(0.05)
    closing = dataclasses.replace(status, input_fingerprint=fingerprint_inputs("final"))
    done = finish(closing, t0, item_count=5, completed_count=5)
    assert done.started_utc == status.started_utc
    span = (datetime.fromisoformat(done.finished_utc) - datetime.fromisoformat(done.started_utc)).total_seconds()
    assert span >= 0.05 and abs(span - done.wall_clock_s) < 0.05
