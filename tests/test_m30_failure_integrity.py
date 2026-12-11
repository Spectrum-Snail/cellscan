# SPDX-License-Identifier: AGPL-3.0-or-later
"""M30 (docs/ARCHITECTURE.md D75): failure, disk and resume integrity, plus
per-block timestamps. No hardware, no radio, nothing under `survey_out/`,
`ota_dataset/` or `evidence_corpus/` (every path is a pytest tmp path).

Each section names the defect it covers (the eight defects a failed live sweep
left, docs/ARCHITECTURE.md D75) and is written so that the pre-M30 code fails it
for the recorded reason.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections import namedtuple
from pathlib import Path

import pytest

import cellscan.cli as cli
from cellscan.survey import block_timeline, disk_floor, temp_root, thermal
from cellscan.survey import coverage_loss as cl
from cellscan.survey import run_record as rr
from cellscan.survey import stage_status as ss
# The autouse fixture that isolates `_run_survey` from this host's LTE helper
# (same import tests/test_cli.py applies to itself).
from tests.test_cli import _lte_helper_present  # noqa: F401
from tests.test_run_record import NOW, _probes  # noqa: F401

# Isolates `_run_survey` from this host's sysfs and disk.
pytestmark = pytest.mark.usefixtures("_thermal_safety_isolated")


# ---------------------------------------------------------------------------
# A stubbed survey whose classify stage dies after N of M blocks (defects
# 1, 2, 3, 5 and decision B, together)
# ---------------------------------------------------------------------------

N_BLOCKS = 6


def _manifest_text() -> str:
    captures = [
        {"index": i, "kind": "block", "block_low_hz": 700e6 + i * 10e6,
         "block_high_hz": 710e6 + i * 10e6, "tune_hz": 705e6 + i * 10e6,
         "capture_id": f"S_b{i:03d}", "meta_path": f"/x/S_b{i:03d}.sigmf-meta",
         "quality_passed": True, "error": None, "elapsed_s": 4.0}
        for i in range(N_BLOCKS)
    ]
    return json.dumps({
        "session_id": "T", "started_utc": "2026-10-05T00:00:00Z",
        "written_utc": "2026-10-05T00:00:00Z", "completion_status": "completed",
        "dwell_s": 0.25, "captures": captures, "skipped_blocks": [],
    })


def _stub_stages(monkeypatch, *, classified_blocks: int, classify_error: Exception | None,
                 dispatch_error: Exception | None = None, capture_error: Exception | None = None,
                 dispatch_rc: int = 0):
    import tools.survey_classify as classify_tool
    import tools.survey_classify_capture as classify_capture_tool
    import tools.survey_dispatch_capture as dispatch_capture_tool
    import tools.survey_occupancy as occupancy_tool
    import tools.survey_sweep as sweep_tool

    monkeypatch.setattr(sweep_tool, "main", lambda argv: (
        (Path(argv[argv.index("--output-dir") + 1]) / "manifest.jsonl").write_text("") or 0))

    def fake_occupancy(argv):
        out = Path(argv[argv.index("--output-dir") + 1])
        (out / "blocks.jsonl").write_text("")
        (out / "summary.json").write_text(json.dumps({"psd_dir": "unused"}))
        return 0

    def fake_capture(argv):
        if capture_error is not None:
            raise capture_error
        out = Path(argv[argv.index("--output-dir") + 1])
        (out / "manifest.json").write_text(_manifest_text())
        return 0

    def fake_run_incremental(session_dir, masks_dir, output, technologies=None, workers=8,
                             poll_interval_s=1.0, stop_event=None, on_capture_classified=None,
                             nr_native_windows=False):
        if stop_event is not None:
            stop_event.wait(timeout=5)
        with output.open("w") as fh:
            for i in range(classified_blocks):
                rows = [{"capture_index": i, "centre_hz": 705e6 + i * 10e6 + k * 1e5,
                         "outcome": "unclassified", "technology": None} for k in range(3)]
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
                block_timeline.record_event(
                    session_dir / block_timeline.TIMELINE_FILENAME, i,
                    block_timeline.EVENT_CLASSIFY_FINISHED)
                if on_capture_classified is not None:
                    on_capture_classified(i, rows)
        if classify_error is not None:
            raise classify_error
        return classified_blocks * 3, {}

    def fake_dispatch(argv, *, row_batches=None):
        if row_batches is not None:
            list(row_batches)
        if dispatch_error is not None:
            raise dispatch_error
        scores_path = Path(argv[argv.index("--scores") + 1])
        n = classified_blocks * 3
        (scores_path.parent / "dispatch_timings.json").write_text(json.dumps({
            "rows": [], "summary": {},
            "counts": {"item_count": n, "completed_count": n, "skipped_count": 0,
                       "failure_count": 0, "outcomes": {"energy_no_match": n}, "batches":
                       classified_blocks},
        }))
        return dispatch_rc

    monkeypatch.setattr(occupancy_tool, "main", fake_occupancy)
    monkeypatch.setattr(classify_capture_tool, "main", fake_capture)
    monkeypatch.setattr(classify_tool, "run_incremental", fake_run_incremental)
    monkeypatch.setattr(dispatch_capture_tool, "main", fake_dispatch)


def _run(tmp_path, sweep_id, *extra):
    args = cli.build_parser().parse_args(["survey", "--sweep-id", sweep_id, *extra])
    return cli._run_survey(args), tmp_path / "survey_out" / sweep_id


def _status(out: Path, rel: str) -> dict:
    return json.loads((out / rel).read_text())


def _no_stage_reads_running(out: Path) -> list[str]:
    return [str(p) for p in out.rglob("*stage_status.json")
            if json.loads(p.read_text()).get("status") == "running"]


def test_classify_worker_exception_after_n_of_m_blocks_records_the_truth(tmp_path, monkeypatch):
    """Defects 1, 2, 3, 5: classify dies after 4 of 6 blocks while Stage E has
    finished ("dispatch done"). Before M30: dispatch status stayed `running`,
    classify read `failed` with 0 items, run.json blamed `stageE_dispatch`, and
    nothing said two blocks were never classified."""
    monkeypatch.chdir(tmp_path)
    _stub_stages(monkeypatch, classified_blocks=4,
                 classify_error=OSError("Not enough free space to write 245760000 bytes"))
    with pytest.raises(OSError):
        _run(tmp_path, "M30_CLASSIFY_FAIL")
    out = tmp_path / "survey_out" / "M30_CLASSIFY_FAIL"

    # Defect 1: Stage E finished its own work -> complete, with a finish time.
    dispatch = _status(out, "classify/dispatch_stage_status.json")
    assert dispatch["status"] == "complete"
    assert dispatch["finished_utc"] is not None and dispatch["wall_clock_s"] is not None
    assert dispatch["detail"]["upstream_classify_failed"] is True
    assert dispatch["item_count"] == 12

    # Defect 2: classify records what it did.
    classify = _status(out, "classify/classify_stage_status.json")
    assert classify["status"] == "failed"
    assert classify["item_count"] == classify["completed_count"] == 12
    assert classify["detail"]["units"] == {
        "rows": 12, "blocks_classified": 4, "blocks_not_classified": 2}
    assert classify["detail"]["not_classified_blocks"] == [4, 5]
    assert "OSError" in classify["detail"]["error"]
    assert classify["detail"]["closed_by_exit_handler"] is False      # closed directly, not by the handler

    # Defect 3: run.json names the failing stage and error.
    run = _status(out, "run.json")
    assert run["state"] == "failed"
    assert run["failed_stage"] == "stageC_classify"
    assert run["stage"] == "stageE_dispatch"      # `stage` keeps its old meaning
    assert "Not enough free space" in run["error"]

    # Defect 5 / decision B: coverage is incomplete in every place that reads it.
    loss = cl.load_coverage_loss(out / "classify")
    not_classified = [e for e in loss if e["reason"] == cl.REASON_NOT_CLASSIFIED]
    assert [e["capture_index"] for e in not_classified] == [4, 5]
    capture = _status(out, "classify/stage_status.json")
    assert capture["detail"]["coverage_complete"] is False
    assert capture["detail"]["coverage_loss_count"] == 2
    assert classify["detail"]["coverage_complete"] is False

    assert _no_stage_reads_running(out) == []


def test_not_classified_blocks_reach_the_report_coverage_section(tmp_path):
    from cellscan.report import CoverageStats, render_coverage_statement

    entry = {"capture_index": 4, "block_low_hz": 740e6, "block_high_hz": 750e6,
             "reason": cl.REASON_NOT_CLASSIFIED, "detail": "x", "elapsed_s": None}
    stats = CoverageStats(
        sweep_id="S", tile_count=1, rejected_tile_count=0, rejected_tiles=(), bands_swept=(),
        bands_with_gaps=(), measured_false_alarm_rate_per_bin=1e-5,
        false_alarm_operating_margin_db=6.0, stage_c_coverage_loss=(entry,))
    text = "\n".join(render_coverage_statement(stats))
    assert "INCOMPLETE" in text and "not_classified" in text


def test_dispatch_exception_closes_every_running_stage_and_names_the_stage(tmp_path, monkeypatch):
    """Decision A on an exception path: Stage E raises mid-run."""
    monkeypatch.chdir(tmp_path)
    _stub_stages(monkeypatch, classified_blocks=6, classify_error=None,
                 dispatch_error=RuntimeError("stage E exploded"))
    with pytest.raises(RuntimeError):
        _run(tmp_path, "M30_E_RAISES")
    out = tmp_path / "survey_out" / "M30_E_RAISES"
    assert _no_stage_reads_running(out) == []
    dispatch = _status(out, "classify/dispatch_stage_status.json")
    assert dispatch["status"] == "failed" and dispatch["finished_utc"]
    assert dispatch["detail"]["closed_by_exit_handler"] is True
    run = _status(out, "run.json")
    assert run["failed_stage"] == "stageE_dispatch" and "stage E exploded" in run["error"]


def test_nonzero_stage_return_names_its_stage_in_run_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _stub_stages(monkeypatch, classified_blocks=6, classify_error=None, dispatch_rc=1)
    rc, out = _run(tmp_path, "M30_E_RC")
    assert rc == 1
    run = _status(out, "run.json")
    assert run["state"] == "failed" and run["failed_stage"] == "stageE_dispatch"
    assert "exited with code 1" in run["error"]


def test_status_vocabulary_is_unchanged(tmp_path, monkeypatch):
    """Decision A: no new status value -- consumers match on complete|failed|running."""
    monkeypatch.chdir(tmp_path)
    _stub_stages(monkeypatch, classified_blocks=4, classify_error=OSError("x"))
    with pytest.raises(OSError):
        _run(tmp_path, "M30_VOCAB")
    out = tmp_path / "survey_out" / "M30_VOCAB"
    seen = {json.loads(p.read_text())["status"] for p in out.rglob("*stage_status.json")}
    assert seen <= {"complete", "failed"}


def test_close_if_running_only_touches_running_records(tmp_path):
    path = tmp_path / "stage_status.json"
    status, _ = ss.start("stageX", "fp", 5)
    ss.write_status(path, status)
    closed = ss.close_if_running(path, ok=False, completed_count=3, failure_count=2)
    assert closed.status == "failed" and closed.completed_count == 3
    assert closed.finished_utc and closed.wall_clock_s is not None
    assert closed.detail["closed_by_exit_handler"] is True
    assert ss.close_if_running(path, ok=True, completed_count=9) is None   # already closed
    assert ss.read_status(path).completed_count == 3
    assert ss.close_if_running(tmp_path / "missing.json", ok=True, completed_count=0) is None


# ---------------------------------------------------------------------------
# Run record: failed stage, error, minimum free disk, exit hooks (defect 3)
# ---------------------------------------------------------------------------


def _recorder(tmp_path) -> rr.RunRecorder:
    return rr.RunRecorder(tmp_path, "SWEEP_T", probes=_probes(ticks={os.getpid(): 5}),
                          heartbeat_interval_s=3600)


def test_run_record_failure_names_stage_and_error(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.start()
    recorder.set_stage("stageE_dispatch")
    recorder.note_failure("stageC_classify", "OSError('disk')")
    recorder.note_failure("other", "ignored: first note wins")
    recorder.annotate(min_free_disk_gb=11.25)
    recorder.finish(rr.RunState.FAILED, 1)
    record = rr.read_run_record(tmp_path / "run.json")
    assert record.failed_stage == "stageC_classify" and record.error == "OSError('disk')"
    assert record.stage == "stageE_dispatch" and record.min_free_disk_gb == 11.25
    assert record.schema_version == 1


def test_run_record_failed_stage_defaults_to_current_stage_and_is_absent_on_success(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.start()
    recorder.set_stage("stage0")
    recorder.finish(rr.RunState.FAILED, 2)
    assert rr.read_run_record(tmp_path / "run.json").failed_stage == "stage0"
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    ok = _recorder(ok_dir)
    ok.start()
    ok.finish(rr.RunState.COMPLETE, 0)
    assert rr.read_run_record(ok_dir / "run.json").failed_stage is None


def test_run_record_reader_tolerates_a_file_without_the_m30_fields(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.start()
    recorder.finish(rr.RunState.COMPLETE, 0)
    raw = json.loads((tmp_path / "run.json").read_text())
    raw.pop("failed_stage"), raw.pop("min_free_disk_gb")
    record = rr.parse_run_record(json.dumps(raw))
    assert record.failed_stage is None and record.min_free_disk_gb is None


def test_exit_hook_runs_once_before_the_final_record_on_interruption(tmp_path):
    """The SIGTERM handler calls `finish(INTERRUPTED)`; the hook is how stage
    records are closed on that path."""
    recorder = _recorder(tmp_path)
    recorder.start()
    calls: list[str] = []
    recorder.add_exit_hook(lambda: (calls.append("hook"), recorder.annotate(min_free_disk_gb=3.0)))
    recorder.finish(rr.RunState.INTERRUPTED, 143)
    recorder.finish(rr.RunState.FAILED, 1)
    assert calls == ["hook"]
    record = rr.read_run_record(tmp_path / "run.json")
    assert record.state == "interrupted" and record.min_free_disk_gb == 3.0


def test_a_raising_exit_hook_does_not_stop_the_final_record(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.start()
    recorder.add_exit_hook(lambda: 1 / 0)
    recorder.finish(rr.RunState.FAILED, 1)
    assert rr.read_run_record(tmp_path / "run.json").state == "failed"


# ---------------------------------------------------------------------------
# Defect 4 / decision D: which failed captures are checkpointed
# ---------------------------------------------------------------------------


def _finding(centre_hz: float, detail: dict | None):
    import tools.survey_dispatch_capture as dc
    return dc.decode_failed_finding(
        timestamp_utc="2026-10-05T00:00:00Z", centre_hz=centre_hz, technology="gsm",
        surrogate_margin_db=10.0, detail=detail,
    )


def test_infrastructure_failure_classification_of_findings():
    import tools.survey_dispatch_capture as dc
    write_failed = "the OTA capture tool rejected capture 'S_disp_057_2680000000': write failed for x.tmp"
    assert dc.is_infrastructure_capture_failure([(_finding(1e8, {"capture_error": write_failed}), None)])
    assert not dc.is_infrastructure_capture_failure(
        [(_finding(1e8, {"capture_rejected": "quality_passed is false"}), None)])
    assert not dc.is_infrastructure_capture_failure(
        [(_finding(1e8, {"timing": {"capture_s": 3.0}}), None)])       # decode failed
    assert not dc.is_infrastructure_capture_failure([])


def _gsm_row(centre_hz: float) -> dict:
    return {"capture_index": 0, "capture_id": "F_b000", "centre_hz": centre_hz,
            "technology": "gsm", "outcome": "classified", "margin_db": 12.0,
            "runner_up": None, "runner_up_margin_db": None,
            "block_low_hz": centre_hz - 1e6, "block_high_hz": centre_hz + 1e6}


def _stage_e_session(tmp_path: Path):
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    (masks_dir / "blocks.jsonl").write_text("")
    (masks_dir / "summary.json").write_text(json.dumps({"psd_dir": str(tmp_path / "psd")}))
    session_dir = tmp_path / "classify"
    session_dir.mkdir()
    (session_dir / "manifest.json").write_text(json.dumps({
        "session_id": "F", "dwell_s": 0.25, "completion_status": "completed", "captures": [], "skipped_blocks": []}))
    scores = session_dir / "scores.jsonl"
    scores.write_text("")
    return scores, masks_dir, session_dir


def _stage_e_main(tmp_path, monkeypatch, rows, details: dict[float, dict | None], dispatched):
    import tools.survey_dispatch_capture as dc

    def fake_dispatch_row(row, **kwargs):
        dispatched.append(row["centre_hz"])
        return [(_finding(row["centre_hz"], details.get(row["centre_hz"])), None)], []

    monkeypatch.setattr(dc, "dispatch_row", fake_dispatch_row)
    monkeypatch.setattr(dc, "default_binary_path", lambda: Path("/nonexistent"))
    scores, masks_dir, session_dir = _stage_e_session(tmp_path) if not (tmp_path / "classify").exists() \
        else (tmp_path / "classify" / "scores.jsonl", tmp_path / "masks", tmp_path / "classify")
    argv = [
        "--scores", str(scores), "--masks-dir", str(masks_dir), "--session-dir", str(session_dir),
        "--sweep-id", "M30_CKPT", "--sqlite-output", str(tmp_path / "s.sqlite3"),
        "--output-root", str(tmp_path / "ota"), "--decode-workers", "0",
        "--checkpoint", str(tmp_path / "ckpt.json"),
    ]
    assert dc.main(argv, row_batches=[rows]) == 0
    return json.loads((tmp_path / "ckpt.json").read_text())["done"]


def test_checkpoint_marks_done_only_non_infrastructure_outcomes_and_resume_retries_the_rest(
    tmp_path, monkeypatch
):
    """Defect 4: `lte_localized:2680000000` was checkpointed done although its
    capture failed with a write error from the OTA capture tool, so --resume skipped it.
    Three classes: infrastructure capture failure (retried), quality rejection
    (surfaced, never silently retried), decode failure after a good capture
    (done)."""
    rows = [_gsm_row(929.6e6), _gsm_row(948.0e6), _gsm_row(954.4e6)]
    details = {
        929.6e6: {"capture_error": "the OTA capture tool rejected capture 'x': write failed for y.tmp"},
        948.0e6: {"capture_rejected": "capture rejected -- ota:quality_passed is false"},
        954.4e6: {"timing": {"capture_s": 2.0, "decode_s": 0.4}},
    }
    first: list[float] = []
    done = _stage_e_main(tmp_path, monkeypatch, rows, details, first)
    assert sorted(first) == sorted(r["centre_hz"] for r in rows)
    assert sorted(done) == ["gsm|948000000", "gsm|954400000"]      # not gsm|929600000

    second: list[float] = []
    done = _stage_e_main(tmp_path, monkeypatch, rows, {929.6e6: None}, second)
    assert second == [929.6e6]                                     # only the infrastructure failure
    assert "gsm|929600000" in done


@pytest.mark.requires_ota_backend
def test_persistent_runner_distinguishes_the_three_cases_by_exception_type():
    """The evidence for `is_infrastructure_capture_failure`: `OtaCaptureError`
    vs `CaptureRejected` are separate classes raised at separate points."""
    from cellscan.capture.ota_runner import CaptureRejected, OtaCaptureError
    assert not issubclass(CaptureRejected, OtaCaptureError)
    assert not issubclass(OtaCaptureError, CaptureRejected)


# ---------------------------------------------------------------------------
# Defect 6 / decision E: preflight minimum, in-sweep floor, free-disk record
# ---------------------------------------------------------------------------


def _preflight(disk: float, **options):
    # `evaluate_preflight` directly: tests/test_cli.py's autouse fixture (imported
    # above) replaces `thermal.run_preflight` for the whole module.
    readings = thermal.PreflightReadings(
        pl1_w=100.0, pl2_w=125.0, package_temp_c=40.0, free_disk_gb=disk, disk_path="/data")
    return thermal.evaluate_preflight(readings, thermal.PreflightOptions(**options))


def test_preflight_minimum_is_45_gb():
    """Defect 6: 27.65 GB was accepted against the old 25 GB minimum."""
    assert thermal.MIN_FREE_DISK_GB == 45.0
    refused = _preflight(44.0)
    assert not refused.ok and "45 GB minimum" in refused.refusals[0]
    assert not _preflight(27.65).ok
    assert _preflight(46.0).ok
    assert _preflight(45.0).ok
    assert _preflight(10.0, allow_low_disk=True).ok


_Usage = namedtuple("_Usage", "total used free")


def _fake_disk(monkeypatch, free_gb: float):
    monkeypatch.setattr(disk_floor.shutil, "disk_usage",
                        lambda p: _Usage(10**12, 0, int(free_gb * disk_floor.BYTES_PER_GB)))


@pytest.mark.requires_ota_backend
def test_floor_is_capture_size_plus_margin():
    assert disk_floor.capture_bytes(61.44e6, 0.25) == 122_880_000
    assert disk_floor.floor_bytes_for(61.44e6, 0.25) == 122_880_000 + 2_000_000_000


@pytest.mark.requires_ota_backend
def test_check_before_capture_raises_below_the_floor_and_passes_above(tmp_path):
    ok = disk_floor.check_before_capture(
        tmp_path, 61.44e6, 0.25, what="x", free_bytes=lambda p: 5 * disk_floor.BYTES_PER_GB)
    assert ok is None
    with pytest.raises(disk_floor.DiskFloorError) as info:
        disk_floor.check_before_capture(
            tmp_path, 61.44e6, 0.25, what="Stage C block 3",
            free_bytes=lambda p: 1 * disk_floor.BYTES_PER_GB)
    text = str(info.value)
    assert "1.00 GB" in text and "floor 2.12 GB" in text and "Stage C block 3" in text
    assert "Nothing was deleted" in text


def test_unreadable_free_space_is_a_warning_not_a_stop(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        disk_floor.check_before_capture(tmp_path, 1e6, 1.0, what="x", free_bytes=lambda p: None)
    assert "not enforced" in caplog.text


class _NeverCapture:
    def capture(self, request):
        raise AssertionError("a capture was started below the floor")


def _request(tmp_path):
    from cellscan.capture.base import CaptureRequest
    return CaptureRequest(
        centre_freq_hz=800e6, bandwidth_hz=20e6, sample_rate_hz=30.72e6, duration_s=0.5,
        gain_db=30.0, band="b", antenna="a", environment="e", session_id="S",
        location_id="l", capture_id="S_t000", output_root=tmp_path, technology="survey")


def test_in_sweep_floor_stops_each_stage_before_its_capture(tmp_path, monkeypatch):
    import tools.survey_classify_capture as stage_c
    import tools.survey_dispatch_capture as stage_e
    import tools.survey_sweep as stage_0

    _fake_disk(monkeypatch, 0.5)
    request = _request(tmp_path)
    with pytest.raises(disk_floor.DiskFloorError, match="Stage 0"):
        stage_0._run(_NeverCapture(), request)
    with pytest.raises(disk_floor.DiskFloorError, match="Stage C"):
        stage_c._run(_NeverCapture(), request)
    with pytest.raises(disk_floor.DiskFloorError, match="Stage E"):
        stage_e._capture_and_decode(
            technology="gsm", centre_hz=948.0e6, bandwidth_hz=200e3, capture_index=1,
            capturer=_NeverCapture(), output_root=tmp_path, session_id="S", keep_iq=False)
    assert list(tmp_path.iterdir()) == []            # nothing created, nothing deleted


def test_in_sweep_floor_failure_takes_the_normal_failure_path(tmp_path, monkeypatch):
    """The floor raised inside Stage C's capture thread reaches run.json with
    its own message, and no stage record is left `running`."""
    monkeypatch.chdir(tmp_path)
    _stub_stages(monkeypatch, classified_blocks=0, classify_error=None,
                 capture_error=disk_floor.DiskFloorError("free disk space 0.5 GB is below the floor"))
    rc, out = _run(tmp_path, "M30_FLOOR")
    assert rc != 0
    run = _status(out, "run.json")
    assert run["state"] == "failed" and run["failed_stage"] == "stageC_capture"
    assert "DiskFloorError" in run["error"] and "below the floor" in run["error"]
    assert _no_stage_reads_running(out) == []


def test_minimum_free_disk_is_recorded_in_run_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _stub_stages(monkeypatch, classified_blocks=0, classify_error=None, dispatch_rc=1)
    real = disk_floor.reset_observations

    def reset_then_observe():
        real()
        disk_floor._observe(7 * disk_floor.BYTES_PER_GB)

    monkeypatch.setattr(disk_floor, "reset_observations", reset_then_observe)
    _, out = _run(tmp_path, "M30_MINFREE")
    assert _status(out, "run.json")["min_free_disk_gb"] == 7.0


def test_guard_csv_free_disk_column_and_minimum(tmp_path):
    import tools.thermal_guard as tg
    assert isinstance(tg.read_free_disk_gb(tmp_path), float)
    assert tg.read_free_disk_gb(None) == ""
    csv_path = tmp_path / "guard_system.csv"
    csv_path.write_text(
        "utc,pkg_temp_c,free_disk_gb\n2026-10-05T00:00:00Z,50,30.5\n"
        "2026-10-05T00:00:05Z,51,11.25\n2026-10-05T00:00:10Z,52,\n")
    assert disk_floor.min_free_from_guard_csv(csv_path) == 11.25
    assert disk_floor.min_free_from_guard_csv(tmp_path / "none.csv") is None


# ---------------------------------------------------------------------------
# Defect 7 / decision F: per-block timestamps and the head-of-line tool
# ---------------------------------------------------------------------------


def test_block_feed_records_published_wait_and_received(tmp_path):
    path = tmp_path / "t.jsonl"
    feed = cli.BlockFeed(path)
    feed.publish(3, [{"x": 1}])
    feed.close()
    assert list(feed.batches()) == [[{"x": 1}]]
    events = [(e["event"], e["capture_index"]) for e in block_timeline.load_events(path)]
    assert events == [
        ("published", 3), ("stage_e_wait_started", None), ("stage_e_received", 3),
        ("stage_e_wait_started", None), ("stage_e_feed_closed", None)]
    assert all(e["utc"].endswith("Z") for e in block_timeline.load_events(path))


def test_block_feed_without_a_timeline_writes_nothing(tmp_path):
    feed = cli.BlockFeed()
    feed.publish(0, [])
    feed.close()
    assert list(feed.batches()) == [[]]
    assert list(tmp_path.iterdir()) == []


def test_run_incremental_records_classify_start_and_finish_per_block(tmp_path):
    from tests.test_survey_classify import (
        _capture_outcome, _write_good_capture, _write_growing_manifest)
    from tools.survey_classify import run_incremental

    session = tmp_path / "session"
    session.mkdir()
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "blocks.jsonl").write_text("")
    metas = [_write_good_capture(session, 900e6 + i * 1e6, stem=f"cap{i}") for i in range(2)]
    _write_growing_manifest(
        session / "manifest.json",
        [_capture_outcome(i, metas[i], 900e6 + i * 1e6) for i in range(2)], completed=True)
    import threading
    stop = threading.Event()
    stop.set()
    run_incremental(session, masks, session / "scores.jsonl", workers=1,
                    poll_interval_s=0.05, stop_event=stop)
    events = block_timeline.load_events(session / block_timeline.TIMELINE_FILENAME)
    for index in (0, 1):
        names = [e["event"] for e in events if e["capture_index"] == index]
        assert names == ["classify_started", "classify_finished"]
    assert block_timeline.classified_capture_indices(events) == {0, 1}


def test_classify_one_timed_returns_worker_clock_stamps(monkeypatch):
    import tools.survey_classify as sc
    monkeypatch.setattr(sc, "_classify_one", lambda *a, **k: (["row"], {"gsm": 1.0}))
    result, started, finished = sc._classify_one_timed({}, [], (), None)
    assert result == (["row"], {"gsm": 1.0})
    assert started <= finished and started.endswith("Z")


def _ev(index, event, utc):
    return {"capture_index": index, "event": event, "utc": utc}


def test_head_of_line_analysis_on_a_synthetic_timeline():
    from tools.survey_block_timeline import analyse

    base = "2026-10-05T12:00:{:06.3f}Z"
    t = lambda s: base.format(s)  # noqa: E731
    events = [
        # block 0: finished at 10, published at 10.5 -> 0.5 s
        _ev(0, "classify_finished", t(10.0)), _ev(0, "published", t(10.5)),
        # block 1: finished at 9 (before block 0), held until 11 -> 2.0 s
        _ev(1, "classify_finished", t(9.0)), _ev(1, "published", t(11.0)),
        # block 2: finished and published together -> 0.0 s
        _ev(2, "classify_finished", t(12.0)), _ev(2, "published", t(12.0)),
        # block 3: finished at 12, never published (failure) -> incomplete
        _ev(3, "classify_finished", t(12.0)),
        # Stage E waits 0-10.5 (10.5 s), then 10.5-10.6 busy, waits 10.6-11.0 (0.4 s),
        # waits 11.0-12.0 (1 s), then until the feed closes at 13.0 (1.0 s)
        _ev(None, "stage_e_wait_started", t(0.0)), _ev(0, "stage_e_received", t(10.5)),
        _ev(None, "stage_e_wait_started", t(10.6)), _ev(1, "stage_e_received", t(11.0)),
        _ev(None, "stage_e_wait_started", t(11.0)), _ev(2, "stage_e_received", t(12.0)),
        _ev(None, "stage_e_wait_started", t(12.0)), _ev(None, "stage_e_feed_closed", t(13.0)),
    ]
    summary = analyse(events)["summary"]
    assert summary["blocks_with_delay"] == 3 and summary["blocks_incomplete"] == 1
    assert summary["head_of_line_delay_median_s"] == pytest.approx(0.5)
    assert summary["head_of_line_delay_max_s"] == pytest.approx(2.0)
    assert summary["head_of_line_delay_p90_s"] == pytest.approx(1.7)     # linear interpolation
    assert summary["stage_e_idle_on_empty_queue_s"] == pytest.approx(10.5 + 0.4 + 1.0 + 1.0)
    per_block = {b["capture_index"]: b["head_of_line_delay_s"] for b in analyse(events)["per_block"]}
    assert per_block[1] == pytest.approx(2.0) and per_block[3] is None


def test_analysis_of_an_empty_timeline_has_no_numbers():
    from tools.survey_block_timeline import analyse
    summary = analyse([])["summary"]
    assert summary["head_of_line_delay_median_s"] is None
    assert summary["stage_e_idle_on_empty_queue_s"] == 0.0


def test_timeline_loader_skips_a_torn_final_line(tmp_path):
    path = tmp_path / "t.jsonl"
    block_timeline.record_event(path, 1, "published")
    with path.open("a") as fh:
        fh.write('{"capture_index": 2, "event": "publ')
    assert [e["capture_index"] for e in block_timeline.load_events(path)] == [1]


def test_timeline_write_failure_is_swallowed(tmp_path, caplog):
    block_timeline._warned = False
    with caplog.at_level(logging.WARNING):
        block_timeline.record_event(tmp_path / "no" / "such" / "dir.jsonl", 0, "published")
    assert "cannot write" in caplog.text


# ---------------------------------------------------------------------------
# Defect 8 / decisions G and H: temp root and leftovers
# ---------------------------------------------------------------------------


def test_sweep_temp_root_routes_tempfile_and_restores_it(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TMPDIR", "/before")
    root = temp_root.SweepTempRoot("S1")
    path = root.create()
    assert path.parent == tmp_path and path.name.startswith("cellscan-sweep-S1-")
    assert os.environ["TMPDIR"] == str(path)
    with tempfile.TemporaryDirectory(prefix="cellscan-nr-align-") as inside:
        assert Path(inside).parent == path
    leftover = Path(tempfile.mkdtemp(prefix="cellscan-nr-align-"))       # a dead worker's
    (leftover / "iq.bin").write_bytes(b"x" * 10)
    root.cleanup()
    root.cleanup()                                                        # idempotent
    assert not path.exists() and not leftover.exists()
    assert os.environ["TMPDIR"] == "/before" and tempfile.tempdir == str(tmp_path)


def test_survey_failure_removes_the_temp_root_and_warns_about_older_leftovers(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.chdir(tmp_path)
    system_tmp = tmp_path / "systmp"
    system_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))
    old = system_tmp / "cellscan-nr-align-OLD"
    old.mkdir()
    (old / "iq.bin").write_bytes(b"x" * 2048)
    other = system_tmp / "unrelated"
    other.mkdir()

    import tools.survey_sweep as sweep_tool

    def failing_stage0(argv):
        # A worker-style temp dir created while the sweep runs, then a failure.
        Path(tempfile.mkdtemp(prefix="cellscan-ssb-window-")).joinpath("w.bin").write_bytes(b"y")
        return 1

    monkeypatch.setattr(sweep_tool, "main", failing_stage0)
    with caplog.at_level(logging.WARNING):
        rc, _ = _run(tmp_path, "M30_TMP")
    assert rc == 1
    assert sorted(p.name for p in system_tmp.iterdir()) == ["cellscan-nr-align-OLD", "unrelated"]
    assert "1 leftover cellscan-* temp directory" in caplog.text
    assert "NOT deleted" in caplog.text
    assert (old / "iq.bin").exists()


def test_leftover_warning_lists_each_directory_with_total_size(tmp_path, caplog):
    for name, size in (("cellscan-srsue-a", 1000), ("cellscan-lte-cellsearch-b", 3000)):
        d = tmp_path / name
        d.mkdir()
        (d / "f").write_bytes(b"x" * size)
    (tmp_path / "other").mkdir()
    with caplog.at_level(logging.WARNING):
        found = temp_root.warn_leftover_temp_dirs(tmp_path)
    assert sorted(p.name for p, _ in found) == ["cellscan-lte-cellsearch-b", "cellscan-srsue-a"]
    assert sum(s for _, s in found) == 4000
    assert "cellscan-srsue-a" in caplog.text and "2 leftover" in caplog.text


def test_no_leftover_warning_when_there_is_nothing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert temp_root.warn_leftover_temp_dirs(tmp_path) == []
    assert "leftover" not in caplog.text


def test_failed_survey_warns_about_its_own_sigmf_data_tmp_and_deletes_nothing(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.chdir(tmp_path)
    ota = tmp_path / "ota_dataset" / "raw_iq" / "lte"
    ota.mkdir(parents=True)
    mine = ota / "M30_TMPFILE_disp_057_2680000000.sigmf-data.tmp"
    mine.write_bytes(b"z" * 4096)
    theirs = ota / "OTHER_SWEEP_disp_001_1.sigmf-data.tmp"
    theirs.write_bytes(b"z")
    _stub_stages(monkeypatch, classified_blocks=6, classify_error=None, dispatch_rc=1)
    with caplog.at_level(logging.WARNING):
        rc, _ = _run(tmp_path, "M30_TMPFILE", "--output-root", str(tmp_path / "ota_dataset"))
    assert rc == 1
    assert "M30_TMPFILE_disp_057_2680000000.sigmf-data.tmp (4096 bytes)" in caplog.text
    assert "OTHER_SWEEP" not in caplog.text
    assert mine.exists() and theirs.exists()


def test_find_sigmf_data_tmp_matches_only_this_sweep(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "SW1_x.sigmf-data.tmp").write_bytes(b"12")
    (tmp_path / "a" / "SW1_x.sigmf-data").write_bytes(b"12")
    (tmp_path / "a" / "SW2_x.sigmf-data.tmp").write_bytes(b"12")
    found = temp_root.find_sigmf_data_tmp([tmp_path, tmp_path / "missing"], "SW1")
    assert [(p.name, s) for p, s in found] == [("SW1_x.sigmf-data.tmp", 2)]


def test_run_record_host_config_is_additive(tmp_path):
    """M35 phase 2 (D85): `host_config` is optional; schema_version stays 1."""
    recorder = _recorder(tmp_path)
    recorder.start()
    recorder.annotate(host_config={"workers": {"classify": 8, "decode": 2}})
    mid = rr.read_run_record(tmp_path / "run.json")
    assert mid.host_config == {"workers": {"classify": 8, "decode": 2}}
    recorder.finish(rr.RunState.COMPLETE, 0)
    final = rr.read_run_record(tmp_path / "run.json")
    assert final.host_config == {"workers": {"classify": 8, "decode": 2}}
    assert final.schema_version == 1
    raw = json.loads((tmp_path / "run.json").read_text())
    raw.pop("host_config")
    assert rr.parse_run_record(json.dumps(raw)).host_config is None
    raw["host_config"] = "nope"
    with pytest.raises(rr.RunRecordError):
        rr.parse_run_record(json.dumps(raw))
