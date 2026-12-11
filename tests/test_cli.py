# SPDX-License-Identifier: AGPL-3.0-or-later
"""cellscan/cli.py: `cellscan survey`'s --sweep-id / --output-dir / --resume
defaulting behaviour (CLAUDE.md M15 follow-up). No hardware, no live sweep --
Stage 0's tool is monkeypatched to record its argv and return nonzero, which
stops `_run_survey` right after resolving the sweep id and output directory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import cellscan.cli as cli
from cellscan.survey.run_record import RunRecorder


pytestmark = pytest.mark.usefixtures("_thermal_safety_isolated")


@pytest.fixture(autouse=True)
def _lte_helper_present(tmp_path_factory, monkeypatch):
    """`_run_survey` refuses to start without tools/lte_cellsearch_file
    (docs/LTE_CELLSEARCH.md); these tests are about its control flow, not the
    helper build, so point the check at a stand-in file."""
    stand_in = tmp_path_factory.mktemp("helper") / "lte_cellsearch_file"
    stand_in.write_text("")
    monkeypatch.setenv("CELLSCAN_LTE_CELLSEARCH_BIN", str(stand_in))


def test_survey_refuses_to_start_without_the_lte_helper(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CELLSCAN_LTE_CELLSEARCH_BIN", str(tmp_path / "missing"))
    calls: list[list[str]] = []
    _patch_sweep_tool(monkeypatch, calls)
    assert cli.main(["survey"]) == 2
    assert calls == [], "no stage may run -- Stage 0 touches the radio"


def test_survey_without_lte_does_not_need_the_helper(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CELLSCAN_LTE_CELLSEARCH_BIN", str(tmp_path / "missing"))
    calls: list[list[str]] = []
    _patch_sweep_tool(monkeypatch, calls)
    cli.main(["survey", "--technologies", "gsm,nr"])
    assert len(calls) == 1


def _patch_sweep_tool(monkeypatch, calls):
    import tools.survey_sweep as sweep_tool

    def fake_main(argv):
        calls.append(argv)
        return 1  # stop before any further stage runs

    monkeypatch.setattr(sweep_tool, "main", fake_main)


def test_survey_no_args_generates_sweep_id_and_output_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    _patch_sweep_tool(monkeypatch, calls)

    parser = cli.build_parser()
    args = parser.parse_args(["survey"])
    rc = cli._run_survey(args)

    assert rc == 1
    out = capsys.readouterr().out
    sweep_id_line = next(line for line in out.splitlines() if line.startswith("sweep-id: "))
    output_dir_line = next(line for line in out.splitlines() if line.startswith("output-dir: "))
    sweep_id = sweep_id_line.removeprefix("sweep-id: ")
    output_dir = output_dir_line.removeprefix("output-dir: ")

    assert re.fullmatch(r"SWEEP_\d{8}T\d{6}Z", sweep_id)
    assert output_dir.endswith(f"survey_out/{sweep_id}")
    assert (tmp_path / "survey_out" / sweep_id).is_dir()
    # Reached Stage 0's tile capture with the resolved sweep id.
    assert len(calls) == 1
    assert "--sweep-id" in calls[0] and sweep_id in calls[0]


def test_survey_sweep_id_only_defaults_output_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    _patch_sweep_tool(monkeypatch, calls)

    parser = cli.build_parser()
    args = parser.parse_args(["survey", "--sweep-id", "M15_TEST"])
    rc = cli._run_survey(args)

    assert rc == 1
    out = capsys.readouterr().out
    assert "sweep-id: M15_TEST" in out
    assert (tmp_path / "survey_out" / "M15_TEST").is_dir()
    assert len(calls) == 1


def test_survey_resume_without_output_dir_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    _patch_sweep_tool(monkeypatch, calls)

    parser = cli.build_parser()
    args = parser.parse_args(["survey", "--resume"])
    rc = cli._run_survey(args)

    assert rc != 0
    assert calls == []  # never reached Stage 0
    # No output-dir was fabricated for a resume that didn't name one.
    assert not (tmp_path / "survey_out").exists()


# ---------------------------------------------------------------------------
# Stage C capture + classify overlap (task C part 3, 2026-09-15 survey
# redesign). No hardware: Stage 0, Stage A and Stage C-capture are all
# monkeypatched to synthesize their own output artifacts instantly, so what's
# under test is _run_survey's own wiring -- the capture thread, the
# stop_event handoff to run_incremental, and stage_status bookkeeping -- not
# any real capture or classify behaviour.
# ---------------------------------------------------------------------------


def _patch_through_stage_c(monkeypatch, *, run_incremental_result=(0, {}),
                           capture_rc=0, dispatch_rc=1):
    """Stubs Stage 0/A/C-capture/E so `_run_survey` reaches Stage C's
    overlap wiring and then stops (Stage E returns `dispatch_rc`, default
    nonzero so the test doesn't have to also fake a sqlite store)."""
    import json

    import tools.survey_classify as classify_tool
    import tools.survey_classify_capture as classify_capture_tool
    import tools.survey_dispatch_capture as dispatch_capture_tool
    import tools.survey_occupancy as occupancy_tool
    import tools.survey_sweep as sweep_tool

    def fake_sweep(argv):
        out = Path(argv[argv.index("--output-dir") + 1])
        (out / "manifest.jsonl").write_text("")
        return 0

    def fake_occupancy(argv):
        out = Path(argv[argv.index("--output-dir") + 1])
        (out / "blocks.jsonl").write_text("")
        (out / "summary.json").write_text(json.dumps({"psd_dir": "unused"}))
        return 0

    capture_calls: list[list[str]] = []

    def fake_capture(argv):
        capture_calls.append(argv)
        out = Path(argv[argv.index("--output-dir") + 1])
        (out / "manifest.json").write_text(json.dumps({
            "session_id": "TEST", "started_utc": "2026-09-15T00:00:00Z",
            "written_utc": "2026-09-15T00:00:00Z",
            "completion_status": "completed", "dwell_s": 0.25,
            "captures": [], "skipped_blocks": [],
        }))
        return capture_rc

    incremental_calls: list[dict] = []
    dispatch_calls: list[dict] = []
    published_rows = [
        {"technology": "gsm", "centre_hz": 946.4e6, "outcome": "classified",
         "margin_db": 12.0, "capture_index": 0},
    ]

    def fake_run_incremental(session_dir, masks_dir, output, technologies=None,
                             workers=8, poll_interval_s=1.0, stop_event=None,
                             on_capture_classified=None, nr_native_windows=False):
        # Waits for the (fake, near-instant) capture thread to signal it is
        # done, the same handoff a real classify loop relies on -- proves
        # _run_survey actually wires the two together rather than just
        # calling both in sequence with a stub in between.
        if stop_event is not None:
            stop_event.wait(timeout=5)
        incremental_calls.append({
            "session_dir": session_dir, "masks_dir": masks_dir, "output": output,
            "technologies": technologies, "stop_event_was_set":
                stop_event.is_set() if stop_event is not None else None,
            "had_block_callback": on_capture_classified is not None,
            "workers": workers,
        })
        # Pipelining: publish one block, the way the real loop publishes each
        # capture's rows as soon as they are written.
        if on_capture_classified is not None:
            on_capture_classified(0, list(published_rows))
        output.write_text("")
        return run_incremental_result

    def fake_dispatch(argv, *, row_batches=None):
        # Stage E must actually drain the feed; a consumer that ignores it
        # would leave the producer's rows unexamined and the overlap unproven.
        dispatch_calls.append({
            "batches": [list(b) for b in row_batches] if row_batches is not None else None,
        })
        return dispatch_rc

    monkeypatch.setattr(sweep_tool, "main", fake_sweep)
    monkeypatch.setattr(occupancy_tool, "main", fake_occupancy)
    monkeypatch.setattr(classify_capture_tool, "main", fake_capture)
    monkeypatch.setattr(classify_tool, "run_incremental", fake_run_incremental)
    monkeypatch.setattr(dispatch_capture_tool, "main", fake_dispatch)

    return capture_calls, incremental_calls, dispatch_calls


def test_stage_c_overlaps_capture_and_classify(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    capture_calls, incremental_calls, dispatch_calls = _patch_through_stage_c(monkeypatch)

    parser = cli.build_parser()
    args = parser.parse_args(["survey", "--sweep-id", "OVERLAP_TEST"])
    rc = cli._run_survey(args)

    assert rc == 1  # stopped at the stubbed Stage E
    assert len(capture_calls) == 1
    assert len(incremental_calls) == 1
    # The classify side really did observe the capture thread finish, via
    # the same stop_event -- not a stub that ran before or independently of
    # it.
    assert incremental_calls[0]["stop_event_was_set"] is True
    # Pipelining (step 3): Stage C-classify was given a per-block callback and
    # Stage E consumed the blocks it published, rather than re-reading a
    # finished scores.jsonl.
    assert incremental_calls[0]["had_block_callback"] is True
    assert len(dispatch_calls) == 1
    assert dispatch_calls[0]["batches"] == [[
        {"technology": "gsm", "centre_hz": 946.4e6, "outcome": "classified",
         "margin_db": 12.0, "capture_index": 0},
    ]]

    out_dir = tmp_path / "survey_out" / "OVERLAP_TEST"
    stage_c1_status = json.loads((out_dir / "classify" / "stage_status.json").read_text())
    stage_c2_status = json.loads(
        (out_dir / "classify" / "classify_stage_status.json").read_text()
    )
    assert stage_c1_status["status"] == "complete"
    assert stage_c2_status["status"] == "complete"
    assert stage_c2_status["completed_count"] == 0  # fake run_incremental's n_rows


def test_stage_c_capture_failure_is_reported_and_stops_the_survey(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, capture_rc=2)

    parser = cli.build_parser()
    args = parser.parse_args(["survey", "--sweep-id", "OVERLAP_FAIL_TEST"])
    rc = cli._run_survey(args)

    assert rc == 2
    out_dir = tmp_path / "survey_out" / "OVERLAP_FAIL_TEST"
    stage_c1_status = json.loads((out_dir / "classify" / "stage_status.json").read_text())
    assert stage_c1_status["status"] == "failed"


def test_stage_e_dispatch_timing_summary_folds_into_stage_status(tmp_path, monkeypatch):
    """Step 4 task 4: tools/survey_dispatch_capture.py's main() is called as
    a plain function, not a subprocess, so its own per-row timing summary
    (written next to scores.jsonl) is the only channel back to the
    stageE_dispatch StageStatus's `detail`."""
    monkeypatch.chdir(tmp_path)

    import tools.survey_dispatch_capture as dispatch_capture_tool

    def fake_dispatch_with_timings(argv, *, row_batches=None):
        if row_batches is not None:
            list(row_batches)   # drain the feed, as the real Stage E does
        scores_path = Path(argv[argv.index("--scores") + 1])
        (scores_path.parent / "dispatch_timings.json").write_text(json.dumps({
            "rows": [{"centre_hz": 800.0e6, "technology": "lte",
                      "capture_s": 12.3, "decode_s": 4.5}],
            "summary": {"lte": {"count": 1, "capture_s_total": 12.3,
                                 "decode_s_total": 4.5, "mean_s": 16.8}},
        }))
        return 0

    _patch_through_stage_c(monkeypatch, dispatch_rc=0)
    monkeypatch.setattr(dispatch_capture_tool, "main", fake_dispatch_with_timings)

    parser = cli.build_parser()
    args = parser.parse_args(["survey", "--sweep-id", "TIMING_TEST"])
    rc = cli._run_survey(args)

    assert rc == 0
    out_dir = tmp_path / "survey_out" / "TIMING_TEST"
    stage_e_status = json.loads(
        (out_dir / "classify" / "dispatch_stage_status.json").read_text()
    )
    assert stage_e_status["status"] == "complete"
    assert stage_e_status["detail"]["timing_by_technology"]["lte"]["count"] == 1
    assert stage_e_status["detail"]["timing_by_technology"]["lte"]["mean_s"] == 16.8


# ---------------------------------------------------------------------------
# Classification-IQ retention (2026-09-23): a finished survey deletes its own
# Stage C IQ (~20 GB/sweep), keeps every .sigmf-meta, honours --keep-iq.
# ---------------------------------------------------------------------------


def _fake_classify_iq(classify_dir: Path, n: int = 3) -> list[Path]:
    iq_dir = classify_dir / "raw_iq" / "ambiguous"
    iq_dir.mkdir(parents=True)
    for i in range(n):
        (iq_dir / f"S_b{i:03d}.sigmf-data").write_bytes(b"\0" * 64)
        (iq_dir / f"S_b{i:03d}.sigmf-meta").write_text(json.dumps({"global": {}}))
    return sorted(iq_dir.glob("*.sigmf-data"))


def test_purge_classification_iq_deletes_data_and_keeps_stamped_meta(tmp_path):
    classify_dir = tmp_path / "classify"
    data = _fake_classify_iq(classify_dir)
    cli._purge_classification_iq(classify_dir, keep=False)
    assert not any(p.exists() for p in data)
    for p in data:
        meta = json.loads(p.with_suffix(".sigmf-meta").read_text())
        assert meta["global"]["cellscan:iq_deleted"] is True
        assert meta["global"]["cellscan:iq_bytes"] == 64


def test_purge_classification_iq_keep_iq_retains_everything(tmp_path):
    classify_dir = tmp_path / "classify"
    data = _fake_classify_iq(classify_dir)
    cli._purge_classification_iq(classify_dir, keep=True)
    assert all(p.exists() for p in data)


def test_purge_classification_iq_never_touches_outside_classify_raw_iq(tmp_path):
    classify_dir = tmp_path / "classify"
    _fake_classify_iq(classify_dir)
    other = tmp_path / "ota_dataset" / "raw_iq" / "lte"
    other.mkdir(parents=True)
    keep_me = other / "X.sigmf-data"
    keep_me.write_bytes(b"\0")
    (other / "X.sigmf-meta").write_text("{}")
    cli._purge_classification_iq(classify_dir, keep=False)
    assert keep_me.exists()


def test_survey_failure_before_stage_e_success_retains_classification_iq(tmp_path, monkeypatch):
    """Stage E failing (rc != 0) must leave the IQ for --resume."""
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "RETAIN_TEST"])
    classify_dir = tmp_path / "survey_out" / "RETAIN_TEST" / "classify"
    classify_dir.mkdir(parents=True)
    data = _fake_classify_iq(classify_dir)
    assert cli._run_survey(args) == 1
    assert all(p.exists() for p in data)


# ---------------------------------------------------------------------------
# Survey speed plan phase 3: --decode-workers / --decode-hints forwarding
# ---------------------------------------------------------------------------


def test_survey_forwards_decode_workers_and_decode_hints_to_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    import tools.survey_dispatch_capture as dispatch_capture_tool

    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)

    args = cli.build_parser().parse_args([
        "survey", "--sweep-id", "HINTS_TEST",
        "--decode-workers", "4", "--decode-hints",
    ])
    cli._run_survey(args)

    assert argvs, "dispatch never ran"
    argv = argvs[0]
    assert "--decode-workers" in argv
    assert argv[argv.index("--decode-workers") + 1] == "4"
    assert "--decode-hints" in argv


def test_survey_forwards_lte_srsue_retry_flags_to_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    import tools.survey_dispatch_capture as dispatch_capture_tool

    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)

    args = cli.build_parser().parse_args([
        "survey", "--sweep-id", "SRSUE_RETRY_TEST",
        "--lte-srsue-retry", "--lte-srsue-retry-timeout-s", "12.5",
        "--lte-srsue-retry-on-no-cell",
    ])
    cli._run_survey(args)

    assert argvs, "dispatch never ran"
    argv = argvs[0]
    assert "--lte-srsue-retry" in argv
    assert "--lte-srsue-retry-timeout-s" in argv
    assert argv[argv.index("--lte-srsue-retry-timeout-s") + 1] == "12.5"
    assert "--lte-srsue-retry-on-no-cell" in argv


def test_survey_default_does_not_forward_lte_srsue_retry_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    import tools.survey_dispatch_capture as dispatch_capture_tool

    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)

    args = cli.build_parser().parse_args(["survey", "--sweep-id", "NO_SRSUE_RETRY_TEST"])
    cli._run_survey(args)

    assert argvs, "dispatch never ran"
    argv = argvs[0]
    assert "--lte-srsue-retry" not in argv
    assert "--lte-srsue-retry-timeout-s" not in argv
    assert "--lte-srsue-retry-on-no-cell" not in argv


def test_survey_default_does_not_forward_decode_workers(tmp_path, monkeypatch):
    """--decode-workers not given -> dispatch sees its own default,
    unchanged. --decode-hints is always forwarded explicitly (operator
    decision 2026-09-26: on by default), so it is asserted separately
    below rather than asserted absent here."""
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    import tools.survey_dispatch_capture as dispatch_capture_tool

    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)

    args = cli.build_parser().parse_args(["survey", "--sweep-id", "NO_HINTS_TEST"])
    cli._run_survey(args)

    assert argvs, "dispatch never ran"
    argv = argvs[0]
    # M35 phase 2 (D85): 'auto' is resolved from the host profile and always
    # forwarded as an integer (this test used to assert the flag was absent).
    assert "--decode-workers" in argv
    assert argv[argv.index("--decode-workers") + 1].isdigit()
    # On by default (operator decision 2026-09-26): always forwarded
    # explicitly rather than left implicit, so cellscan.cli's own default
    # can never silently drift out of sync with the dispatch tool's.
    assert "--decode-hints" in argv
    assert "--no-decode-hints" not in argv


def test_survey_no_decode_hints_forwards_the_kill_switch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    import tools.survey_dispatch_capture as dispatch_capture_tool

    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)

    args = cli.build_parser().parse_args([
        "survey", "--sweep-id", "NO_DECODE_HINTS_TEST", "--no-decode-hints",
    ])
    cli._run_survey(args)

    assert argvs, "dispatch never ran"
    argv = argvs[0]
    assert "--no-decode-hints" in argv
    assert "--decode-hints" not in argv


def test_survey_parser_decode_hint_defaults():
    args = cli.build_parser().parse_args(["survey"])
    assert args.decode_workers == "auto"  # M35 phase 2 (D85); was None
    # Operator decision 2026-09-26: hints on by default, --no-decode-hints
    # is the kill switch.
    assert args.decode_hints is True
    assert args.lte_srsue_retry is False
    assert args.lte_srsue_retry_timeout_s is None
    assert args.lte_srsue_retry_on_no_cell is False


# ---------------------------------------------------------------------------
# M21.2: --lte-thin-decoder (survey) / --thin-decoder (cellscan lte), default ON since 2026-10-02
# ---------------------------------------------------------------------------


def test_thin_decoder_flags_default_on():
    assert cli.build_parser().parse_args(["survey"]).lte_thin_decoder is True
    parser = cli.build_parser()
    assert parser.parse_args(["survey", "--lte-thin-decoder"]).lte_thin_decoder is True
    assert parser.parse_args(["survey", "--no-lte-thin-decoder"]).lte_thin_decoder is False
    lte = ["lte", "--centre-freq", "1845.0e6", "--bandwidth", "20e6", "--band", "3"]
    assert parser.parse_args(lte).thin_decoder is True
    assert parser.parse_args([*lte, "--thin-decoder"]).thin_decoder is True
    assert parser.parse_args([*lte, "--no-thin-decoder"]).thin_decoder is False


@pytest.mark.parametrize(
    "flags,expected,absent",
    [
        ([], "--lte-thin-decoder", "--no-lte-thin-decoder"),
        (["--lte-thin-decoder"], "--lte-thin-decoder", "--no-lte-thin-decoder"),
        (["--no-lte-thin-decoder"], "--no-lte-thin-decoder", "--lte-thin-decoder"),
    ],
)
def test_survey_forwards_the_thin_decoder_flag_explicitly_both_ways(
    tmp_path, monkeypatch, flags, expected, absent
):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    import tools.survey_dispatch_capture as dispatch_capture_tool

    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "THIN_FLAG_TEST", *flags])
    cli._run_survey(args)

    assert argvs, "dispatch never ran"
    assert expected in argvs[0] and absent not in argvs[0]


def test_lte_single_frequency_passes_thin_decoder_to_the_plugin(monkeypatch, tmp_path):
    seen: dict = {}

    class Stop(Exception):
        pass

    def fake_register(**kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(cli, "register_lte_plugin", fake_register)
    for flags, want in (([], True), (["--thin-decoder"], True), (["--no-thin-decoder"], False)):
        args = cli.build_parser().parse_args(
            ["lte", "--centre-freq", "1845.0e6", "--bandwidth", "20e6", "--band", "3", *flags])
        with pytest.raises(Stop):
            cli._run_lte(args)
        assert seen["thin_decoder"] is want and seen["srsue_retry"] is False


# ---------------------------------------------------------------------------
# M24: run.json and `running` stage records (stubbed stages, no hardware)
# ---------------------------------------------------------------------------


def test_survey_writes_run_json_before_stage_zero_and_finalises(tmp_path, monkeypatch):
    import tools.survey_sweep as sweep_tool

    monkeypatch.chdir(tmp_path)
    seen: dict = {}

    def fake_sweep(argv):
        out = Path(argv[argv.index("--output-dir") + 1]).parent
        seen["at_stage0"] = json.loads((out / "run.json").read_text())
        status = json.loads((out / "psd" / "stage_status.json").read_text())
        seen["stage0_status_at_start"] = status["status"]
        return 1

    monkeypatch.setattr(sweep_tool, "main", fake_sweep)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "RUNREC_CLI"])
    assert cli._run_survey(args) == 1

    assert seen["at_stage0"]["state"] == "running"
    assert seen["at_stage0"]["stage"] == "stage0"
    assert seen["at_stage0"]["sweep_id"] == "RUNREC_CLI"
    assert seen["stage0_status_at_start"] == "running"
    final = json.loads((tmp_path / "survey_out" / "RUNREC_CLI" / "run.json").read_text())
    assert (final["state"], final["exit_code"]) == ("failed", 1)


def test_survey_refuses_when_the_run_record_cannot_be_written(tmp_path, monkeypatch):
    import tools.survey_sweep as sweep_tool

    monkeypatch.chdir(tmp_path)
    calls: list = []
    monkeypatch.setattr(sweep_tool, "main", lambda argv: calls.append(argv) or 0)
    monkeypatch.setattr(RunRecorder, "start",
                        lambda self: (_ for _ in ()).throw(OSError("read-only filesystem")))
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "RUNREC_NOWRITE"])
    assert cli._run_survey(args) == 1
    assert calls == [], "nothing may be captured without a durable run record"


def test_every_stage_records_running_at_start_including_classify(tmp_path, monkeypatch):
    """M24: the Stage C classify record exists, `running`, while classification
    is in progress -- not only after it ends."""
    monkeypatch.chdir(tmp_path)
    import tools.survey_classify as classify_tool
    import tools.survey_dispatch_capture as dispatch_capture_tool

    _patch_through_stage_c(monkeypatch)
    observed: dict[str, dict] = {}
    out_dir = tmp_path / "survey_out" / "RUNNING_AT_START"
    classify_dir = out_dir / "classify"
    original_incremental = classify_tool.run_incremental

    def watching_incremental(session_dir, masks_dir, output, **kw):
        observed["classify"] = json.loads((classify_dir / "classify_stage_status.json").read_text())
        observed["capture"] = json.loads((classify_dir / "stage_status.json").read_text())
        observed["run"] = json.loads((out_dir / "run.json").read_text())
        return original_incremental(session_dir, masks_dir, output, **kw)

    def watching_dispatch(argv, *, row_batches=None):
        if row_batches is not None:
            list(row_batches)
        observed["stageE"] = json.loads((classify_dir / "dispatch_stage_status.json").read_text())
        return 1

    monkeypatch.setattr(classify_tool, "run_incremental", watching_incremental)
    monkeypatch.setattr(dispatch_capture_tool, "main", watching_dispatch)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "RUNNING_AT_START"])
    assert cli._run_survey(args) == 1

    assert observed["classify"]["status"] == "running"
    assert observed["classify"]["finished_utc"] is None
    assert observed["capture"]["status"] in ("running", "complete")
    assert observed["stageE"]["status"] == "running"
    assert observed["run"]["state"] == "running"
    # ...and the final classify record still closes out as before.
    final = json.loads((classify_dir / "classify_stage_status.json").read_text())
    assert final["status"] == "complete" and final["finished_utc"]
    assert final["started_utc"] == observed["classify"]["started_utc"]
    assert final["detail"]["overlapped_with"] == ["stageC_capture", "stageE_dispatch"]


def test_a_failed_capture_closes_the_running_classify_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, capture_rc=2)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "CAPFAIL_CLASSIFY"])
    assert cli._run_survey(args) == 2
    out_dir = tmp_path / "survey_out" / "CAPFAIL_CLASSIFY"
    classify = json.loads((out_dir / "classify" / "classify_stage_status.json").read_text())
    assert classify["status"] == "failed"
    assert json.loads((out_dir / "run.json").read_text())["state"] == "failed"


# ---------------------------------------------------------------------------
# M35 phase 2 (D85): worker counts resolved from the host and recorded
# ---------------------------------------------------------------------------


def test_survey_forwards_explicit_classify_workers_and_records_host_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CELLSCAN_TIMEOUT_SCALE", raising=False)
    _capture, incremental_calls, dispatch_calls = _patch_through_stage_c(monkeypatch)
    import tools.survey_dispatch_capture as dispatch_capture_tool
    argvs: list[list[str]] = []
    original = dispatch_capture_tool.main
    monkeypatch.setattr(dispatch_capture_tool, "main",
                        lambda argv, *, row_batches=None: (argvs.append(argv),
                                                           original(argv, row_batches=row_batches))[1])
    args = cli.build_parser().parse_args(
        ["survey", "--sweep-id", "WORKERS_TEST", "--classify-workers", "3", "--decode-workers", "1"])
    cli._run_survey(args)
    assert incremental_calls[0]["workers"] == 3
    assert argvs[0][argvs[0].index("--decode-workers") + 1] == "1"
    from cellscan.survey.run_record import read_run_record
    record = read_run_record(Path("survey_out/WORKERS_TEST/run.json"))
    assert record.host_config is not None
    assert record.host_config["workers"]["classify"] == 3
    assert record.host_config["workers"]["classify_source"] == "explicit"
    assert record.host_config["timeout_scale"] == 1.0
    assert record.host_config["guard_cpus"]


def test_survey_default_workers_are_resolved_not_hard_coded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _capture, incremental_calls, _dispatch = _patch_through_stage_c(monkeypatch)
    from cellscan.survey import host_profile
    fixed = host_profile.ResolvedWorkers(
        classify=5, decode=1, classify_auto=5, decode_auto=1, classify_source="auto",
        decode_source="auto", estimated_rss_gib=1.0)
    monkeypatch.setattr(host_profile, "resolve_workers", lambda *a, **k: fixed)
    cli._run_survey(cli.build_parser().parse_args(["survey", "--sweep-id", "AUTO_TEST"]))
    assert incremental_calls[0]["workers"] == 5
