# SPDX-License-Identifier: AGPL-3.0-or-later
"""cellscan/survey/run_record.py -- the durable run record (M24).

No hardware, no real survey: liveness is exercised through injected probes,
the writer through tmp paths, and the CLI wiring through the same stubbed
stages tests/test_cli.py uses.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cellscan.survey import run_record as rr
from cellscan.survey.run_record import (
    Liveness,
    Probes,
    RunRecord,
    RunRecorder,
    RunRecordError,
    RunState,
    assess_run_dir,
    classify_liveness,
    discover_runs,
    parse_proc_stat,
    parse_run_record,
    protected_sweep_ids_from_runs,
)

NOW = datetime(2026, 10, 4, 12, 0, 0, tzinfo=UTC)
HOST = "testhost"
BOOT = "boot-aaaa"
PID = 4321
TICKS = 987654


def _probes(*, boot=BOOT, ticks: dict[int, int] | None = None, now=NOW, host=HOST,
            ticks_error: Exception | None = None) -> Probes:
    table = {PID: TICKS} if ticks is None else ticks

    def pid_ticks(pid: int) -> int | None:
        if ticks_error is not None:
            raise ticks_error
        return table.get(pid)

    return Probes(boot_id=lambda: boot, pid_start_ticks=pid_ticks,
                  now=lambda: now, hostname=lambda: host)


def _record(*, state="running", heartbeat_age_s=1.0, boot=BOOT, host=HOST, pid=PID,
            ticks=TICKS, interval=5.0, **extra) -> RunRecord:
    beat = NOW - timedelta(seconds=heartbeat_age_s)
    fields = dict(
        schema_version=1, sweep_id="SWEEP_T", pid=pid, start_ticks=ticks, boot_id=boot,
        hostname=host, output_dir="/x/SWEEP_T", started_utc=rr._utc_text(NOW - timedelta(hours=1)),
        heartbeat_utc=rr._utc_text(beat), heartbeat_interval_s=interval, stage="stage0",
        state=state,
    )
    fields.update(extra)
    return RunRecord(**fields)


def _write(sweep_dir: Path, record: RunRecord | str) -> Path:
    sweep_dir.mkdir(parents=True, exist_ok=True)
    path = sweep_dir / "run.json"
    path.write_text(record if isinstance(record, str) else json.dumps(record.to_dict()))
    return path


# -- /proc parsing ---------------------------------------------------------------


def test_parse_proc_stat_plain():
    line = "123 (python3) S 1 123 123 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 4 0 55555 1000 100 18446744073709551615"
    assert parse_proc_stat(line) == ("S", 55555)


def test_parse_proc_stat_comm_with_spaces_and_parentheses():
    line = "9 (we ird) (name) R 1 9 9 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 777 1 1 0"
    assert parse_proc_stat(line) == ("R", 777)


@pytest.mark.parametrize("bad", ["", "no parenthesis here", "1 (x) S 1 2"])
def test_parse_proc_stat_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_proc_stat(bad)


def test_real_proc_probe_reads_this_process():
    if not Path("/proc/self/stat").exists():
        pytest.skip("needs /proc")
    ticks = rr.read_pid_start_ticks(os.getpid())
    assert isinstance(ticks, int) and ticks > 0
    assert rr.read_pid_start_ticks(2**22 + 12345) is None   # beyond pid_max: absent
    assert rr.read_boot_id()


# -- liveness ----------------------------------------------------------------------


def test_running_with_matching_pid_and_ticks_is_live_whatever_the_heartbeat_age():
    for age in (0.5, 30.0, 86400.0):
        assert classify_liveness(_record(heartbeat_age_s=age), _probes()) is Liveness.LIVE


def test_crashed_run_pid_gone_and_heartbeat_old_is_stale():
    probes = _probes(ticks={})
    assert classify_liveness(_record(heartbeat_age_s=600), probes) is Liveness.STALE


def test_pid_reuse_different_start_ticks_is_stale_once_heartbeat_is_old():
    probes = _probes(ticks={PID: TICKS + 1})
    assert classify_liveness(_record(heartbeat_age_s=600), probes) is Liveness.STALE


def test_different_boot_id_is_stale_even_when_pid_and_ticks_match():
    assert classify_liveness(_record(boot="boot-OLD", heartbeat_age_s=1), _probes()) is Liveness.STALE


def test_pid_gone_with_fresh_heartbeat_is_unknown_not_stale():
    grace = rr.HEARTBEAT_INTERVAL_S * rr.HEARTBEAT_GRACE_INTERVALS
    probes = _probes(ticks={})
    assert classify_liveness(_record(heartbeat_age_s=1.0), probes) is Liveness.UNKNOWN
    assert classify_liveness(_record(heartbeat_age_s=grace - 0.5), probes) is Liveness.UNKNOWN
    assert classify_liveness(_record(heartbeat_age_s=grace + 0.5), probes) is Liveness.STALE


def test_pid_reuse_with_fresh_heartbeat_is_unknown():
    probes = _probes(ticks={PID: TICKS + 1})
    assert classify_liveness(_record(heartbeat_age_s=1.0), probes) is Liveness.UNKNOWN


@pytest.mark.parametrize("state", ["complete", "failed", "interrupted"])
def test_a_recorded_final_state_is_finished(state):
    rec = _record(state=state, exit_code=0 if state == "complete" else 1, heartbeat_age_s=9999)
    assert classify_liveness(rec, _probes(ticks={})) is Liveness.FINISHED


def test_different_hostname_is_unknown():
    assert classify_liveness(_record(host="elsewhere"), _probes()) is Liveness.UNKNOWN


def test_proc_not_readable_is_unknown():
    probes = _probes(ticks_error=PermissionError("/proc hidden"))
    assert classify_liveness(_record(), probes) is Liveness.UNKNOWN
    garbled = _probes(ticks_error=ValueError("bad stat line"))
    assert classify_liveness(_record(), garbled) is Liveness.UNKNOWN


def test_no_record_is_unknown():
    assert classify_liveness(None, _probes()) is Liveness.UNKNOWN


def test_unparseable_heartbeat_is_unknown_via_parse_error():
    text = json.dumps(_record().to_dict() | {"heartbeat_utc": "yesterday"})
    with pytest.raises(RunRecordError):
        parse_run_record(text)


# -- parsing / assessing run.json on disk --------------------------------------------


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("pid"),
    lambda d: d.update(pid="4321"),
    lambda d: d.update(pid=True),
    lambda d: d.update(start_ticks=None),
    lambda d: d.update(state="exploded"),
    lambda d: d.update(schema_version=99),
    lambda d: d.update(heartbeat_interval_s=0),
    lambda d: d.pop("boot_id"),
])
def test_missing_or_wrongly_typed_fields_are_rejected(mutate):
    doc = _record().to_dict()
    mutate(doc)
    with pytest.raises(RunRecordError):
        parse_run_record(json.dumps(doc))


def test_corrupt_unreadable_and_non_object_run_json_assess_as_unknown(tmp_path):
    for name, text in (("corrupt", "{not json"), ("array", "[1, 2]"), ("empty", "")):
        _write(tmp_path / name, text)
        a = assess_run_dir(tmp_path / name, _probes())
        assert a is not None and a.liveness is Liveness.UNKNOWN and a.protected
        assert a.record is None and a.reason
    # unreadable: run.json is a directory
    (tmp_path / "isdir" / "run.json").mkdir(parents=True)
    a = assess_run_dir(tmp_path / "isdir", _probes())
    assert a is not None and a.liveness is Liveness.UNKNOWN


def test_no_run_json_means_legacy_none(tmp_path):
    (tmp_path / "LEGACY").mkdir()
    assert assess_run_dir(tmp_path / "LEGACY", _probes()) is None
    assert discover_runs(tmp_path, _probes()) == []
    assert protected_sweep_ids_from_runs(tmp_path, _probes()) == set()


def test_discover_and_protected_ids(tmp_path):
    _write(tmp_path / "LIVE", _record(sweep_id="LIVE"))
    _write(tmp_path / "DEAD", _record(sweep_id="DEAD", pid=999, heartbeat_age_s=900))
    _write(tmp_path / "DONE", _record(sweep_id="DONE", state="complete", exit_code=0))
    _write(tmp_path / "BAD", "garbage")
    (tmp_path / "LEGACY").mkdir()
    probes = _probes()
    verdicts = {a.path.parent.name: a.liveness for a in discover_runs(tmp_path, probes)}
    assert verdicts == {
        "LIVE": Liveness.LIVE, "DEAD": Liveness.STALE,
        "DONE": Liveness.FINISHED, "BAD": Liveness.UNKNOWN,
    }
    assert protected_sweep_ids_from_runs(tmp_path, probes) == {"LIVE", "BAD"}


# -- writing ------------------------------------------------------------------------------


def test_recorder_writes_a_valid_running_record_and_final_state(tmp_path):
    rec = RunRecorder(tmp_path, "SWEEP_W", heartbeat_interval_s=60)
    rec.start()
    try:
        doc = json.loads((tmp_path / "run.json").read_text())
        assert doc["state"] == "running" and doc["pid"] == os.getpid()
        assert doc["stage"] == "starting" and doc["schema_version"] == 1
        assert doc["start_ticks"] == rr.read_pid_start_ticks(os.getpid())
        assert doc["boot_id"] == rr.read_boot_id() and doc["exit_code"] is None
        rec.set_stage("stage0")
        assert json.loads((tmp_path / "run.json").read_text())["stage"] == "stage0"
        assert assess_run_dir(tmp_path).liveness is Liveness.LIVE
        rec.finish_from_exit_code(0)
        rec.finish(RunState.FAILED, 9)       # first final state wins
        rec.set_stage("ignored")
        final = json.loads((tmp_path / "run.json").read_text())
        assert final["state"] == "complete" and final["exit_code"] == 0
        assert final["stage"] == "stage0" and final["finished_utc"]
        assert assess_run_dir(tmp_path).liveness is Liveness.FINISHED
    finally:
        rec.finish(RunState.FAILED, 1)


def test_heartbeat_thread_refreshes_the_timestamp(tmp_path):
    rec = RunRecorder(tmp_path, "SWEEP_H", heartbeat_interval_s=0.05)
    rec.start()
    try:
        first = json.loads((tmp_path / "run.json").read_text())["heartbeat_utc"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if json.loads((tmp_path / "run.json").read_text())["heartbeat_utc"] != first:
                break
            time.sleep(0.05)
        else:
            pytest.fail("heartbeat never advanced")
    finally:
        rec.finish(RunState.FAILED, 1)


def test_atomic_write_failure_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    rr.write_record_atomic(path, _record(stage="before"))
    monkeypatch.setattr(rr.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        rr.write_record_atomic(path, _record(stage="after"))
    assert json.loads(path.read_text())["stage"] == "before"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.json"]


def test_atomic_write_never_exposes_a_partial_file(tmp_path):
    path = tmp_path / "run.json"
    for i in range(50):
        rr.write_record_atomic(path, _record(stage=f"s{i}"))
        assert parse_run_record(path.read_text()).stage == f"s{i}"
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]


def test_resume_takes_over_an_existing_record_with_the_new_pid(tmp_path):
    _write(tmp_path, _record(sweep_id="OLD", pid=1, state="interrupted", exit_code=143))
    rec = RunRecorder(tmp_path, "SWEEP_R", heartbeat_interval_s=60)
    rec.start()
    try:
        doc = json.loads((tmp_path / "run.json").read_text())
        assert doc["pid"] == os.getpid() and doc["state"] == "running"
        assert doc["sweep_id"] == "SWEEP_R" and doc["exit_code"] is None
    finally:
        rec.finish(RunState.FAILED, 1)


def test_observing_records_each_observable_exit(tmp_path):
    def run(body):
        d = tmp_path / body.__name__
        d.mkdir()
        rec = RunRecorder(d, body.__name__, heartbeat_interval_s=60)
        try:
            with rec.observing():
                body(rec)
        except BaseException:
            pass
        return json.loads((d / "run.json").read_text())

    def normal(rec): rec.finish_from_exit_code(0)
    def nonzero(rec): rec.finish_from_exit_code(3)
    def raises(rec): raise RuntimeError("boom")
    def keyboard(rec): raise KeyboardInterrupt
    def exits(rec): raise SystemExit(2)
    def forgot(rec): pass

    assert run(normal)["state"] == "complete"
    d = run(nonzero)
    assert (d["state"], d["exit_code"]) == ("failed", 3)
    d = run(raises)
    assert d["state"] == "failed" and "RuntimeError: boom" in d["error"]
    d = run(keyboard)
    assert (d["state"], d["exit_code"]) == ("interrupted", 130)
    d = run(exits)
    assert (d["state"], d["exit_code"]) == ("failed", 2)
    assert run(forgot)["state"] == "failed"


def test_sigterm_handler_records_interrupted_then_chains_to_the_previous_handler(tmp_path):
    chained: list[int] = []
    original = signal.signal(signal.SIGTERM, lambda s, f: chained.append(s))
    try:
        rec = RunRecorder(tmp_path, "SWEEP_S", heartbeat_interval_s=60)
        with rec.observing():
            os.kill(os.getpid(), signal.SIGTERM)
            deadline = time.monotonic() + 5
            while not chained and time.monotonic() < deadline:
                time.sleep(0.01)
        doc = json.loads((tmp_path / "run.json").read_text())
        assert chained == [signal.SIGTERM]
        assert (doc["state"], doc["exit_code"]) == ("interrupted", 143)
        # the handler the test installed is back in place afterwards
        assert callable(signal.getsignal(signal.SIGTERM))
    finally:
        signal.signal(signal.SIGTERM, original)


def test_a_real_sigterm_kills_the_process_as_before_and_leaves_interrupted(tmp_path):
    import subprocess
    code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from cellscan.survey.run_record import RunRecorder\n"
        f"rec = RunRecorder(Path({str(tmp_path)!r}), 'SWEEP_K', heartbeat_interval_s=60)\n"
        "with rec.observing():\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                            cwd=Path(__file__).resolve().parent.parent)
    try:
        assert proc.stdout.readline().strip() == "ready"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == -signal.SIGTERM        # still dies by the signal
    finally:
        if proc.poll() is None:
            proc.kill()
    doc = json.loads((tmp_path / "run.json").read_text())
    assert (doc["state"], doc["exit_code"]) == ("interrupted", 143)


def test_a_sigkilled_process_leaves_running_which_reads_stale(tmp_path):
    """SIGKILL cannot be observed: the record stays `running` and the
    liveness function, not the writer, reports it stale."""
    import subprocess
    code = (
        "import time\n"
        "from pathlib import Path\n"
        "from cellscan.survey.run_record import RunRecorder\n"
        f"rec = RunRecorder(Path({str(tmp_path)!r}), 'SWEEP_9', heartbeat_interval_s=0.05)\n"
        "rec.start(); print('ready', flush=True); time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                            cwd=Path(__file__).resolve().parent.parent)
    try:
        assert proc.stdout.readline().strip() == "ready"
        assert assess_run_dir(tmp_path).liveness is Liveness.LIVE
        proc.kill()
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert json.loads((tmp_path / "run.json").read_text())["state"] == "running"
    later = _probes(now=datetime.now(UTC) + timedelta(minutes=5), host=rr.socket.gethostname(),
                    boot=rr.read_boot_id(), ticks={})
    assert assess_run_dir(tmp_path, later).liveness is Liveness.STALE
