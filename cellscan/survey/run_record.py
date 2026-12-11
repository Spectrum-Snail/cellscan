# SPDX-License-Identifier: AGPL-3.0-or-later
"""Durable run record: `survey_out/<sweep-id>/run.json` (M24).

This module is bookkeeping only. It makes no RF, DSP or classification
decision and changes no survey behaviour; the one thing it adds to a sweep is
the file. Every write is temp-file + `os.replace` in the same directory, the
pattern `stage_status.py` already uses, so a reader never sees a torn file.

Liveness (`classify_liveness`) is a pure function of the parsed record and
injectable probes, so it is tested without a process table. A run whose state
cannot be established is `unknown` and is treated as protected by every
caller: when in doubt, IQ is not deletable (CLAUDE.md rule 8, rule 10).
"""

from __future__ import annotations

import enum
import itertools
import json
import logging
import os
import signal
import socket
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

RUN_RECORD_FILENAME = "run.json"
RUN_RECORD_SCHEMA_VERSION = 1

# How often the daemon heartbeat thread refreshes `heartbeat_utc`. Recorded in
# the file so a reader judges age against the writer's own interval.
HEARTBEAT_INTERVAL_S = 5.0
# A run whose pid is gone (or whose start ticks differ) is only declared
# `stale` once its last heartbeat is older than this many intervals; younger
# than that the pid may simply have exited a moment ago or /proc may be
# racing, so the answer is `unknown` (still protected).
HEARTBEAT_GRACE_INTERVALS = 3

# /proc/<pid>/stat: after the closing parenthesis of the comm field, the
# remaining fields start at field 3 (state); starttime is field 22 (proc(5)).
_STAT_FIELD_STATE = 3
_STAT_FIELD_STARTTIME = 22

_TEMP_COUNTER = itertools.count()
_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")

# SIGTERM exit status as a shell reports it (128 + signal number), recorded as
# the exit code of an `interrupted` run that the process could observe.
_SIGNAL_EXIT_BASE = 128
_SIGINT_EXIT_CODE = _SIGNAL_EXIT_BASE + int(signal.SIGINT)


class RunState:
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    INTERRUPTED = "interrupted"

    ALL = frozenset({RUNNING, COMPLETE, FAILED, INTERRUPTED})
    FINAL = frozenset({COMPLETE, FAILED, INTERRUPTED})


class Liveness(enum.StrEnum):
    LIVE = "live"
    STALE = "stale"
    FINISHED = "finished"
    UNKNOWN = "unknown"


class RunRecordError(ValueError):
    """A `run.json` that cannot be trusted: unreadable, corrupt, missing a
    required field or carrying a value of the wrong type."""


@dataclass(frozen=True)
class RunRecord:
    schema_version: int
    sweep_id: str
    pid: int
    start_ticks: int
    boot_id: str
    hostname: str
    output_dir: str
    started_utc: str
    heartbeat_utc: str
    heartbeat_interval_s: float
    stage: str
    state: str
    exit_code: int | None = None
    finished_utc: str | None = None
    error: str | None = None
    # M30 (D75), additive and optional -- `schema_version` stays 1 and a v1
    # file without them parses as `None`. `failed_stage` is the stage that
    # failed or was in flight when the run was interrupted (`stage` keeps its
    # meaning: the stage current when the record was last written).
    # `min_free_disk_gb` is the smallest free space seen on the survey's data
    # filesystem (guard CSV and in-sweep floor checks), recorded at the end.
    failed_stage: str | None = None
    min_free_disk_gb: float | None = None
    # M35 phase 2 (D85), additive and optional -- `schema_version` stays 1.
    # The host profile, resolved worker counts, guard CPU list and timeout
    # scale this sweep ran with (`host_profile.resolved_config_dict`). A v1
    # file without it parses as `None`; readers ignore unknown keys.
    host_config: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# -- parsing ------------------------------------------------------------------


def _utc_text(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc(text: str) -> datetime:
    """An ISO-8601 UTC timestamp as written by `_utc_text`; raises
    `ValueError` for anything else."""
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp {text!r} has no UTC offset")
    return parsed


def _require(raw: dict[str, Any], name: str, kind: type, *, allow_none: bool = False) -> Any:
    if name not in raw:
        raise RunRecordError(f"missing required field {name!r}")
    value = raw[name]
    if value is None and allow_none:
        return None
    # bool is an int subclass; a boolean pid or tick count is a corrupt file.
    if isinstance(value, bool) or not isinstance(value, kind):
        raise RunRecordError(
            f"field {name!r} has type {type(value).__name__}, expected {kind.__name__}"
        )
    return value


def _optional_number(raw: dict[str, Any], name: str) -> float | None:
    if raw.get(name) is None:
        return None
    value = raw[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RunRecordError(f"field {name!r} must be a number or null")
    return float(value)


def _optional_object(raw: dict[str, Any], name: str) -> dict[str, Any] | None:
    value = raw.get(name)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise RunRecordError(f"field {name!r} must be an object or null")
    return value


def parse_run_record(text: str) -> RunRecord:
    """Pure: the text of a `run.json` -> a `RunRecord`, or `RunRecordError`."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RunRecordError(f"not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise RunRecordError("top-level value is not an object")

    schema_version = _require(raw, "schema_version", int)
    if schema_version != RUN_RECORD_SCHEMA_VERSION:
        raise RunRecordError(f"unsupported schema_version {schema_version}")
    interval = raw.get("heartbeat_interval_s")
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or interval <= 0:
        raise RunRecordError("field 'heartbeat_interval_s' must be a positive number")
    state = _require(raw, "state", str)
    if state not in RunState.ALL:
        raise RunRecordError(f"unknown state {state!r}")
    record = RunRecord(
        schema_version=schema_version,
        sweep_id=_require(raw, "sweep_id", str),
        pid=_require(raw, "pid", int),
        start_ticks=_require(raw, "start_ticks", int),
        boot_id=_require(raw, "boot_id", str),
        hostname=_require(raw, "hostname", str),
        output_dir=_require(raw, "output_dir", str),
        started_utc=_require(raw, "started_utc", str),
        heartbeat_utc=_require(raw, "heartbeat_utc", str),
        heartbeat_interval_s=float(interval),
        stage=_require(raw, "stage", str),
        state=state,
        exit_code=_require(raw, "exit_code", int, allow_none=True) if "exit_code" in raw else None,
        finished_utc=(
            _require(raw, "finished_utc", str, allow_none=True) if "finished_utc" in raw else None
        ),
        error=_require(raw, "error", str, allow_none=True) if "error" in raw else None,
        failed_stage=(
            _require(raw, "failed_stage", str, allow_none=True) if "failed_stage" in raw else None
        ),
        min_free_disk_gb=_optional_number(raw, "min_free_disk_gb"),
        host_config=_optional_object(raw, "host_config"),
    )
    for name in ("started_utc", "heartbeat_utc"):
        try:
            parse_utc(getattr(record, name))
        except ValueError as exc:
            raise RunRecordError(f"field {name!r} is not a UTC timestamp: {exc}") from exc
    return record


def read_run_record(path: Path) -> RunRecord:
    """Read and parse `path`; `RunRecordError` for anything unreadable or
    untrustworthy (including a permissions failure)."""
    try:
        text = path.read_text()
    except OSError as exc:
        raise RunRecordError(f"cannot read {path}: {exc}") from exc
    return parse_run_record(text)


def parse_proc_stat(text: str) -> tuple[str, int]:
    """Pure: the text of `/proc/<pid>/stat` -> (state letter, start ticks).

    The comm field (2) is parenthesised and may itself contain spaces and
    parentheses, so the split is made at the *last* closing parenthesis.
    Raises `ValueError` for a line that does not have the expected shape.
    """
    _head, sep, tail = text.rpartition(")")
    if not sep:
        raise ValueError("no closing parenthesis in /proc stat line")
    fields = tail.split()
    index = _STAT_FIELD_STARTTIME - _STAT_FIELD_STATE
    if len(fields) <= index:
        raise ValueError(f"/proc stat line has only {len(fields) + _STAT_FIELD_STATE - 1} fields")
    return fields[0], int(fields[index])


# -- probes -------------------------------------------------------------------


def read_pid_start_ticks(pid: int, proc_root: Path = Path("/proc")) -> int | None:
    """Start ticks of `pid`, or `None` when no live process has that pid
    (absent, or a zombie that is already dead). Raises `OSError` when /proc
    itself cannot be read and `ValueError` for an unparseable stat line;
    callers treat both as `unknown`, never as `absent`."""
    try:
        text = (proc_root / str(pid) / "stat").read_text()
    except (FileNotFoundError, ProcessLookupError, NotADirectoryError):
        return None
    state, ticks = parse_proc_stat(text)
    if state in ("Z", "X"):
        return None
    return ticks


def read_boot_id(path: Path = _BOOT_ID_PATH) -> str:
    return path.read_text().strip()


@dataclass(frozen=True)
class Probes:
    """Everything `classify_liveness` observes, injectable for tests."""

    boot_id: Callable[[], str]
    pid_start_ticks: Callable[[int], int | None]
    now: Callable[[], datetime]
    hostname: Callable[[], str]


def default_probes() -> Probes:
    return Probes(
        boot_id=read_boot_id,
        pid_start_ticks=read_pid_start_ticks,
        now=lambda: datetime.now(UTC),
        hostname=socket.gethostname,
    )


# -- liveness -----------------------------------------------------------------


def classify_liveness(record: RunRecord | None, probes: Probes) -> Liveness:
    """Pure over the parsed record and the probes. See `explain_liveness`
    for the human-readable reason behind the same verdict."""
    return _assess(record, probes)[0]


def explain_liveness(record: RunRecord | None, probes: Probes) -> str:
    return _assess(record, probes)[1]


def _assess(record: RunRecord | None, probes: Probes) -> tuple[Liveness, str]:
    if record is None:
        return Liveness.UNKNOWN, "run.json is unreadable or invalid"
    if record.state in RunState.FINAL:
        return Liveness.FINISHED, f"final state {record.state!r} recorded"
    try:
        if record.hostname != probes.hostname():
            return Liveness.UNKNOWN, (
                f"run.json was written on host {record.hostname!r}, not this one"
            )
        if record.boot_id != probes.boot_id():
            return Liveness.STALE, "recorded boot id differs from the current boot"
        ticks = probes.pid_start_ticks(record.pid)
        if ticks is not None and ticks == record.start_ticks:
            return Liveness.LIVE, f"pid {record.pid} exists with the recorded start ticks"
        age_s = (probes.now() - parse_utc(record.heartbeat_utc)).total_seconds()
    except (OSError, ValueError) as exc:
        return Liveness.UNKNOWN, f"cannot establish liveness: {exc}"
    why = "is gone" if ticks is None else "has different start ticks (pid reuse)"
    if age_s < record.heartbeat_interval_s * HEARTBEAT_GRACE_INTERVALS:
        return Liveness.UNKNOWN, (
            f"pid {record.pid} {why} but the heartbeat is only {age_s:.1f} s old"
        )
    return Liveness.STALE, f"pid {record.pid} {why}; last heartbeat {age_s:.0f} s ago"


@dataclass(frozen=True)
class RunAssessment:
    sweep_id: str
    liveness: Liveness
    reason: str
    record: RunRecord | None     # None when run.json was present but invalid
    path: Path

    @property
    def protected(self) -> bool:
        """Its IQ must never be offered or deleted."""
        return self.liveness in (Liveness.LIVE, Liveness.UNKNOWN)


def assess_run_dir(sweep_dir: Path, probes: Probes | None = None) -> RunAssessment | None:
    """Assess `<sweep_dir>/run.json`. `None` when there is no run.json at all
    -- a legacy sweep, for which every caller keeps its existing behaviour."""
    path = sweep_dir / RUN_RECORD_FILENAME
    if not path.exists() and not path.is_symlink():
        return None
    probes = probes or default_probes()
    try:
        record: RunRecord | None = read_run_record(path)
        invalid = ""
    except RunRecordError as exc:
        record, invalid = None, str(exc)
    liveness, reason = _assess(record, probes)
    return RunAssessment(
        sweep_id=record.sweep_id if record is not None else sweep_dir.name,
        liveness=liveness,
        reason=invalid or reason,
        record=record,
        path=path,
    )


def discover_runs(survey_out_root: Path, probes: Probes | None = None) -> list[RunAssessment]:
    """Every `<survey_out_root>/<dir>/run.json`, assessed. Directories with no
    run.json (legacy sweeps, `_gui_logs`) are not listed."""
    probes = probes or default_probes()
    found: list[RunAssessment] = []
    try:
        children = sorted(p for p in Path(survey_out_root).iterdir() if p.is_dir())
    except OSError:
        return found
    for child in children:
        assessment = assess_run_dir(child, probes)
        if assessment is not None:
            found.append(assessment)
    return found


def protected_sweep_ids_from_runs(
    survey_out_root: Path, probes: Probes | None = None
) -> set[str]:
    """Sweep ids whose run.json is `live` or `unknown`. The directory name is
    used as well as the recorded id so a mislabelled record cannot hide a
    directory's IQ."""
    ids: set[str] = set()
    for a in discover_runs(survey_out_root, probes):
        if a.protected:
            ids.add(a.path.parent.name)
            if a.record is not None:
                ids.add(a.record.sweep_id)
    return ids


# -- writing ------------------------------------------------------------------


def write_record_atomic(path: Path, record: RunRecord) -> None:
    """temp-file in the same directory + `os.replace`; the temp file is
    removed on any failure so none is left behind."""
    # A per-call counter keeps a write interrupted by a signal handler's own
    # write from sharing a temp name with it.
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{next(_TEMP_COUNTER)}.tmp"
    )
    try:
        temporary.write_text(json.dumps(record.to_dict(), indent=2) + "\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


class RunRecorder:
    """Owns one sweep's `run.json` for the life of the survey process."""

    def __init__(
        self,
        output_dir: Path,
        sweep_id: str,
        *,
        probes: Probes | None = None,
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
        pid: int | None = None,
    ) -> None:
        self._path = Path(output_dir) / RUN_RECORD_FILENAME
        self._probes = probes or default_probes()
        self._pid = os.getpid() if pid is None else pid
        self._lock = threading.RLock()
        self._interval = heartbeat_interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._final: RunRecord | None = None
        self._failure_stage: str | None = None
        self._failure_error: str | None = None
        self._min_free_disk_gb: float | None = None
        self._host_config: dict[str, Any] | None = None
        self._exit_hooks: list[Callable[[], None]] = []
        ticks = self._probes.pid_start_ticks(self._pid)
        if ticks is None:
            raise RunRecordError(f"cannot read start ticks of own pid {self._pid}")
        now = _utc_text(self._probes.now())
        self._record = RunRecord(
            schema_version=RUN_RECORD_SCHEMA_VERSION,
            sweep_id=sweep_id,
            pid=self._pid,
            start_ticks=ticks,
            boot_id=self._probes.boot_id(),
            hostname=self._probes.hostname(),
            output_dir=str(Path(output_dir)),
            started_utc=now,
            heartbeat_utc=now,
            heartbeat_interval_s=float(heartbeat_interval_s),
            stage="starting",
            state=RunState.RUNNING,
        )

    @property
    def path(self) -> Path:
        return self._path

    @property
    def record(self) -> RunRecord:
        return self._final or self._record

    def start(self) -> None:
        """Write the record and start the heartbeat thread. A record already
        on disk (a `--resume`) is taken over by this process. Idempotent."""
        if self._thread is not None:
            return
        if self._path.exists():
            previous = assess_run_dir(self._path.parent, self._probes)
            if previous is not None and previous.liveness is Liveness.LIVE:
                logger.warning(
                    "run record: %s names a live process (pid %s); taking it over",
                    self._path, previous.record.pid if previous.record else "?",
                )
        self._write(self._record)
        self._thread = threading.Thread(
            target=self._heartbeat_loop, name="run-record-heartbeat", daemon=True
        )
        self._thread.start()

    def note_failure(self, stage: str, error: str) -> None:
        """Name the stage that failed and why, before the survey returns or
        raises, so the final record does not blame whichever stage happened to
        be current (D75 defect 3: a classify error was recorded against
        `stageE_dispatch`). The first note wins."""
        if self._failure_stage is None:
            self._failure_stage = stage
            self._failure_error = error

    def annotate(
        self, *, min_free_disk_gb: float | None = None,
        host_config: dict[str, Any] | None = None,
    ) -> None:
        """Attach facts recorded in the final record (and, for
        `host_config`, in every record written from here on)."""
        if min_free_disk_gb is not None:
            self._min_free_disk_gb = min_free_disk_gb
        if host_config is not None:
            with self._lock:
                self._host_config = host_config
                self._record = replace(self._record, host_config=host_config)
                if self._thread is not None and self._final is None:
                    self._write(self._record)

    def add_exit_hook(self, hook: Callable[[], None]) -> None:
        """Register a callable run once, immediately before the final record
        is written, on every exit path the process can observe -- including
        the SIGTERM handler. Hooks must not raise; one that does is logged and
        does not stop the final record being written."""
        self._exit_hooks.append(hook)

    def _run_exit_hooks(self) -> None:
        hooks, self._exit_hooks = self._exit_hooks, []
        for hook in hooks:
            try:
                hook()
            except Exception:  # noqa: BLE001 -- the final record must still be written
                logger.exception("run record: exit hook failed")

    def set_stage(self, stage: str) -> None:
        with self._lock:
            if self._final is not None:
                return
            self._record = replace(
                self._record, stage=stage, heartbeat_utc=_utc_text(self._probes.now())
            )
            self._write(self._record)

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self._interval):
            with self._lock:
                if self._final is not None:
                    return
                self._record = replace(
                    self._record, heartbeat_utc=_utc_text(self._probes.now())
                )
                try:
                    self._write(self._record)
                except OSError as exc:
                    logger.warning("run record: heartbeat write failed: %s", exc)

    def finish(
        self, state: str, exit_code: int | None, *, error: str | None = None
    ) -> None:
        """Record the final state. The first call wins; later ones are
        ignored, so a signal handler and the normal return path can both call
        it."""
        if state not in RunState.FINAL:
            raise ValueError(f"{state!r} is not a final state")
        if self._final is not None:
            return
        self._run_exit_hooks()
        now = _utc_text(self._probes.now())
        failed = state in (RunState.FAILED, RunState.INTERRUPTED)
        # Set before writing: a heartbeat or stage write that this call
        # interrupts (signal handler on the same thread) sees it and
        # re-publishes the final record after its own replace.
        self._final = replace(
            self._record, state=state, exit_code=exit_code, heartbeat_utc=now,
            finished_utc=now,
            error=error if error is not None else (self._failure_error if failed else None),
            failed_stage=(
                (self._failure_stage or self._record.stage) if failed else None
            ),
            min_free_disk_gb=self._min_free_disk_gb,
            host_config=self._host_config,
        )
        self._stop.set()
        self._write(self._final)

    def _write(self, record: RunRecord) -> None:
        write_record_atomic(self._path, record)
        final = self._final
        if final is not None and record is not final:
            write_record_atomic(self._path, final)

    # -- exit paths -----------------------------------------------------------

    def finish_from_exit_code(self, rc: int) -> None:
        if rc == 0:
            self.finish(RunState.COMPLETE, 0)
        else:
            self.finish(RunState.FAILED, rc)

    @contextmanager
    def observing(self) -> Iterator["RunRecorder"]:
        """Wrap the survey: start the record, install a SIGTERM handler that
        records `interrupted` before dying exactly as before, and record the
        final state on every exit the process can observe (return,
        exception, KeyboardInterrupt, SystemExit). The caller reports a
        normal return via `finish_from_exit_code`."""
        self.start()
        previous = None
        installed = False
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGTERM, self._on_sigterm)
            installed = True
            self._previous_sigterm = previous
        try:
            yield self
        except KeyboardInterrupt:
            self.finish(RunState.INTERRUPTED, _SIGINT_EXIT_CODE)
            raise
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            self.finish(RunState.COMPLETE if code == 0 else RunState.FAILED, code)
            raise
        except BaseException as exc:
            self.finish(RunState.FAILED, 1, error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            # A normal return the caller did not close out is an unexpected
            # state: never leave `running` behind a process that has returned.
            self.finish(RunState.FAILED, None, error="exited without a recorded result")
            self._stop.set()
            if installed:
                signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)

    def _on_sigterm(self, signum: int, frame: Any) -> None:
        self.finish(RunState.INTERRUPTED, _SIGNAL_EXIT_BASE + signum)
        previous = getattr(self, "_previous_sigterm", None)
        if callable(previous):
            previous(signum, frame)
            return
        # Previously the default action: restore it and die by the signal
        # exactly as the process always did.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
