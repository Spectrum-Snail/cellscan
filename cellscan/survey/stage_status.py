# SPDX-License-Identifier: AGPL-3.0-or-later
"""Versioned per-stage status records for the survey pipeline.

Orchestration/bookkeeping only (per the task that introduced this module) --
no RF/DSP decision lives here. A `StageStatus` records enough about one
stage's run to answer two questions safely:

1. Did this stage actually finish, or was it interrupted mid-run? (`status`)
2. Did it finish against the *same inputs* the current run would use, or
   would skipping it reuse a stale/differently-scoped artifact?
   (`input_fingerprint`)

Stage C's own capture manifest (`tools/survey_classify_capture.py`) already
has an equivalent atomic manifest+`completion_status` pattern predating this
module and is left as-is (its `manifest_is_complete()` contract is relied on
elsewhere); this module is for Stage 0, Stage A, Stage C-classify and Stage E,
none of which had any interruption/staleness detection before.

Every write here is temp-file + `os.replace`, the same pattern
`tools/survey_classify_capture.py::_write_manifest` already uses, so a reader
never observes a torn file.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STAGE_STATUS_VERSION = 1


@dataclass(frozen=True)
class StageStatus:
    stage: str
    version: int
    started_utc: str
    finished_utc: str | None
    wall_clock_s: float | None
    input_fingerprint: str
    item_count: int
    completed_count: int
    skipped_count: int
    failure_count: int
    status: str  # "running" | "complete" | "failed"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "StageStatus":
        known = {f for f in StageStatus.__dataclass_fields__}
        return StageStatus(**{k: v for k, v in d.items() if k in known})


def fingerprint_inputs(*parts: Any) -> str:
    """A stable sha256 over an ordered sequence of JSON-serializable inputs --
    file contents, CLI args, band/technology selections, whatever determines
    a stage's output. Order matters; callers pass a consistent ordering.
    """
    canonical = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fingerprint_file(path: Path) -> str:
    """sha256 of one file's bytes, for fingerprinting an input artifact
    (e.g. Stage 0's psd/manifest.jsonl feeding Stage A) rather than the
    arguments that produced it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_status(path: Path, status: StageStatus) -> None:
    """Atomically publish `status` to `path` (temp-file + os.replace)."""
    payload = status.to_dict()
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def read_status(path: Path) -> StageStatus | None:
    if not path.is_file():
        return None
    try:
        return StageStatus.from_dict(json.loads(path.read_text()))
    except (json.JSONDecodeError, TypeError, KeyError):
        # A torn or corrupt file reads as "no status" -- the caller re-runs
        # the stage rather than trusting a partial record. atomic writes
        # make this unreachable in the ordinary case, but a truncated write
        # from a hard kill mid-os.replace is not impossible.
        return None


def is_resumable(
    path: Path, *, expected_fingerprint: str
) -> tuple[bool, str]:
    """Whether a stage can be skipped on --resume: status exists, is
    'complete', and its recorded input fingerprint matches the current run's.
    Returns (skip, reason) -- reason is always populated so the caller can
    log why, per CLAUDE.md rule 8 ("fail loudly", extended here to "explain
    loudly why a stage is or is not being skipped").
    """
    status = read_status(path)
    if status is None:
        return False, "no stage-status record found"
    if status.status != "complete":
        return False, f"stage-status is {status.status!r}, not 'complete'"
    if status.input_fingerprint != expected_fingerprint:
        return False, (
            "input fingerprint changed since this stage last completed "
            f"({status.input_fingerprint[:12]} -> {expected_fingerprint[:12]})"
        )
    return True, "stage-status complete and input fingerprint matches"


def start(stage: str, input_fingerprint: str, item_count: int = 0) -> tuple[StageStatus, float]:
    """A fresh 'running' status plus the monotonic start time the caller
    should hold onto for `finish()`'s wall_clock_s."""
    import time

    status = StageStatus(
        stage=stage,
        version=STAGE_STATUS_VERSION,
        started_utc=datetime.now(UTC).isoformat(),
        finished_utc=None,
        wall_clock_s=None,
        input_fingerprint=input_fingerprint,
        item_count=item_count,
        completed_count=0,
        skipped_count=0,
        failure_count=0,
        status="running",
    )
    return status, time.monotonic()


def finish(
    status: StageStatus,
    started_monotonic: float,
    *,
    completed_count: int,
    skipped_count: int = 0,
    failure_count: int = 0,
    item_count: int | None = None,
    ok: bool = True,
    detail: dict[str, Any] | None = None,
) -> StageStatus:
    """Close out a running stage.

    `item_count` is the stage's real unit count -- Stage 0's tiles, Stage
    C-capture's captures, Stage C-classify's candidate rows, Stage E's
    dispatched rows -- and is usually only known once the stage has run, so
    it is set here rather than at `start()`. Left out, it keeps whatever
    `start()` recorded, which is what a caller that genuinely has no item
    count wants. A caller that *does* know its counts passes them all:
    `item_count == completed_count + skipped_count + failure_count` is the
    invariant a reader should be able to rely on, and `_run_survey` logs a
    warning rather than silently reconciling when a stage breaks it
    (CLAUDE.md rule 8).
    """
    import time

    return StageStatus(
        stage=status.stage,
        version=status.version,
        started_utc=status.started_utc,
        finished_utc=datetime.now(UTC).isoformat(),
        wall_clock_s=time.monotonic() - started_monotonic,
        input_fingerprint=status.input_fingerprint,
        item_count=status.item_count if item_count is None else int(item_count),
        completed_count=completed_count,
        skipped_count=skipped_count,
        failure_count=failure_count,
        status="complete" if ok else "failed",
        detail=detail or {},
    )


def close_if_running(
    path: Path,
    *,
    ok: bool,
    completed_count: int,
    skipped_count: int = 0,
    failure_count: int = 0,
    item_count: int | None = None,
    detail: dict[str, Any] | None = None,
    exit_handler: bool = True,
) -> StageStatus | None:
    """Close a record that still reads `running` -- the exit-path safety net
    (M30, D75). Returns the written record, or `None` when there was nothing
    to close (no record, unreadable record, or already `complete`/`failed`).

    The status vocabulary stays `running | complete | failed`: consumers match
    on it (`is_resumable` and the thermal guard's `stage_now` read `status`),
    so an interrupted stage is `failed` with `detail["closed_by_exit_handler"]`
    set rather than a new value. `wall_clock_s` is derived from the record's
    own `started_utc`, since the monotonic clock `finish()` uses is not
    available to an exit handler.
    """
    current = read_status(path)
    if current is None or current.status != "running":
        return None
    now = datetime.now(UTC)
    try:
        wall = (now - datetime.fromisoformat(current.started_utc)).total_seconds()
    except ValueError:
        wall = None
    closed = StageStatus(
        stage=current.stage,
        version=current.version,
        started_utc=current.started_utc,
        finished_utc=now.isoformat(),
        wall_clock_s=wall,
        input_fingerprint=current.input_fingerprint,
        item_count=current.item_count if item_count is None else int(item_count),
        completed_count=completed_count,
        skipped_count=skipped_count,
        failure_count=failure_count,
        status="complete" if ok else "failed",
        detail={**current.detail, **(detail or {}), "closed_by_exit_handler": exit_handler},
    )
    write_status(path, closed)
    return closed
