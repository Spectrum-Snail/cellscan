# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-block timeline of the Stage C -> Stage E pipeline (M30, D75).

One line per event: `{"capture_index": <int|null>, "event": <name>, "utc":
"2026-10-05T12:00:00.123456Z", ...}`. Events:

  capture_finished      Stage C capture of the block ended (capture tool)
  classify_started      a classify worker began the block (worker clock)
  classify_finished     a classify worker finished the block (worker clock)
  published             the block's rows were handed to Stage E's feed
  stage_e_wait_started  Stage E asked the feed for its next block (index null)
  stage_e_received      Stage E took the block from the feed
  stage_e_feed_closed   the feed ended (index null)

`classify_*` are stamped by the worker that did the work and written by the
parent when it harvests the result; `published` is stamped when the rows are
actually put on the feed. Ordered publication (a finished block is held until
its predecessors are written) is what makes `published - classify_finished`
the head-of-line delay.

Each line is a single `os.write` on an `O_APPEND` descriptor, so the capture
thread, the classify thread and Stage E's thread can share the file. A write
failure is logged once and swallowed: the timeline must never be the reason a
survey stops (the free-disk failure that motivated M30 would otherwise be able
to kill the survey through its own diagnostics).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TIMELINE_FILENAME = "block_timeline.jsonl"

EVENT_CAPTURE_FINISHED = "capture_finished"
EVENT_CLASSIFY_STARTED = "classify_started"
EVENT_CLASSIFY_FINISHED = "classify_finished"
EVENT_PUBLISHED = "published"
EVENT_STAGE_E_WAIT_STARTED = "stage_e_wait_started"
EVENT_STAGE_E_RECEIVED = "stage_e_received"
EVENT_STAGE_E_FEED_CLOSED = "stage_e_feed_closed"

_warned = False
_warn_lock = threading.Lock()


def utc_now_text() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def record_event(
    path: Path | None,
    capture_index: int | None,
    event: str,
    *,
    utc: str | None = None,
    **extra: Any,
) -> None:
    """Append one event; a no-op when `path` is `None`."""
    global _warned
    if path is None:
        return
    line = json.dumps(
        {"capture_index": capture_index, "event": event, "utc": utc or utc_now_text(), **extra}
    ) + "\n"
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError as exc:
        with _warn_lock:
            if not _warned:
                _warned = True
                logger.warning("block timeline: cannot write %s (%s); further failures "
                               "are not logged", path, exc)


def load_events(path: Path) -> list[dict[str, Any]]:
    """Every parseable event in `path`; unparseable lines (a torn final line
    of a killed run) are skipped."""
    events: list[dict[str, Any]] = []
    try:
        text = Path(path).read_text()
    except OSError:
        return events
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and "event" in item and "utc" in item:
            events.append(item)
    return events


def classified_capture_indices(events: list[dict[str, Any]]) -> set[int]:
    """Blocks with a `classify_finished` event: classified, whether or not
    they produced any candidate row."""
    return {
        e["capture_index"] for e in events
        if e["event"] == EVENT_CLASSIFY_FINISHED and isinstance(e.get("capture_index"), int)
    }
