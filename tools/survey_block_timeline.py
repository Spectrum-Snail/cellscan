# SPDX-License-Identifier: AGPL-3.0-or-later
"""Head-of-line delay analysis over a sweep's `classify/block_timeline.jsonl`
(M30, D75).

Pure measurement, no hardware. For each Stage C block with both a
`classify_finished` and a `published` event:

    head_of_line_delay_s = published - classify_finished

i.e. how long a block that a worker had already finished waited before it was
handed to Stage E, which classification publishes strictly in capture-index
order. Also reported: the median, 90th percentile (linear interpolation, the
`numpy.percentile` default) and maximum of that delay, and the total time
Stage E spent waiting on an empty feed (`stage_e_wait_started` ->
`stage_e_received`, plus the final wait to `stage_e_feed_closed`).

Usage:
    python tools/survey_block_timeline.py --sweep-id SWEEP_... [--survey-out DIR]
    python tools/survey_block_timeline.py --timeline path/to/block_timeline.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellscan.survey import block_timeline as bt  # noqa: E402

DEFAULT_SURVEY_OUT = Path(__file__).resolve().parents[1] / "survey_out"
PERCENTILE_P90 = 90.0


def _t(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def analyse(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-block head-of-line delay and Stage E idle time from timeline
    events. A repeated `(capture_index, event)` (a resumed run appending to
    the same file) keeps the latest."""
    latest: dict[tuple[int, str], float] = {}
    for e in events:
        idx = e.get("capture_index")
        if isinstance(idx, int):
            latest[(idx, e["event"])] = _t(e["utc"])

    blocks: dict[int, dict[str, float | None]] = {}
    for (idx, event), when in latest.items():
        blocks.setdefault(idx, {})[event] = when

    per_block = []
    delays: list[float] = []
    incomplete = 0
    for idx in sorted(blocks):
        b = blocks[idx]
        finished = b.get(bt.EVENT_CLASSIFY_FINISHED)
        published = b.get(bt.EVENT_PUBLISHED)
        delay = None
        if finished is not None and published is not None:
            delay = published - finished
            delays.append(delay)
        elif finished is not None or published is not None:
            incomplete += 1
        per_block.append({"capture_index": idx, "head_of_line_delay_s": delay})

    # Stage E idle: every wait_started up to the next received/feed_closed.
    stage_e = sorted(
        (
            (_t(e["utc"]), e["event"]) for e in events
            if e["event"] in (bt.EVENT_STAGE_E_WAIT_STARTED, bt.EVENT_STAGE_E_RECEIVED,
                              bt.EVENT_STAGE_E_FEED_CLOSED)
        ),
        key=lambda item: item[0],
    )
    idle_s = 0.0
    waiting_since: float | None = None
    for when, event in stage_e:
        if event == bt.EVENT_STAGE_E_WAIT_STARTED:
            waiting_since = when
        elif waiting_since is not None:
            idle_s += max(0.0, when - waiting_since)
            waiting_since = None

    summary: dict[str, Any] = {
        "blocks_with_delay": len(delays),
        "blocks_incomplete": incomplete,
        "head_of_line_delay_median_s": float(np.median(delays)) if delays else None,
        "head_of_line_delay_p90_s": float(np.percentile(delays, PERCENTILE_P90)) if delays else None,
        "head_of_line_delay_max_s": float(max(delays)) if delays else None,
        "stage_e_idle_on_empty_queue_s": idle_s,
    }
    return {"summary": summary, "per_block": per_block}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--sweep-id")
    where.add_argument("--timeline", type=Path)
    parser.add_argument("--survey-out", type=Path, default=DEFAULT_SURVEY_OUT)
    args = parser.parse_args(argv)
    path = args.timeline or (
        args.survey_out / args.sweep_id / "classify" / bt.TIMELINE_FILENAME
    )
    events = bt.load_events(path)
    if not events:
        print(f"no timeline events in {path}", file=sys.stderr)
        return 1
    print(json.dumps(analyse(events), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
