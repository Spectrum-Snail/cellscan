# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage E pipelining and stage-status item counts.

Orchestration/bookkeeping only. Two properties matter and neither needs
hardware:

1. **Batching changes when work happens, never what work happens.** The same
   rows split across several batches must plan the same groups as one batch,
   and the default (no `row_batches`) must still be one batch holding the
   whole of `scores.jsonl`.
2. **`BlockFeed` terminates.** Stage E consumes a generator fed by another
   thread; a producer that finishes, and a producer that *dies*, must both
   end the stream rather than hang the sweep.
"""

from __future__ import annotations

import threading

from cellscan.cli import (
    BlockFeed,
    _check_stage_counts,
    _stage0_counts,
    _stageA_counts,
    _stageC_capture_counts,
    render_stage_timings,
)
from tools.survey_dispatch_capture import _gsm_neighbour_runs, _warn_cross_batch_adjacency


# --- BlockFeed ------------------------------------------------------------

def test_feed_yields_published_batches_in_order():
    feed = BlockFeed()
    feed.publish(0, [{"centre_hz": 1.0}])
    feed.publish(1, [{"centre_hz": 2.0}])
    feed.close()
    assert [b[0]["centre_hz"] for b in feed.batches()] == [1.0, 2.0]


def test_feed_terminates_when_closed_with_nothing_published():
    feed = BlockFeed()
    feed.close()
    assert list(feed.batches()) == []


def test_close_is_idempotent():
    feed = BlockFeed()
    feed.close()
    feed.close()
    assert list(feed.batches()) == []


def test_consumer_blocks_until_producer_publishes_then_ends():
    """The real threading shape: the consumer starts first and must wait,
    not spin to completion on an empty queue."""
    feed = BlockFeed()
    seen: list[int] = []

    def _consume() -> None:
        for batch in feed.batches():
            seen.append(len(batch))

    consumer = threading.Thread(target=_consume)
    consumer.start()
    feed.publish(0, [{"a": 1}, {"a": 2}])
    feed.publish(1, [{"a": 3}])
    feed.close()
    consumer.join(timeout=10)
    assert not consumer.is_alive()
    assert seen == [2, 1]


def test_a_dead_producer_still_ends_the_stream():
    """A classify thread that raises must close the feed in its `finally`,
    or Stage E would wait forever."""
    feed = BlockFeed()

    def _produce() -> None:
        try:
            feed.publish(0, [{"a": 1}])
            raise RuntimeError("classify blew up")
        except RuntimeError:
            pass
        finally:
            feed.close()

    producer = threading.Thread(target=_produce)
    producer.start()
    batches = list(feed.batches())
    producer.join(timeout=10)
    assert batches == [[{"a": 1}]]


def test_publish_after_close_is_reported_not_silently_dropped(caplog):
    feed = BlockFeed()
    feed.close()
    feed.publish(3, [{"a": 1}])
    assert "after the feed closed" in caplog.text
    assert feed.published_blocks == 0


def test_published_block_count_is_tracked():
    feed = BlockFeed()
    feed.publish(0, [{"a": 1}])
    feed.publish(1, [{"a": 2}])
    feed.close()
    assert feed.published_blocks == 2


# --- batching preserves grouping -----------------------------------------

def _gsm(centre_hz: float, margin: float = 10.0) -> dict:
    return {"technology": "gsm", "centre_hz": centre_hz, "margin_db": margin,
            "capture_index": 0, "outcome": "classified"}


def test_grouping_within_a_block_is_unchanged_by_batching():
    """A Stage A block is a contiguous occupied region, so a GSM run lives
    inside one block and one batch. Splitting *between* blocks therefore
    produces the same runs the single-batch path would."""
    block_a = [_gsm(929.6e6), _gsm(929.8e6)]
    block_b = [_gsm(946.4e6), _gsm(946.6e6)]
    one_batch = _gsm_neighbour_runs(block_a + block_b)
    per_block = _gsm_neighbour_runs(block_a) + _gsm_neighbour_runs(block_b)
    assert [[r["centre_hz"] for r in run] for run in one_batch] == \
           [[r["centre_hz"] for r in run] for run in per_block]


def test_cross_batch_adjacency_is_warned_about_not_assumed_away():
    warnings: list[str] = []
    previous = [(929.8e6, "gsm")]
    _warn_cross_batch_adjacency([_gsm(929.9e6)], previous, warnings)
    assert len(warnings) == 1
    assert "spans two" in warnings[0]


def test_distant_rows_in_a_later_batch_warn_about_nothing():
    warnings: list[str] = []
    _warn_cross_batch_adjacency([_gsm(946.4e6)], [(929.8e6, "gsm")], warnings)
    assert warnings == []


def test_a_different_technology_is_not_a_cross_batch_group():
    warnings: list[str] = []
    _warn_cross_batch_adjacency([_gsm(929.9e6)], [(929.8e6, "lte")], warnings)
    assert warnings == []


def test_unclassified_rows_never_trigger_the_adjacency_warning():
    warnings: list[str] = []
    row = _gsm(929.9e6) | {"outcome": "unclassified"}
    _warn_cross_batch_adjacency([row], [(929.8e6, "gsm")], warnings)
    assert warnings == []


# --- stage-status item counts --------------------------------------------

def test_stage0_counts_separate_gate_failures_from_success(tmp_path):
    import json
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(t) for t in [
        {"tile_index": 0, "quality_passed": True, "error": None},
        {"tile_index": 1, "quality_passed": True, "error": None},
        {"tile_index": 2, "quality_passed": False, "error": None},
    ]) + "\n")
    counts = _stage0_counts(path)
    assert counts == {"item_count": 3, "completed_count": 2,
                      "skipped_count": 0, "failure_count": 1}


def test_stage0_counts_treat_an_errored_tile_as_a_failure(tmp_path):
    import json
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(
        {"tile_index": 0, "quality_passed": True, "error": "boom"}) + "\n")
    assert _stage0_counts(path)["failure_count"] == 1


def test_stage0_counts_missing_manifest_is_empty(tmp_path):
    assert _stage0_counts(tmp_path / "nope.jsonl") == {}


def test_stageA_counts_item_is_the_occupied_block(tmp_path):
    import json
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"blocks": 41, "tiles": 28}))
    assert _stageA_counts(path) == {"item_count": 41, "completed_count": 41,
                                    "skipped_count": 0, "failure_count": 0}


def test_stageC_capture_counts_separate_skipped_blocks_from_failures(tmp_path):
    import json
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({
        "captures": [
            {"index": 0, "meta_path": "/a.sigmf-meta"},
            {"index": 1, "meta_path": "/b.sigmf-meta"},
            {"index": 2, "meta_path": None, "error": "capture failed"},
        ],
        "skipped_blocks": [{"error": "too wide"}],
    }))
    counts = _stageC_capture_counts(path)
    assert counts == {"item_count": 4, "completed_count": 2,
                      "skipped_count": 1, "failure_count": 1}
    # The invariant the record promises its reader.
    assert (counts["completed_count"] + counts["skipped_count"]
            + counts["failure_count"]) == counts["item_count"]


def test_count_invariant_violation_is_reported(caplog):
    _check_stage_counts("Stage X", {"item_count": 10, "completed_count": 1,
                                    "skipped_count": 0, "failure_count": 0})
    assert "do not add up" in caplog.text


def test_count_invariant_holds_quietly(caplog):
    _check_stage_counts("Stage X", {"item_count": 3, "completed_count": 1,
                                    "skipped_count": 1, "failure_count": 1})
    assert "do not add up" not in caplog.text


# --- the report block -----------------------------------------------------

def test_stage_timings_render_counts_and_total():
    text = render_stage_timings({
        "stage0": {"status": "complete", "wall_clock_s": 61.2, "item_count": 28,
                   "completed_count": 27, "skipped_count": 0, "failure_count": 1,
                   "detail": {}},
    })
    assert "STAGE TIMINGS" in text
    assert "stage0" in text
    assert "61.2s" in text
    assert "28" in text


def test_stage_timings_flag_overlapped_stages():
    text = render_stage_timings({
        "stageC_classify": {
            "status": "complete", "wall_clock_s": 900.0, "item_count": 10,
            "completed_count": 10, "skipped_count": 0, "failure_count": 0,
            "detail": {"overlapped_with": ["stageE_dispatch"]},
        },
    })
    assert "ran concurrently" in text


def test_stage_timings_with_no_stages_says_so():
    assert "no stage ran" in render_stage_timings({})


def test_stage_timings_tolerate_a_missing_wall_clock():
    text = render_stage_timings({
        "stage0": {"status": "failed", "wall_clock_s": None, "item_count": 0,
                   "completed_count": 0, "skipped_count": 0, "failure_count": 1,
                   "detail": {}},
    })
    assert "?" in text


# -- M26: rows, carriers and cells are different units ------------------------------

def test_multi_cell_sweep_counts_raise_no_false_warning(caplog):
    """The 2026-10-03 shape: 5,433 rows, 44 dispatched carriers, 5,441
    findings of which 52 dispatched, 51 carrying a cell. Rows add up; the
    extra cells live in their own fields."""
    _check_stage_counts("Stage E", {
        "item_count": 5433, "completed_count": 5432, "skipped_count": 0, "failure_count": 1,
        "row_count": 5433, "carrier_count": 44, "finding_count": 5441, "cell_count": 51,
    })
    assert "do not add up" not in caplog.text
    assert "inconsistent" not in caplog.text


def test_a_real_row_mismatch_still_warns_even_with_unit_fields(caplog):
    _check_stage_counts("Stage E", {
        "item_count": 5433, "completed_count": 5441, "skipped_count": 0, "failure_count": 1,
        "row_count": 5433, "carrier_count": 44, "finding_count": 5441, "cell_count": 51,
    })
    assert "do not add up" in caplog.text


def test_more_cells_than_findings_is_reported(caplog):
    _check_stage_counts("Stage E", {
        "item_count": 2, "completed_count": 2, "skipped_count": 0, "failure_count": 0,
        "finding_count": 2, "cell_count": 3,
    })
    assert "cell_count=3 exceeds finding_count=2" in caplog.text


def test_classify_units_separate_rows_classified_rows_and_carriers(tmp_path):
    import json

    from cellscan.cli import _classify_units

    path = tmp_path / "scores.jsonl"
    rows = [
        {"outcome": "unclassified", "centre_hz": 1.0},
        {"outcome": "classified", "centre_hz": 2.0},
        {"outcome": "classified", "centre_hz": 2.0},     # same carrier, another technology
        {"outcome": "classified", "centre_hz": 3.0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert _classify_units(path, 4) == {"rows": 4, "classified_rows": 3, "carriers": 2}
    assert _classify_units(tmp_path / "missing.jsonl", 4) == {"rows": 4}
