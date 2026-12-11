# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage E row/cluster checkpointing (tools/survey_dispatch_capture.py).

Orchestration/bookkeeping only -- no RF/DSP. Covers:

* the checkpoint file round-trips atomically;
* keys are content-based ((technology, round(centre_hz)) for other_rows,
  member centre set for lte_clusters), not list index;
* a simulated restart that loads a checkpoint containing some keys does not
  re-invoke the dispatch callable for those keys (mock capturer / call
  count), which is the property `main()`'s own loop relies on.
"""

from __future__ import annotations

from pathlib import Path

from tools.survey_dispatch_capture import (
    _cluster_key,
    _load_checkpoint,
    _other_row_key,
    _write_checkpoint,
)


def _row(technology: str, centre_hz: float, capture_index: int = 0) -> dict:
    return {"technology": technology, "centre_hz": centre_hz, "capture_index": capture_index,
            "outcome": "classified"}


def test_other_row_key_is_technology_and_rounded_centre():
    assert _other_row_key(_row("gsm", 946_400_000.4)) == "gsm|946400000"
    assert _other_row_key(_row("gsm", 946_400_000.6)) == "gsm|946400001"


def test_other_row_key_stable_regardless_of_list_position():
    # Same content, different capture_index (simulating a re-run whose
    # upstream scores.jsonl reordered rows) -- key must be identical.
    a = _row("wcdma", 944_800_000.0, capture_index=3)
    b = _row("wcdma", 944_800_000.0, capture_index=17)
    assert _other_row_key(a) == _other_row_key(b)


def test_cluster_key_depends_on_member_centre_set_not_order():
    cluster1 = [_row("lte", 800.0e6), _row("lte", 800.1e6)]
    cluster2 = [_row("lte", 800.1e6), _row("lte", 800.0e6)]  # reversed order
    assert _cluster_key(cluster1) == _cluster_key(cluster2)


def test_cluster_key_differs_for_different_members():
    cluster_a = [_row("lte", 800.0e6), _row("lte", 800.1e6)]
    cluster_b = [_row("lte", 800.0e6), _row("lte", 800.2e6)]
    assert _cluster_key(cluster_a) != _cluster_key(cluster_b)


def test_checkpoint_round_trips_atomically(tmp_path):
    path = tmp_path / "dispatch_checkpoint.json"
    _write_checkpoint(path, {"gsm|946400000", "lte:800000000,800100000"})
    loaded = _load_checkpoint(path)
    assert set(loaded["done"]) == {"gsm|946400000", "lte:800000000,800100000"}
    # Real atomic-write contract: no leftover .tmp file after a successful write.
    assert not path.with_name(path.name + ".tmp").exists()


def test_load_checkpoint_missing_file_returns_empty(tmp_path):
    assert _load_checkpoint(tmp_path / "nope.json") == {"done": []}


def test_load_checkpoint_corrupt_file_returns_empty(tmp_path):
    path = tmp_path / "dispatch_checkpoint.json"
    path.write_text("{not json")
    assert _load_checkpoint(path) == {"done": []}


def test_restart_skips_already_checkpointed_rows_mock_capturer(tmp_path):
    """Simulates main()'s per-row loop across two 'invocations': the first
    dispatches two rows and checkpoints both; the second, loading that
    checkpoint from disk, must not invoke the dispatch callable again for
    either -- exactly the property a real restart depends on to avoid
    re-capturing/re-decoding hardware already handled."""
    checkpoint_path = tmp_path / "dispatch_checkpoint.json"
    rows = [_row("gsm", 946.4e6), _row("wcdma", 944.8e6)]

    call_log: list[str] = []

    def fake_dispatch(row):
        call_log.append(_other_row_key(row))
        return "dispatched"

    def run_once(rows_):
        checkpoint = _load_checkpoint(checkpoint_path)
        done = set(checkpoint["done"])
        for row in rows_:
            key = _other_row_key(row)
            if key in done:
                continue
            fake_dispatch(row)
            done.add(key)
            _write_checkpoint(checkpoint_path, done)
        return done

    # First "invocation": both rows dispatched.
    done_after_first = run_once(rows)
    assert len(call_log) == 2
    assert done_after_first == {"gsm|946400000", "wcdma|944800000"}

    # Second "invocation" (simulated restart) over the same rows plus one new
    # one: only the new row triggers a dispatch call.
    call_log.clear()
    rows_plus_new = rows + [_row("lte", 1845.0e6)]
    run_once(rows_plus_new)
    assert call_log == ["lte|1845000000"], "checkpointed rows must not be re-dispatched"
