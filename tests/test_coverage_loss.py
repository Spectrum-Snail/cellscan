# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage C coverage loss (M26): recorded beside the completion state, shown in
the report and the stage-timings block, never by changing a stored enum."""

from __future__ import annotations

import json

from cellscan.cli import render_stage_timings
from cellscan.report import CoverageStats, render_coverage_statement
from cellscan.survey.coverage_loss import (
    coverage_loss_from_manifest,
    load_coverage_loss,
    span_label,
)

# Synthetic manifest entry for a capture that stopped before producing IQ.
_FAILED_BLOCK = {
    "index": 7, "kind": "block", "block_low_hz": 2128000000.0, "block_high_hz": 2146500000.0,
    "tune_hz": 2147000000.0, "capture_id": "TEST_b007", "meta_path": None,
    "data_path": None, "quality_passed": False, "rejection_reason": None,
    "error": "capture tool rejected capture 'TEST_b007': receiver returned "
             "an incorrect sample count",
    "elapsed_s": 12.25,
}
_OK = {"index": 0, "kind": "block", "block_low_hz": 1e9, "block_high_hz": 1.01e9,
       "meta_path": "/m", "quality_passed": True, "error": None}


def _coverage(loss) -> CoverageStats:
    return CoverageStats(
        sweep_id="S", tile_count=28, rejected_tile_count=0, rejected_tiles=(),
        bands_swept=("lte 1",), bands_with_gaps=(), measured_false_alarm_rate_per_bin=1e-5,
        false_alarm_operating_margin_db=6.0, stage_c_coverage_loss=loss,
    )


def test_failed_targeted_block_is_recorded_as_coverage_loss():
    loss = coverage_loss_from_manifest({"captures": [_OK, _FAILED_BLOCK], "skipped_blocks": []})
    assert len(loss) == 1
    entry = loss[0]
    assert entry["capture_index"] == 7 and entry["reason"] == "capture_error"
    assert (entry["block_low_hz"], entry["block_high_hz"]) == (2128000000.0, 2146500000.0)
    assert "incorrect sample count" in entry["detail"]
    assert entry["elapsed_s"] == 12.25
    assert span_label(entry) == "2128.000-2146.500 MHz"


def test_quality_rejected_and_unplannable_blocks_are_loss_a_clean_manifest_is_not():
    rejected = dict(_OK, index=3, quality_passed=False, rejection_reason="clipping")
    skipped = [{"block_low_hz": 1e9, "block_high_hz": 1.3e9, "error": "too wide"}]
    loss = coverage_loss_from_manifest({"captures": [_OK, rejected], "skipped_blocks": skipped})
    assert [e["reason"] for e in loss] == ["quality_rejected", "block_too_wide_for_capture"]
    assert coverage_loss_from_manifest({"captures": [_OK], "skipped_blocks": []}) == []


def test_missing_manifest_is_unknown_not_no_loss(tmp_path):
    assert load_coverage_loss(tmp_path) is None
    (tmp_path / "manifest.json").write_text(json.dumps({"captures": [_OK]}))
    assert load_coverage_loss(tmp_path) == []


def test_report_says_incomplete_when_a_span_was_lost():
    text = "\n".join(render_coverage_statement(_coverage(
        tuple(coverage_loss_from_manifest({"captures": [_FAILED_BLOCK]}))
    )))
    assert "Stage C coverage: INCOMPLETE -- 1 classification span(s) lost" in text
    assert "2128.000-2146.500 MHz" in text and "after 12.2 s" in text


def test_report_is_unchanged_when_loss_is_unknown_and_says_complete_when_none():
    unknown = "\n".join(render_coverage_statement(_coverage(None)))
    assert "Stage C coverage" not in unknown
    assert "Stage C coverage: complete" in "\n".join(render_coverage_statement(_coverage(())))


def test_stage_table_keeps_the_status_but_notes_the_lost_coverage():
    text = render_stage_timings({"stageC_capture": {
        "status": "complete", "wall_clock_s": 150.5, "item_count": 12, "completed_count": 11,
        "skipped_count": 0, "failure_count": 1,
        "detail": {"coverage_complete": False, "coverage_loss_count": 1},
    }})
    assert "complete" in text and "coverage INCOMPLETE" in text


def test_audit_rows_are_named_in_the_report_and_untagged_files_render_nothing(tmp_path):
    from cellscan.cli import render_audit_rows

    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"centre_hz": 800e6, "outcome": "classified", "technology": "lte",
         "n_hypotheses": 4, "audit_tag": []},
        {"centre_hz": 2151.25e6, "outcome": "unclassified", "technology": None,
         "n_hypotheses": 0, "audit_tag": ["negative_control"]},
    ]) + "\n")
    text = render_audit_rows(path)
    assert "2151.250 MHz" in text and "injected only" in text and "800.000" not in text
    path.write_text(json.dumps({"centre_hz": 1.0, "outcome": "unclassified"}) + "\n")
    assert render_audit_rows(path) == ""
    assert render_audit_rows(tmp_path / "missing.jsonl") == ""
