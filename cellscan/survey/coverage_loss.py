# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage C coverage loss (M26, criterion 4) -- orchestration bookkeeping only.

A Stage C block capture that the OTA capture tool rejected, that errored, or that the
quality gate refused leaves its span of spectrum with no classification, so no
candidate in that span could ever be reported as anything but absent. Before
M26 that showed up only as `failure_count: 1` in the capture stage's record
while the stage and the sweep still read `complete`. This module turns the
capture manifest into an explicit list of lost spans (block, frequency span,
reason), recorded beside -- never instead of -- the existing completion state
(operator decision 2026-10-04: sweep metadata only, no new `SurveyFinding`
outcome, no stored enum changed).

Pure functions over the manifest `tools/survey_classify_capture.py` writes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Why a capture counts as lost. These name the manifest fields they read; they
# are labels, not radio constants.
REASON_CAPTURE_ERROR = "capture_error"
REASON_QUALITY_REJECTED = "quality_rejected"
REASON_NO_DATA = "no_data"
REASON_BLOCK_NOT_PLANNABLE = "block_too_wide_for_capture"
# M30 (D75): a block was captured and usable but classification stopped before
# it was scored (the classify stage failed part-way).
REASON_NOT_CLASSIFIED = "not_classified"

# Sidecar written beside `manifest.json` when classification did not finish.
# The capture manifest belongs to the capture tool and is never edited; the
# report, the GUI and the Stage C record all read losses through
# `load_coverage_loss`, which merges this file in.
NOT_CLASSIFIED_FILENAME = "coverage_not_classified.json"


def coverage_loss_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Every capture in a Stage C manifest that yielded no classifiable IQ,
    plus the blocks `build_plan` could not plan at all (`skipped_blocks`).

    Mirrors the skip rule `tools/survey_classify.py::_prepare_work_item`
    applies (error or no `meta_path`, then `quality_passed` false), so the
    list is exactly the captures classification walked past.
    """
    lost: list[dict[str, Any]] = []
    for capture in manifest.get("captures") or []:
        error = capture.get("error")
        if error or not capture.get("meta_path"):
            reason = REASON_CAPTURE_ERROR if error else REASON_NO_DATA
            detail = error or "no meta_path recorded"
        elif not capture.get("quality_passed", True):
            reason = REASON_QUALITY_REJECTED
            detail = capture.get("rejection_reason") or "no reason recorded"
        else:
            continue
        lost.append({
            "capture_index": capture.get("index"),
            "capture_id": capture.get("capture_id"),
            "kind": capture.get("kind"),
            "block_low_hz": capture.get("block_low_hz"),
            "block_high_hz": capture.get("block_high_hz"),
            "tune_hz": capture.get("tune_hz"),
            "reason": reason,
            "detail": detail,
            "elapsed_s": capture.get("elapsed_s"),
        })
    for block in manifest.get("skipped_blocks") or []:
        lost.append({
            "capture_index": None,
            "capture_id": None,
            "kind": "skipped_block",
            "block_low_hz": block.get("block_low_hz"),
            "block_high_hz": block.get("block_high_hz"),
            "tune_hz": None,
            "reason": REASON_BLOCK_NOT_PLANNABLE,
            "detail": block.get("error"),
            "elapsed_s": None,
        })
    return lost


def not_classified_from_manifest(
    manifest: dict[str, Any], classified_indices: set[int]
) -> list[dict[str, Any]]:
    """Captures that were usable (no error, metadata present, quality passed --
    the skip rule `_prepare_work_item` applies) but whose index is not in
    `classified_indices`: classification never scored them. Captures that
    `coverage_loss_from_manifest` already lists are not repeated."""
    lost: list[dict[str, Any]] = []
    for capture in manifest.get("captures") or []:
        if capture.get("error") or not capture.get("meta_path"):
            continue
        if not capture.get("quality_passed", True):
            continue
        if capture.get("index") in classified_indices:
            continue
        lost.append({
            "capture_index": capture.get("index"),
            "capture_id": capture.get("capture_id"),
            "kind": capture.get("kind"),
            "block_low_hz": capture.get("block_low_hz"),
            "block_high_hz": capture.get("block_high_hz"),
            "tune_hz": capture.get("tune_hz"),
            "reason": REASON_NOT_CLASSIFIED,
            "detail": "captured, but the classify stage failed before scoring this block",
            "elapsed_s": capture.get("elapsed_s"),
        })
    return lost


def write_not_classified(classify_dir: Path, entries: list[dict[str, Any]]) -> Path:
    """Atomically publish the not-classified sidecar (temp file + replace)."""
    path = classify_dir / NOT_CLASSIFIED_FILENAME
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"not_classified": entries}, indent=2) + "\n")
    os.replace(temporary, path)
    return path


def _load_not_classified(classify_dir: Path) -> list[dict[str, Any]]:
    try:
        raw = json.loads((classify_dir / NOT_CLASSIFIED_FILENAME).read_text())
    except (OSError, json.JSONDecodeError):
        return []
    entries = raw.get("not_classified") if isinstance(raw, dict) else None
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def load_coverage_loss(classify_dir: Path) -> list[dict[str, Any]] | None:
    """`coverage_loss_from_manifest` over `classify_dir/manifest.json`, plus
    any not-classified sidecar, or `None` when there is no readable manifest
    (unknown, not "no loss")."""
    try:
        manifest = json.loads((classify_dir / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return coverage_loss_from_manifest(manifest) + _load_not_classified(classify_dir)


def span_label(entry: dict[str, Any]) -> str:
    """`2116.200-2140.300 MHz` for one coverage-loss entry."""
    low, high = entry.get("block_low_hz"), entry.get("block_high_hz")
    if low is None or high is None:
        return "unknown span"
    return f"{low / 1e6:.3f}-{high / 1e6:.3f} MHz"
