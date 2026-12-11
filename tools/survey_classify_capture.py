#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — take one targeted capture per Stage B occupied block.

Requires the OTA backend's receiver. This is the only file in Stage C that touches hardware,
and it runs **before** any classifier code exists (docs/ROADMAP.md M15,
capture-first discipline).

The plan comes from `cellscan.survey.targeted`, which is pure arithmetic over
Stage B's stitched blocks: one capture per block, tuned so the block sits
entirely below DC, at the cheapest raw-mode rate that fits. Stage B's
affordability statement (docs/SURVEY.md §3.6) is what makes it per-block
rather than per-candidate.

Unlike `tools/survey_sweep.py` this tool **keeps** the IQ *when it finishes*
(the orchestrator, `cellscan/cli.py::_purge_classification_iq`, deletes it
after Stage E unless `--keep-iq`, docs/REPORTING.md §5.1). Stage 0's tiles
were PSD-only by design; a targeted capture is an M7-style capture and the
retention rule for M15 forbids any cleanup pass over `raw_iq/` while the
milestone is open. Keeping it is also what lets the classifiers be developed
and re-run offline against the same samples.

Usage:
    python tools/survey_classify_capture.py --output-dir survey_out/M15SC
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest, Capturer
from cellscan.capture.registry import ota_default_binary_path as default_binary_path
from cellscan.capture.registry import configured_device_capabilities, open_session
from cellscan.survey import block_timeline, disk_floor
from cellscan.survey.hypotheses import (
    blocks_from_jsonl,
    hypotheses_for_blocks,
    stitch_blocks,
)
from cellscan.survey.targeted import (
    TargetedCapture,
    TargetedPlanError,
    plan_capture,
    productive_blocks,
)

_CAPS = configured_device_capabilities()

logger = logging.getLogger("cellscan.survey.classify_capture")

# Same operator assertions as Stage 0, and for the same reasons: a targeted
# capture spans a block that may hold several technologies, so `ambiguous` is
# the only honest `--label` and `unknown` the only honest `--band`.
# docs/SURVEY.md §1.1.
LABEL = "ambiguous"
BAND = "unknown"
ANTENNA = "unknown"
ENVIRONMENT = "indoor"

# Dwell. Set by the slowest rhythm any Stage C classifier has to see:
#
#   * GSM FCCH repeats every 10 TDMA frames inside the 51-frame control
#     multiframe, i.e. 46.15 ms, so 250 ms holds five of them;
#   * NR SSB periodicity is 20 ms for initial search (TS 38.213 §4.1), so
#     250 ms holds twelve occasions and matches M11 Stage A's 100 ms window
#     with room over;
#   * WCDMA's PSC repeats every 666.67 us, satisfied many times over by
#     anything the others need;
#   * LTE is now classified by a cell search gated on a *confirmed* MIB
#     (docs/LTE_CELLSEARCH.md, D38): two CRC-passing PBCH decodes from separate
#     acquisitions in the same capture. The PBCH TTI is 40 ms (TS 36.211 §6.6)
#     and a weak cell needs several acquisitions to produce two decodes; the
#     retained 0.25 s captures of one September sweep left real carriers at
#     a single unconfirmed CRC pass (docs/LTE_CELLSEARCH.md §5). Raised to
#     0.5 s on 2026-09-15 for that reason.
#
# Disk: 0.5 s at 61.44 MS/s is 245.8 MB per capture (cf32, 8 bytes/sample).
# Doubling the dwell doubles Stage C's retained IQ: one September sweep
# kept 2.6 GB at 0.25 s and another 3.4 GB, so expect roughly
# 5-7 GB per sweep under survey_out/<sweep>/classify/raw_iq/ at 0.5 s.
DWELL_S = 0.5

# docs/CAPTURE_INTERFACE.md §13: main/reflevel has a confirmed hard ceiling
# around 55 dB of gain in raw mode on this hardware -- requesting more
# silently fails to apply (the vendor SDK configuration call returns non-OK, not an
# exception). The old ascending 30/45/60/75 dB ladder kept climbing past that
# ceiling, since a rung that silently fails to apply never clips either, and
# `probe_gain` picked the *last* non-clipping rung -- so it always chose 75 dB,
# a gain that was never actually applied, and the real dwell capture then ran
# at the same suppressed level and failed the quality gate. This ladder
# mirrors tools/survey_sweep.py's M16 task 3 fix: descend from the ceiling and
# stop at the first rung that doesn't clip.
GAIN_CEILING_DB = _CAPS.survey_gain_ladder_db[0] if _CAPS is not None else None
GAIN_LADDER_DB = _CAPS.survey_gain_ladder_db if _CAPS is not None else None

# The standing empty-spectrum negative control (docs/ROADMAP.md M15 Stage C
# task 5). It is not in the block list — nothing is occupied there, which is
# the point — so it is planned as a synthetic 5 MHz block centred on it, wide
# enough for every classifier's sub-band to fit.
CONTROL_BLOCK_HZ = 5_000_000.0


@dataclass
class CaptureOutcome:
    index: int
    kind: str
    block_low_hz: float
    block_high_hz: float
    tune_hz: float
    sample_rate_hz: float
    passband_hz: float
    gain_db: float | None
    gain_probe: list[dict[str, Any]]
    capture_id: str
    meta_path: str | None
    data_path: str | None
    quality_passed: bool
    reference_level_readback_dbm: float | None
    reference_level_verified: bool | None
    rejection_reason: str | None
    error: str | None
    iq_bytes: int
    elapsed_s: float
    dc_in_block: bool = False

    def to_manifest_dict(self) -> dict[str, Any]:
        record = asdict(self)
        if not self.dc_in_block:
            del record["dc_in_block"]
        return record


def _read_quality(meta_path: Path) -> dict[str, Any]:
    raw = json.loads(meta_path.read_text())
    glob = raw.get("global") or {}
    ann = (raw.get("annotations") or [{}])[0]
    return {
        "clipping_ratio": ann.get("ota:clipping_ratio"),
        "rms_dbfs": ann.get("ota:rms_dbfs"),
        "peak_dbfs": ann.get("ota:peak_dbfs"),
        "quality_passed": ann.get("ota:quality_passed"),
        "dropped_sample_count": ann.get("ota:dropped_sample_count"),
        "reference_level_readback_dbm": glob.get("ota:reference_level_readback_dbm"),
        "reference_level_verified": glob.get("ota:reference_level_verified"),
    }


def _request(
    capture: TargetedCapture,
    gain_db: float,
    duration_s: float,
    capture_id: str,
    output_root: Path,
    session_id: str,
) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=capture.tune_hz,
        bandwidth_hz=capture.passband_hz,
        sample_rate_hz=capture.sample_rate_hz,
        duration_s=duration_s,
        gain_db=gain_db,
        band=BAND,
        antenna=ANTENNA,
        environment=ENVIRONMENT,
        session_id=session_id,
        location_id="lab",
        capture_id=capture_id,
        output_root=output_root,
        technology=LABEL,
    )


def _run(capturer: Capturer, request: CaptureRequest):
    # M30 (D75): before every radio capture, stop (loudly, by raising
    # `DiskFloorError`, which `take_capture` does not catch) rather than start
    # one the filesystem cannot hold.
    disk_floor.check_before_capture(
        request.output_root, request.sample_rate_hz, request.duration_s,
        what=f"Stage C capture {request.capture_id}",
        technology=request.technology,
    )
    try:
        result = capturer.capture(request)
        return result.data_path, result.meta_path, None
    except CaptureRejected as exc:
        return exc.result.data_path, exc.result.meta_path, str(exc)


def _delete_iq(data_path: Path) -> None:
    """Delete only the just-created backed-off IQ, retaining its metadata."""
    try:
        data_path.unlink()
    except FileNotFoundError:
        pass


def take_capture(
    capturer: Capturer,
    capture: TargetedCapture,
    output_root: Path,
    session_id: str,
    kind: str,
) -> CaptureOutcome:
    started = time.monotonic()
    base = dict(
        index=capture.index,
        kind=kind,
        block_low_hz=capture.block_low_hz,
        block_high_hz=capture.block_high_hz,
        tune_hz=capture.tune_hz,
        sample_rate_hz=capture.sample_rate_hz,
        passband_hz=capture.passband_hz,
        dc_in_block=capture.dc_in_block,
        gain_db=None,
        gain_probe=[],
    )
    attempts: list[dict[str, Any]] = base["gain_probe"]
    for i, gain in enumerate(GAIN_LADDER_DB):
        capture_id = (f"{session_id}_b{capture.index:03d}" if i == 0 else
                      f"{session_id}_b{capture.index:03d}_backoff_g{int(gain)}")
        request = _request(capture, gain, DWELL_S, capture_id, output_root, session_id)
        try:
            data_path, meta_path, rejection = _run(capturer, request)
        except CaptureError as exc:
            logger.error("block %d at %.3f MHz: %s", capture.index, capture.tune_hz / 1e6, exc)
            return CaptureOutcome(
                **base, capture_id=capture_id, meta_path=None, data_path=None,
                quality_passed=False, reference_level_readback_dbm=None,
                reference_level_verified=None, rejection_reason=None, error=str(exc),
                iq_bytes=0, elapsed_s=time.monotonic() - started,
            )

        quality = _read_quality(meta_path)
        quality.update(gain_db=gain, rejection=rejection, capture_id=capture_id)
        attempts.append(quality)
        clip = quality.get("clipping_ratio")
        last = i == len(GAIN_LADDER_DB) - 1
        if clip == 0.0 or last:
            try:
                iq_bytes = data_path.stat().st_size
            except OSError:
                iq_bytes = 0
            return CaptureOutcome(
                **(base | {
                    "gain_db": gain, "capture_id": capture_id,
                    "meta_path": str(meta_path), "data_path": str(data_path),
                    "quality_passed": bool(quality.get("quality_passed")),
                    "reference_level_readback_dbm": quality.get("reference_level_readback_dbm"),
                    "reference_level_verified": quality.get("reference_level_verified"),
                    "rejection_reason": rejection, "error": None, "iq_bytes": iq_bytes,
                    "elapsed_s": time.monotonic() - started,
                }),
            )
        logger.info("block %d: %.0f dB clips (%s), backing off", capture.index, gain, clip)
        _delete_iq(data_path)

    raise AssertionError("the final gain rung must return")


def _write_manifest(path: Path, *, session_id: str, outcomes: list[CaptureOutcome],
                    completion_status: str, started_utc: str,
                    skipped_blocks: list[dict[str, Any]] | None = None) -> None:
    """Atomically publish a self-identifying snapshot, never a torn JSON file.

    `skipped_blocks` (build_plan's blocks no ladder rate could cover, see its
    docstring) never got a `CaptureOutcome` -- no hardware ever ran for
    them -- so they are carried separately rather than faked into `captures`.
    """
    payload = {
        "session_id": session_id,
        "started_utc": started_utc,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "completion_status": completion_status,
        "dwell_s": DWELL_S,
        "gain_backoff_ladder_db": list(GAIN_LADDER_DB),
        "captures": [o.to_manifest_dict() for o in outcomes],
        "skipped_blocks": skipped_blocks or [],
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def manifest_is_complete(path: Path) -> bool:
    """True only for an atomically-written Stage C manifest marked complete."""
    try:
        return json.loads(path.read_text()).get("completion_status") == "completed"
    except (OSError, json.JSONDecodeError):
        return False


def _persistent_failure(error: str | None) -> bool:
    return bool(error) and any(marker in error for marker in (
        "exited unexpectedly", "already exited", "could not start", "stdin is closed/broken",
    ))


def build_plan(
    masks_dir: Path, empty_control_hz: float | None = None,
) -> tuple[list[tuple[TargetedCapture, str]], list[dict[str, Any]]]:
    """Stage B's productive blocks, plus the standing empty control.

    A block wider than the widest ladder rate can cover with DC held outside
    it (`TargetedPlanError`, `cellscan/survey/targeted.py::plan_capture`) is
    skipped rather than aborting the whole plan -- it keeps its original
    position among `productive` so a surviving block's `capture.index` still
    lines up with `productive[capture.index]` downstream, and is returned
    separately so the caller can still surface it as a finding (rule 8: fail
    loudly, never silently -- "loudly" here is a recorded `energy_no_match`
    finding, not a crashed survey) instead of it vanishing from the report.
    """
    items = blocks_from_jsonl(masks_dir / "blocks.jsonl")
    blocks = stitch_blocks(items)
    productive = productive_blocks(blocks, hypotheses_for_blocks(blocks))
    plan: list[tuple[TargetedCapture, str]] = []
    skipped_blocks: list[dict[str, Any]] = []
    for index, (block, _hyps) in enumerate(productive):
        try:
            capture = plan_capture(index, block.low_hz, block.high_hz)
        except TargetedPlanError as exc:
            logger.error("block %d (%.3f-%.3f MHz) cannot be planned: %s",
                         index, block.low_hz / 1e6, block.high_hz / 1e6, exc)
            skipped_blocks.append({
                "index": index,
                "block_low_hz": block.low_hz,
                "block_high_hz": block.high_hz,
                "error": str(exc),
            })
            continue
        plan.append((capture, "block"))

    if empty_control_hz is not None:
        control = plan_capture(
            len(productive),
            empty_control_hz - CONTROL_BLOCK_HZ / 2.0,
            empty_control_hz + CONTROL_BLOCK_HZ / 2.0,
        )
        plan.append((control, "control_empty"))
    return plan, skipped_blocks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path,
                        default=Path("tests/data/survey_masks/M15_S0"))
    parser.add_argument("--session-id", default="session")
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="take only the first N captures (smoke test)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--empty-control-hz", type=float, help="frequency independently verified to be empty at this site")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_root = output_dir

    plan, skipped_blocks = build_plan(args.masks_dir, args.empty_control_hz)
    if args.limit is not None:
        plan = plan[: args.limit]
    logger.info("plan: %d captures", len(plan))
    if skipped_blocks:
        logger.warning("%d block(s) too wide for any ladder rate, skipped: %s",
                       len(skipped_blocks),
                       ", ".join(f"{b['block_low_hz'] / 1e6:.3f}-{b['block_high_hz'] / 1e6:.3f} MHz"
                                 for b in skipped_blocks))

    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    outcomes: list[CaptureOutcome] = []
    first_capture, _ = plan[0]
    manifest_path = output_dir / "manifest.json"
    with open_session(
        technology=LABEL, session_id=args.session_id, location_id="lab", band=BAND,
        antenna=ANTENNA, environment=ENVIRONMENT, output_root=output_root,
        sample_rate_hz=first_capture.sample_rate_hz, bandwidth_hz=first_capture.passband_hz,
        gain_db=GAIN_CEILING_DB, duration_s=DWELL_S,
        binary_path=args.binary or default_binary_path(),
    ) as capturer:
        for capture, kind in plan:
            logger.info("capture %d/%d: block %.3f-%.3f MHz, tune %.3f MHz, %.2f MS/s",
                        capture.index + 1, len(plan), capture.block_low_hz / 1e6,
                        capture.block_high_hz / 1e6, capture.tune_hz / 1e6,
                        capture.sample_rate_hz / 1e6)
            outcome = take_capture(capturer, capture, output_root, args.session_id, kind)
            # M30 (D75): when this block's capture ended (measurement only).
            block_timeline.record_event(
                output_dir / block_timeline.TIMELINE_FILENAME, capture.index,
                block_timeline.EVENT_CAPTURE_FINISHED, kind=kind,
                ok=outcome.error is None,
            )
            outcomes.append(outcome)
            _write_manifest(manifest_path, session_id=args.session_id, outcomes=outcomes,
                            completion_status="in_progress", started_utc=started_utc,
                            skipped_blocks=skipped_blocks)
            if _persistent_failure(outcome.error):
                logger.error("aborting Stage C: persistent capture process died: %s", outcome.error)
                return 2

    _write_manifest(manifest_path, session_id=args.session_id, outcomes=outcomes,
                    completion_status="completed", started_utc=started_utc,
                    skipped_blocks=skipped_blocks)

    elapsed = time.monotonic() - started
    total_bytes = sum(o.iq_bytes for o in outcomes)
    rejected = [o for o in outcomes if not o.quality_passed]
    logger.info("done: %d captures, %.1f s wall clock, %.2f GB IQ kept, "
                "%d quality rejections",
                len(outcomes), elapsed, total_bytes / 1e9, len(rejected))
    for o in rejected:
        logger.info("  rejected: %s %s", o.capture_id, o.rejection_reason or o.error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
