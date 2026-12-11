# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capture an operator-supplied NR SSB candidate and optional controls.

This driver captures the candidate and any configured controls using the
same capture settings, allowing offline SSB detection to be cross-checked.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.registry import open_capturer
from tools.nr_sweep_capture import (
    BANDWIDTH_HZ,
    DURATION_S,
    GAIN_DB,
    MIN_FREE_BYTES,
    SAMPLE_RATE_HZ,
    Tile,
    build_tile_plan,
)

logger = logging.getLogger("nr_sss_capture")

# docs/NR_DECODER.md §2.5: the Stage A detection, and the tile that holds it.
DETECTION_TILE_INDEX = 54
DETECTION_GSCN = 6648


def stage_b_tiles() -> list[Tile]:
    """The Stage A tile holding GSCN 6648, plus Stage A's two controls.

    Taken from `build_tile_plan()` rather than written out here, so the tile
    centre, its GSCN candidate list and the controls' candidate lists are
    literally the Stage A objects and cannot drift from them.
    """
    plan = build_tile_plan()
    detection = plan[DETECTION_TILE_INDEX]
    if DETECTION_GSCN not in detection.gscn:
        raise RuntimeError(
            f"tile {DETECTION_TILE_INDEX} no longer covers GSCN {DETECTION_GSCN}; "
            "the tile plan has changed and the Stage A detection must be relocated"
        )
    controls = [t for t in plan if t.kind == "negative_control"]
    return [detection, *controls]


def run_round(round_no: int, output_root: Path, manifest_path: Path, dry_run: bool) -> int:
    tiles = stage_b_tiles()
    logger.info(
        "Stage B round %d: %d captures, %.2f GB of IQ",
        round_no, len(tiles), len(tiles) * SAMPLE_RATE_HZ * DURATION_S * 8 / 1e9,
    )
    if dry_run:
        for t in tiles:
            logger.info("  t%03d %10.3f MHz  %4d gscn  %s  [%s]",
                        t.index, t.centre_hz / 1e6, len(t.gscn), t.note, t.kind)
        return 0

    capturer = open_capturer()
    records, failures = [], 0
    started = time.time()
    for tile in tiles:
        if shutil.disk_usage(output_root).free < MIN_FREE_BYTES:
            logger.error("aborting at tile %d: not enough free space", tile.index)
            break
        capture_id = f"m11b_r{round_no}_t{tile.index:03d}_{int(round(tile.centre_hz))}"
        request = CaptureRequest(
            centre_freq_hz=tile.centre_hz,
            bandwidth_hz=BANDWIDTH_HZ,
            sample_rate_hz=SAMPLE_RATE_HZ,
            duration_s=DURATION_S,
            gain_db=GAIN_DB,
            band=tile.band_assertion,
            antenna="default",
            environment="indoor",
            session_id=f"m11b_r{round_no}",
            location_id="lab",
            capture_id=capture_id,
            output_root=output_root,
            technology="nr5g",
        )
        record = {**asdict(tile), "round": round_no, "capture_id": capture_id}
        try:
            result = capturer.capture(request)
        except (CaptureError, CaptureRejected) as exc:
            failures += 1
            record["ok"] = False
            record["error"] = f"{type(exc).__name__}: {exc}"
            logger.error("t%03d %.3f MHz FAILED: %s", tile.index, tile.centre_hz / 1e6, exc)
        else:
            record["ok"] = True
            record["meta_path"] = str(result.meta_path)
            record["data_path"] = str(result.data_path)
            record["actual_rate_hz"] = result.actual_rate_hz
            record["actual_centre_hz"] = result.actual_centre_hz
            record["sample_count"] = result.sample_count
            logger.info("t%03d %10.3f MHz  ok  (%.0f s)", tile.index,
                        tile.centre_hz / 1e6, time.time() - started)
        records.append(record)
        manifest_path.write_text(json.dumps(records, indent=1))
    logger.info("round %d done: %d captures, %d failures", round_no, len(records), failures)
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("ota_dataset").resolve())
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manifest = args.manifest or args.output_root / f"m11b_round{args.round}_manifest.json"
    return run_round(args.round, args.output_root, manifest, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
