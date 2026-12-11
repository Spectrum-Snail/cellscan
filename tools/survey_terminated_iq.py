#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capture a terminated-input noise control while retaining its IQ.

Requires the OTA backend's receiver **with a terminated input**. Every sample this captures is
receiver noise by construction, so every LTE PSS detection made on it is a
false alarm by construction. That is the whole point.

**Why this is a new tool and not a flag on `tools/survey_sweep.py`.** That tool
deletes each tile's `.sigmf-data` inside `sweep_tile`'s `finally` and returns
non-zero if any IQ survives — docs/SURVEY.md §1.9's retention rule, enforced by
the tool rather than by a later pass. It is not given an escape hatch here.

**Why the retention rule gets an exception.** Correlation-based analysis needs
the complex samples, including phase; a power spectrum cannot substitute for
the retained IQ. Use this capture as a negative control for downstream tests.

The IQ therefore lands under its own session root and stays there. It is a
**correlator-facing negative control**, not a sweep tile, and nothing here
writes a PSD or touches any other survey output.

Everything else is `tools/survey_sweep.py`'s path, deliberately: the same
`tile_plan()`, the same 61.44 MS/s and 49.2 MHz passband, the same four-rung
gain ladder with the same probe dwell, the same `--label ambiguous /
--band unknown` operator assertions, and the same fixed argument
set that the capture runner builds. The dwell is 0.25 s rather than the
sweep's 0.5 s, so a terminated tile is the same *kind of object* as a
targeted block capture and can go
through the identical classifier path.

Usage:
    python tools/survey_terminated_iq.py --output-dir survey_out/terminated-control
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest, Capturer
from cellscan.capture.registry import ota_default_binary_path as default_binary_path
from cellscan.capture.registry import open_capturer
from cellscan.survey.band_plan import (
    SURVEY_SAMPLE_RATE_HZ,
    TILE_PASSBAND_HZ,
    Tile,
    tile_plan,
)

logger = logging.getLogger("cellscan.survey.terminated_iq")

# Identical to `tools/survey_sweep.py`'s, and imported by eye rather than by
# name because that module's constants are entangled with its PSD path. Any
# divergence here would mean the negative control was not taken through the
# same path as the sweep it stands in for, which is the one thing it must be.
LABEL = "ambiguous"
BAND = "unknown"
ANTENNA = "unknown"
ENVIRONMENT = "indoor"
PROBE_DWELL_S = 0.05
GAIN_LADDER_DB = (30.0, 45.0, 60.0, 75.0)

# Stage C's dwell, not Stage 0's 0.5 s. `tools/survey_classify_capture.py`
# uses 0.25 s and `cellscan/survey/classify.py` reads the first 100 ms of it,
# so a terminated tile taken this way is the same kind of object as one of
# targeted block captures and needs no special case downstream.
# 0.25 s at 61.44 MS/s is 122.9 MB, and 28 tiles is 3.44 GB.
DWELL_S = 0.25


@dataclass
class TerminatedOutcome:
    index: int
    kind: str
    centre_hz: float
    tune_hz: float
    sample_rate_hz: float
    passband_hz: float
    block_low_hz: float
    block_high_hz: float
    gain_db: float | None
    gain_probe: list[dict[str, Any]]
    capture_id: str
    meta_path: str | None
    data_path: str | None
    quality_passed: bool
    rejection_reason: str | None
    error: str | None
    iq_bytes: int
    elapsed_s: float


def _read_quality(meta_path: Path) -> dict[str, Any]:
    raw = json.loads(meta_path.read_text())
    ann = (raw.get("annotations") or [{}])[0]
    return {
        "clipping_ratio": ann.get("ota:clipping_ratio"),
        "rms_dbfs": ann.get("ota:rms_dbfs"),
        "peak_dbfs": ann.get("ota:peak_dbfs"),
        "quality_passed": ann.get("ota:quality_passed"),
        "dropped_sample_count": ann.get("ota:dropped_sample_count"),
    }


def _request(
    tile: Tile,
    gain_db: float,
    duration_s: float,
    capture_id: str,
    output_root: Path,
    session_id: str,
) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=float(tile.centre_hz),
        bandwidth_hz=TILE_PASSBAND_HZ,
        sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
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
    try:
        result = capturer.capture(request)
        return result.data_path, result.meta_path, None
    except CaptureRejected as exc:
        return exc.result.data_path, exc.result.meta_path, str(exc)


def probe_gain(
    capturer: Capturer, tile: Tile, output_root: Path, session_id: str
) -> tuple[float, list[dict[str, Any]]]:
    """Highest ladder rung with `clipping_ratio == 0`. Probe IQ is deleted.

    Kept even though docs/SURVEY.md §4.8 measured that it buys nothing — 208
    probes, not one clipped, 75 dB chosen every time — because dropping it
    would mean this control was taken by a different procedure from the sweep
    it is the control for. Deleting a probe's own IQ moments after writing it
    is not a retention pass over `raw_iq/`; it removes only files this
    function created.
    """
    chosen = GAIN_LADDER_DB[0]
    records: list[dict[str, Any]] = []
    for gain in GAIN_LADDER_DB:
        capture_id = f"{session_id}_t{tile.index:03d}_probe_g{int(gain)}"
        request = _request(
            tile, gain, PROBE_DWELL_S, capture_id, output_root, session_id
        )
        try:
            data_path, meta_path, rejection = _run(capturer, request)
        except CaptureError as exc:
            records.append({"gain_db": gain, "error": str(exc)})
            logger.warning("tile %d: probe at %.0f dB failed: %s",
                           tile.index, gain, exc)
            break
        try:
            quality = _read_quality(meta_path)
        finally:
            try:
                data_path.unlink()
            except OSError:
                pass
        quality["gain_db"] = gain
        quality["rejection"] = rejection
        records.append(quality)
        clip = quality.get("clipping_ratio")
        if clip is None or clip > 0.0:
            logger.info("tile %d: %.0f dB clips (%s), keeping %.0f dB",
                        tile.index, gain, clip, chosen)
            break
        chosen = gain
    return chosen, records


def take_tile(
    capturer: Capturer,
    tile: Tile,
    output_root: Path,
    session_id: str,
) -> TerminatedOutcome:
    """Capture one terminated tile and **keep** its IQ."""
    started = time.monotonic()
    gain, probes = probe_gain(capturer, tile, output_root, session_id)
    capture_id = f"{session_id}_t{tile.index:03d}"
    request = _request(tile, gain, DWELL_S, capture_id, output_root, session_id)

    # `block_*` mirror the tile's evaluated passband so that this manifest is
    # shaped like `tools/survey_classify_capture.py`'s and the scoring tools
    # need no special case for a terminated session.
    base = dict(
        index=tile.index,
        kind="terminated_tile",
        centre_hz=float(tile.centre_hz),
        tune_hz=float(tile.centre_hz),
        sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
        passband_hz=TILE_PASSBAND_HZ,
        block_low_hz=float(tile.centre_hz) - TILE_PASSBAND_HZ / 2.0,
        block_high_hz=float(tile.centre_hz) + TILE_PASSBAND_HZ / 2.0,
        gain_db=gain,
        gain_probe=probes,
        capture_id=capture_id,
    )
    try:
        data_path, meta_path, rejection = _run(capturer, request)
    except CaptureError as exc:
        logger.error("tile %d at %.3f MHz: %s",
                     tile.index, tile.centre_hz / 1e6, exc)
        return TerminatedOutcome(
            **base, meta_path=None, data_path=None, quality_passed=False,
            rejection_reason=None, error=str(exc), iq_bytes=0,
            elapsed_s=time.monotonic() - started,
        )

    quality = _read_quality(meta_path)
    try:
        iq_bytes = data_path.stat().st_size
    except OSError:
        iq_bytes = 0
    logger.info(
        "tile %d at %.3f MHz: gain %.0f dB, rms %.1f dBFS, %.1f MB kept",
        tile.index, tile.centre_hz / 1e6, gain,
        quality.get("rms_dbfs") or float("nan"), iq_bytes / 1e6,
    )
    return TerminatedOutcome(
        **base,
        meta_path=str(meta_path),
        data_path=str(data_path),
        quality_passed=bool(quality.get("quality_passed")),
        rejection_reason=rejection,
        error=None,
        iq_bytes=iq_bytes,
        elapsed_s=time.monotonic() - started,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--session-id", default="terminated-control")
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--tiles", default=None,
                        help="comma-separated tile indices; default all tiles")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tiles = tile_plan()
    if args.tiles:
        wanted = {int(x) for x in args.tiles.split(",")}
        tiles = [t for t in tiles if t.index in wanted]
    logger.info("plan: %d terminated tiles, %.2f GB of IQ to keep",
                len(tiles),
                len(tiles) * DWELL_S * SURVEY_SAMPLE_RATE_HZ * 8 / 1e9)

    capturer = open_capturer(binary_path=args.binary or default_binary_path())
    started = time.monotonic()
    outcomes: list[TerminatedOutcome] = []
    for tile in tiles:
        outcome = take_tile(capturer, tile, output_dir, args.session_id)
        outcomes.append(outcome)
        (output_dir / "manifest.json").write_text(json.dumps({
            "session_id": args.session_id,
            "written_utc": datetime.now(timezone.utc).isoformat(),
            "input": "terminated",
            "dwell_s": DWELL_S,
            "probe_dwell_s": PROBE_DWELL_S,
            "sample_rate_hz": SURVEY_SAMPLE_RATE_HZ,
            "passband_hz": TILE_PASSBAND_HZ,
            "captures": [asdict(o) for o in outcomes],
        }, indent=2))

    elapsed = time.monotonic() - started
    total = sum(o.iq_bytes for o in outcomes)
    rejected = [o for o in outcomes if not o.quality_passed]
    logger.info("done: %d tiles, %.1f s wall clock, %.2f GB IQ kept, "
                "%d quality rejections",
                len(outcomes), elapsed, total / 1e9, len(rejected))
    for o in rejected:
        logger.info("  rejected: %s %s", o.capture_id,
                    o.rejection_reason or o.error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
