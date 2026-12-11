# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage A capture driver — walk the GSCN raster of every covered NR band.

Takes the Stage A captures *before* any detector code exists (CLAUDE.md's
capture-first rule, and docs/WCDMA_DECODER.md §2.3 for why: a detector written
after the data has been seen cannot be trusted to have been written honestly).

Why this tiles rather than capturing one file per GSCN
-----------------------------------------------------
`enumerate_gscn()` returns 1664 distinct synchronization-raster points across
the ten bands of `NR_DL_BANDS`. One 2 s capture per point would be 409 GB and
about 3.3 hours per round -- and would be pointless, because a single 15.36 MS/s
capture already contains many GSCN points at once.

So the sweep captures *tiles*: each tile centre is placed so that every GSCN
point assigned to it lies within `MAX_GSCN_OFFSET_HZ` of the tile centre, and
the detector reaches each point by mixing it to baseband offline. Every GSCN
point `enumerate_gscn()` returns is covered exactly once; nothing is skipped
and nothing is snapped.

`MAX_GSCN_OFFSET_HZ` = 4.5 MHz is set by the widest thing the detector has to
see intact: the PSS at 30 kHz SCS spans 127 x 30 kHz = 3.81 MHz centred on
SS_REF, so its far edge sits at 4.5 + 1.905 = 6.41 MHz, inside the 7.68 MHz
Nyquist edge of a 15.36 MS/s capture with ~1.3 MHz to spare. The measured
passband of this receiver at this rate is flat to within ~1 dB out to
+/-7.25 MHz (docs/NR_DECODER.md §2.2), so the margin is real and not assumed.

Rate, label and output directory are Stage 0's findings (docs/NR_DECODER.md
§1.6): 15.36 MS/s, decimation 1 / 4, `--label nr5g`, `raw_iq/nr5g/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.registry import open_capturer
from cellscan.model.arfcn import (
    enumerate_gscn,
    gscn_to_hz,
    hz_to_gscn_ceil,
    hz_to_gscn_floor,
)
from cellscan.model.nr_constants import NR_DL_BANDS

logger = logging.getLogger("nr_sweep_capture")

# docs/NR_DECODER.md §1.6 -- the two rates verified in Stage 0. Stage A is
# SSB-only, so 15.36 MS/s (decimation 1 / 4).
SAMPLE_RATE_HZ = 15.36e6
# docs/CAPTURE_INTERFACE.md §4: the OTA capture tool caps --bandwidth at
# sample_rate * 0.80078125. 12.288 MHz is 0.8 * 15.36e6, just inside it.
BANDWIDTH_HZ = 12.288e6
DURATION_S = 2.0
GAIN_DB = 42.0

# See module docstring. Half the tile step.
MAX_GSCN_OFFSET_HZ = 4.5e6

# Abort rather than fill the root filesystem. 26.5 GB per round of IQ.
MIN_FREE_BYTES = 6_000_000_000

# docs/M11_NR5G_PLAN.md Stage A: both are mandatory, and both are swept with
# exactly the same parameters as a raster tile.


@dataclass(frozen=True)
class Tile:
    """One capture: a centre frequency and the GSCN points it covers."""

    index: int
    centre_hz: float
    gscn: tuple[int, ...]
    gscn_hz: tuple[float, ...]
    bands: tuple[int, ...]
    kind: str  # "raster" or "negative_control"
    band_assertion: str  # CLAUDE.md rule 5: an assertion, never a finding
    note: str


def build_tile_plan(controls=()) -> list[Tile]:
    """Cover every GSCN point of every band in NR_DL_BANDS, plus the controls.

    Greedy left-to-right packing over the sorted union of raster points. A
    point covered by two bands (n7/n38/n41 overlap) is captured once and
    attributed to both.
    """
    by_point: dict[tuple[int, float], list[int]] = {}
    for band in sorted(NR_DL_BANDS):
        for entry in enumerate_gscn(band):
            by_point.setdefault((entry.gscn, entry.freq_hz), []).append(band)

    points = sorted((freq, gscn, tuple(by_point[(gscn, freq)])) for (gscn, freq) in by_point)

    tiles: list[Tile] = []
    i = 0
    while i < len(points):
        j = i
        while j + 1 < len(points) and points[j + 1][0] - points[i][0] <= 2 * MAX_GSCN_OFFSET_HZ:
            j += 1
        group = points[i : j + 1]
        centre = (group[0][0] + group[-1][0]) / 2.0
        bands = sorted({b for _, _, bs in group for b in bs})
        tiles.append(
            Tile(
                index=len(tiles),
                centre_hz=centre,
                gscn=tuple(g for _, g, _ in group),
                gscn_hz=tuple(f for f, _, _ in group),
                bands=tuple(bands),
                kind="raster",
                band_assertion=f"n{bands[0]}",
                note="n" + "/n".join(str(b) for b in bands),
            )
        )
        i = j + 1

    for name, freq, band_assertion in controls:
        # A control that is not swept is not a control. Give each one the same
        # GSCN candidate list any raster tile at that centre would get -- every
        # synchronization-raster point within MAX_GSCN_OFFSET_HZ -- derived
        # straight from the §5.4.3.1 formula rather than from a band table,
        # because neither control centre need lie in a transcribed NR band and
        # the point is to run the detector *identically* on a signal known not
        # to be NR. Getting this wrong once, by shipping the controls with an
        # empty candidate list so that zero hypotheses were tested on them, is
        # why the comment is this long.
        gscn = [
            g
            for g in range(
                hz_to_gscn_ceil(freq - MAX_GSCN_OFFSET_HZ),
                hz_to_gscn_floor(freq + MAX_GSCN_OFFSET_HZ) + 1,
            )
        ]
        tiles.append(
            Tile(
                index=len(tiles),
                centre_hz=float(freq),
                gscn=tuple(gscn),
                gscn_hz=tuple(gscn_to_hz(g) for g in gscn),
                bands=(),
                kind="negative_control",
                band_assertion=band_assertion,
                note=name,
            )
        )
    return tiles


def _capture_id(round_no: int, tile: Tile) -> str:
    return f"m11a_r{round_no}_t{tile.index:03d}_{int(round(tile.centre_hz))}"


def run_round(round_no: int, output_root: Path, manifest_path: Path, dry_run: bool, controls=()) -> int:
    tiles = build_tile_plan(controls)
    logger.info(
        "round %d: %d tiles (%d raster + %d controls), %d GSCN points, "
        "%.1f GB of IQ, ~%.0f min",
        round_no,
        len(tiles),
        sum(1 for t in tiles if t.kind == "raster"),
        sum(1 for t in tiles if t.kind == "negative_control"),
        sum(len(t.gscn) for t in tiles),
        len(tiles) * SAMPLE_RATE_HZ * DURATION_S * 8 / 1e9,
        len(tiles) * 7.2 / 60,
    )
    if dry_run:
        for t in tiles:
            logger.info(
                "  t%03d %10.3f MHz  %4d gscn  %s", t.index, t.centre_hz / 1e6, len(t.gscn), t.note
            )
        return 0

    capturer = open_capturer()
    records = []
    failures = 0
    started = time.time()
    for tile in tiles:
        free = shutil.disk_usage(output_root).free
        if free < MIN_FREE_BYTES:
            logger.error("aborting at tile %d: only %.1f GB free", tile.index, free / 1e9)
            break

        capture_id = _capture_id(round_no, tile)
        request = CaptureRequest(
            centre_freq_hz=tile.centre_hz,
            bandwidth_hz=BANDWIDTH_HZ,
            sample_rate_hz=SAMPLE_RATE_HZ,
            duration_s=DURATION_S,
            gain_db=GAIN_DB,
            band=tile.band_assertion,
            antenna="default",
            environment="indoor",
            session_id=f"m11a_r{round_no}",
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
            record["decimation"] = result.decimation
            record["sample_count"] = result.sample_count
            logger.info(
                "t%03d/%d %10.3f MHz  %4d gscn  ok  (%.0f s elapsed)",
                tile.index,
                len(tiles) - 1,
                tile.centre_hz / 1e6,
                len(tile.gscn),
                time.time() - started,
            )
        records.append(record)
        manifest_path.write_text(json.dumps(records, indent=1))

    logger.info(
        "round %d done: %d captures, %d failures, %.1f min",
        round_no, len(records), failures, (time.time() - started) / 60,
    )
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("ota_dataset").resolve(),
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--negative-control", action="append", nargs=3, default=[],
                        metavar=("LABEL", "HZ", "BAND"), help="repeat for each known local control")
    args = parser.parse_args(argv)
    try:
        controls = [(label, float(hz), band) for label, hz, band in args.negative_control]
    except ValueError:
        parser.error("control frequencies must be numbers in Hz")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    manifest = args.manifest or Path(f"ota_dataset/m11a_round{args.round}_manifest.json").resolve()
    return run_round(args.round, args.output_root.resolve(), manifest, args.dry_run, controls)


if __name__ == "__main__":
    raise SystemExit(main())
