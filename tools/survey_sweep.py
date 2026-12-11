#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage 0 — capture every survey tile, keep the PSD, delete the IQ.

Requires the OTA backend's receiver. Nothing else in `cellscan/survey/` does.

Per tile, in this order, in one function (`sweep_tile`):

  1. capture the dwell, backing gain off only if it clips (M16 task 3,
     docs/CAPTURE_INTERFACE.md §13 -- each attempt is a real dwell, kept
     immediately if it doesn't clip; IQ from a backed-off attempt is
     deleted as soon as its metadata has been read),
  2. compute the Welch PSD from the kept attempt,
  3. write the `.npz`,
  4. **delete the `.sigmf-data` before returning.**

The capturer is a persistent OTA capture tool using `--stdin-session` (M16 task 2,
`cellscan.capture.persistent_runner.PersistentOtaCapturer`): one open device
session for the whole sweep instead of a process relaunch per capture.

Step 4 is in a `finally`, so a tile whose PSD computation fails still leaves
no IQ behind. There is no cleanup pass at the end of the sweep and there must
never be one: docs/ROADMAP.md M15 "Retention" makes the sweep tool itself
responsible, and forbids any retention pass over `raw_iq/` for the duration of
M15.

A tile that the OTA capture tool's quality gate rejects is a **recorded outcome**, not
an exception: `--keep-rejected-iq` means the IQ is on disk anyway, so the PSD
is computed and written with `quality_passed = false` and the reason. M11
Stage A found bands where no gain worked at all (n78 above ~3391 MHz, rejected
for RMS below -100 dBFS across a 42-82 dB sweep); the sweep must walk past
those, not stop on them.

Usage:
    python tools/survey_sweep.py --output-dir survey_out/<sweep-id>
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
from cellscan.capture.registry import configured_device_capabilities, open_session
from cellscan.survey import disk_floor
from cellscan.survey.retained_iq import sweep_id_from_iq_name
from cellscan.survey.band_plan import (
    SURVEY_SAMPLE_RATE_HZ,
    TILE_PASSBAND_HZ,
    Tile,
    tile_plan,
)
from cellscan.survey.psd import (
    DEFAULT_NPERSEG,
    PSD_FORMAT_VERSION,
    DEFAULT_OVERLAP_FRACTION,
    DEFAULT_WINDOW,
    PsdMetadata,
    TilePsd,
    equivalent_noise_bandwidth_hz,
    to_dbfs,
    welch_psd_from_file,
    write_tile_psd,
)

_CAPS = configured_device_capabilities()

logger = logging.getLogger("cellscan.survey.sweep")

# docs/CAPTURE_INTERFACE.md §4 / the OTA capture tool's CaptureConfig.cpp:259
# -- an OTA `--label` must be one of empty, gsm, wcdma, hspa_wcdma, lte, nr5g,
# ambiguous. Confirmed by reading validateConfig, not assumed: M11 Stage 0
# found `nr` rejected with exit 2 where `nr5g` was required, so no new value
# is invented here.
#
# A survey tile is labelled `ambiguous`: the technology is exactly what the
# survey has not determined yet, which is what that label means. `empty` would
# be wrong twice over -- it is an assertion that nothing is transmitting, and
# QualityMetrics.cpp:112 inverts the RMS gate for it, so a tile carrying real
# carriers would be *rejected* for being too loud.
SURVEY_LABEL = "ambiguous"

# Operator assertions, never findings (CLAUDE.md §3 rule 5). `--band unknown`
# because a tile spans several bands by construction.
SURVEY_BAND = "unknown"
SURVEY_ANTENNA = "unknown"
SURVEY_ENVIRONMENT = "indoor"

# Dwell. 0.5 s at 61.44 MS/s is 30.72 Msamples = 1874 Welch segments at the
# defaults, which puts the standard error of a noise-floor bin near 0.1 dB --
# far more stable than any Stage A percentile needs. It costs 246 MB of peak
# disk and about 0.6 s of a ~6 s per-capture wall clock, the rest of which is
# device scan, open, configure and teardown. Halving it would save 0.6 s per
# tile and buy nothing; lengthening it buys 0.05 dB.
DWELL_S = 0.5

# docs/CAPTURE_INTERFACE.md §13: main/reflevel has a confirmed hard ceiling
# around 55 dB of gain in raw mode on THIS hardware -- an empirical bisection
# result (2026-09-03: --gain 55 always succeeds, --gain 56 always fails,
# deterministically, confirmed at two centre frequencies), not a spec value
# and not confirmed stable across a different unit or firmware version.
# Requesting more silently fails to apply (the vendor SDK configuration call returns
# non-OK, not an exception) -- the old ladder's top two rungs, 60 and 75 dB,
# were very likely never actually running on any past sweep.
GAIN_CEILING_DB = _CAPS.survey_gain_ladder_db[0] if _CAPS is not None else None

# Backoff ladder, descending from the ceiling. docs/CAPTURE_INTERFACE.md §4b:
# "use the highest gain that gives ota:clipping_ratio == 0, then stop tuning
# it." M16 task 3 replaces the old always-probe-every-rung policy with
# try-the-ceiling-first, back-off-only-on-clipping: SURVEY.md §1.11/§4.8
# measured the old 4-rung probe-every-tile policy at 208 of 260 Stage C
# captures being probes that never once clipped, costing three quarters of
# the sweep's wall clock for a decision that came out the same way every
# time. Every attempt below is a real DWELL_S capture, not a throwaway probe
# -- there is no separate probe phase any more, and clipping_ratio == 0.0 on
# the first (ceiling) attempt means that capture is simply kept, with zero
# extra captures spent on it.
GAIN_BACKOFF_LADDER_DB = _CAPS.survey_gain_ladder_db if _CAPS is not None else None


@dataclass
class TileOutcome:
    """One tile's record in the sweep manifest."""

    tile_index: int
    centre_hz: float
    sample_rate_hz: float
    passband_hz: float
    gain_db: float | None
    gain_backoff_attempts: list[dict[str, Any]]
    psd_path: str | None
    quality_passed: bool
    rejection_reason: str | None
    error: str | None
    n_segments: int | None
    iq_bytes: int
    elapsed_s: float
    # Which `.npz` format this tile's file is in (docs/ARCHITECTURE.md D32).
    # `None` when no PSD was written at all. A manifest reader can tell
    # whether a sweep carries max-hold without opening 28 `.npz` files; a
    # manifest written before GUI Stage 4 has no such key, which is itself
    # the "1.0" answer.
    psd_format_version: str | None = None


def _read_quality(meta_path: Path) -> dict[str, Any]:
    """`clipping_ratio` / `rms_dbfs` / `peak_dbfs` straight from the metadata.

    `CaptureResult` carries the gate fields but not these three diagnostics
    (docs/CAPTURE_INTERFACE.md §8.5 lists them as "Diagnosis"), and the gain
    backoff decision is exactly the case that needs them.
    """
    raw = json.loads(meta_path.read_text())
    glob = raw.get("global") or {}
    ann = (raw.get("annotations") or [{}])[0]
    return {
        "clipping_ratio": ann.get("ota:clipping_ratio"),
        "rms_dbfs": ann.get("ota:rms_dbfs"),
        "peak_dbfs": ann.get("ota:peak_dbfs"),
        "quality_passed": ann.get("ota:quality_passed"),
        "dropped_sample_count": ann.get("ota:dropped_sample_count"),
        # docs/CAPTURE_INTERFACE.md §13: False means the requested gain was
        # not confirmed applied -- recorded for visibility, not (yet) acted
        # on by the backoff decision itself, which is about clipping_ratio.
        "reference_level_verified": glob.get("ota:reference_level_verified"),
    }


def _request(
    tile: Tile,
    gain_db: float,
    duration_s: float,
    capture_id: str,
    output_root: Path,
    sweep_id: str,
) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=float(tile.centre_hz),
        bandwidth_hz=TILE_PASSBAND_HZ,
        sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
        duration_s=duration_s,
        gain_db=gain_db,
        band=SURVEY_BAND,
        antenna=SURVEY_ANTENNA,
        environment=SURVEY_ENVIRONMENT,
        session_id=sweep_id,
        location_id="lab",
        capture_id=capture_id,
        output_root=output_root,
        technology=SURVEY_LABEL,
    )


def _run(capturer: Capturer, request: CaptureRequest) -> tuple[Path, Path, str | None]:
    """Run one capture. Returns `(data_path, meta_path, rejection_reason)`.

    A quality rejection comes back as a reason string, never as a raised
    exception -- Gate 0 requires it recorded. A hard failure still raises.
    """
    # M30 (D75): before every radio capture, stop (loudly, by raising
    # `DiskFloorError`, which no caller here catches) rather than start one the
    # filesystem cannot hold.
    disk_floor.check_before_capture(
        request.output_root, request.sample_rate_hz, request.duration_s,
        what=f"Stage 0 capture {request.capture_id}",
        technology=request.technology,
    )
    try:
        result = capturer.capture(request)
        return result.data_path, result.meta_path, None
    except CaptureRejected as exc:
        return exc.result.data_path, exc.result.meta_path, str(exc)


def _delete_iq(data_path: Path, *, keep_iq: bool = False) -> int:
    """Delete one tile's `.sigmf-data`. Returns the bytes reclaimed."""
    if keep_iq:
        logger.info("validation retention: keeping %s", data_path.name)
        return 0
    try:
        size = data_path.stat().st_size
    except OSError:
        return 0
    data_path.unlink()
    logger.info("deleted %s (%.1f MB)", data_path.name, size / 1e6)
    return size


def capture_with_gain_backoff(
    capturer: Capturer,
    tile: Tile,
    output_root: Path,
    sweep_id: str,
    keep_iq: bool = False,
) -> tuple[Path, Path, str | None, float, list[dict[str, Any]], int]:
    """Capture this tile's dwell, backing gain off only when it clips.

    M16 task 3 (docs/CAPTURE_INTERFACE.md §13). Tries `GAIN_BACKOFF_LADDER_DB`
    top-down; the first rung with `clipping_ratio == 0.0` is kept immediately
    -- no further captures at this tile. A rung that clips has its IQ deleted
    and the next lower rung is tried; if the ladder is exhausted the last
    attempt's outcome stands as-is (a quality-gate rejection, exactly as
    before this change -- not a new failure mode). A hard failure
    (`CaptureError`) propagates immediately, same as the old `probe_gain`.

    Returns `(data_path, meta_path, rejection_reason, chosen_gain_db,
    attempt_records, peak_iq_bytes)` -- the returned `data_path`/`meta_path`
    are the KEPT attempt's, still on disk; the caller (`sweep_tile`) computes
    the PSD from them and deletes the IQ itself, exactly as it already did
    for the old single post-probe dwell.
    """
    records: list[dict[str, Any]] = []
    peak_bytes = 0

    for i, gain in enumerate(GAIN_BACKOFF_LADDER_DB):
        capture_id = (
            f"{sweep_id}_t{tile.index:03d}" if i == 0
            else f"{sweep_id}_t{tile.index:03d}_backoff_g{int(gain)}"
        )
        request = _request(tile, gain, DWELL_S, capture_id, output_root, sweep_id)
        data_path, meta_path, rejection = _run(capturer, request)

        quality = _read_quality(meta_path)
        quality["gain_db"] = gain
        quality["rejection"] = rejection
        records.append(quality)

        clip = quality.get("clipping_ratio")
        is_last_rung = i == len(GAIN_BACKOFF_LADDER_DB) - 1
        if (clip is not None and clip == 0.0) or is_last_rung:
            if clip != 0.0:
                logger.warning(
                    "tile %d: gain backoff ladder exhausted at %.0f dB "
                    "(clip=%s) -- keeping it as a quality-gate outcome",
                    tile.index, gain, clip,
                )
            elif i > 0:
                logger.info("tile %d: backed off to %.0f dB after %d rung(s)",
                            tile.index, gain, i + 1)
            peak_bytes = max(peak_bytes, data_path.stat().st_size if data_path.exists() else 0)
            return data_path, meta_path, rejection, gain, records, peak_bytes

        logger.info("tile %d: %.0f dB clips (ratio=%s), backing off",
                    tile.index, gain, clip)
        peak_bytes = max(peak_bytes, _delete_iq(data_path, keep_iq=keep_iq))

    raise AssertionError("unreachable: the last rung always returns above")


def sweep_tile(
    capturer: Capturer,
    tile: Tile,
    output_dir: Path,
    output_root: Path,
    sweep_id: str,
    nperseg: int = DEFAULT_NPERSEG,
    keep_iq: bool = False,
) -> TileOutcome:
    """Capture one tile, write its PSD, and retain/delete IQ by policy."""
    started = time.monotonic()
    gain = GAIN_BACKOFF_LADDER_DB[0]  # reported if capture_with_gain_backoff never returns

    try:
        data_path, meta_path, rejection, gain, backoff_records, peak_bytes = \
            capture_with_gain_backoff(capturer, tile, output_root, sweep_id, keep_iq)
    except CaptureError as exc:
        logger.error("tile %d at %.3f MHz: %s",
                     tile.index, tile.centre_hz / 1e6, exc)
        return TileOutcome(
            tile_index=tile.index,
            centre_hz=float(tile.centre_hz),
            sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
            passband_hz=TILE_PASSBAND_HZ,
            gain_db=gain,
            gain_backoff_attempts=[],
            psd_path=None,
            quality_passed=False,
            rejection_reason=None,
            error=str(exc),
            n_segments=None,
            iq_bytes=0,
            elapsed_s=time.monotonic() - started,
        )

    try:
        peak_bytes = max(peak_bytes, data_path.stat().st_size)
        quality = _read_quality(meta_path)
        timestamp = json.loads(meta_path.read_text())["captures"][0]["core:datetime"]

        freq, power, n_segments, power_max = welch_psd_from_file(
            data_path, SURVEY_SAMPLE_RATE_HZ, nperseg=nperseg
        )
        meta = PsdMetadata(
            sweep_id=sweep_id,
            tile_index=tile.index,
            centre_hz=float(tile.centre_hz),
            sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
            gain_db=gain,
            timestamp_utc=timestamp,
            resolution_hz=SURVEY_SAMPLE_RATE_HZ / nperseg,
            nperseg=nperseg,
            window=DEFAULT_WINDOW,
            overlap_fraction=DEFAULT_OVERLAP_FRACTION,
            n_segments=n_segments,
            dwell_s=DWELL_S,
            equivalent_noise_bandwidth_hz=equivalent_noise_bandwidth_hz(
                SURVEY_SAMPLE_RATE_HZ, nperseg
            ),
            quality_passed=bool(quality.get("quality_passed")) and rejection is None,
            rejection_reason=rejection,
            extra={
                "clipping_ratio": quality.get("clipping_ratio"),
                "rms_dbfs": quality.get("rms_dbfs"),
                "peak_dbfs": quality.get("peak_dbfs"),
                "segment_low_hz": tile.segment_low_hz,
                "segment_high_hz": tile.segment_high_hz,
                "gain_backoff_ladder_db": list(GAIN_BACKOFF_LADDER_DB),
                "reference_level_verified": quality.get("reference_level_verified"),
            },
        )
        psd_path = write_tile_psd(
            output_dir / f"tile_{tile.index:03d}.npz",
            TilePsd(
                freq_hz=freq + tile.centre_hz,
                psd_dbfs=to_dbfs(power),
                psd_dbfs_max=to_dbfs(power_max),
                meta=meta,
            ),
        )
    finally:
        # Immediately, in this function, before the next tile. Gate 0.
        _delete_iq(data_path, keep_iq=keep_iq)

    return TileOutcome(
        tile_index=tile.index,
        centre_hz=float(tile.centre_hz),
        sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
        passband_hz=TILE_PASSBAND_HZ,
        gain_db=gain,
        gain_backoff_attempts=backoff_records,
        psd_path=str(psd_path),
        quality_passed=meta.quality_passed,
        rejection_reason=rejection,
        error=None,
        n_segments=n_segments,
        iq_bytes=peak_bytes,
        elapsed_s=time.monotonic() - started,
        psd_format_version=meta.psd_format_version,
    )


def classify_survivors(
    output_root: Path, sweep_id: str
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Split the `.sigmf-data` files still in the survey's raw_iq label into
    *this sweep's own* and *everything else*, for Gate 0's post-sweep scan.

    GUI Stage 5, docs/ARCHITECTURE.md D33. The invariant Gate 0 actually
    guarantees is "this sweep deleted its own IQ", and that is unchanged and
    still fatal to the exit code. A file left behind by an *earlier* sweep --
    one killed between capture and delete, an interrupted session -- says
    nothing about this sweep, and failing a perfect 28-tile run over it both
    misreports the run and trains an operator to ignore exit codes. It is
    reported instead: named in `summary.json`, logged as a warning, and
    offered to the operator by the GUI as delete-or-ignore.

    Pure apart from the directory scan, and it deletes nothing. CLAUDE.md
    rule 10 forbids this tool running a retention pass and that has not
    changed: the sweep tool reports, the operator decides.
    """
    survivors = sorted(
        (output_root / "raw_iq" / SURVEY_LABEL).glob("*.sigmf-data")
    )
    own = [p for p in survivors if sweep_id_from_iq_name(p.name) == sweep_id]
    foreign = [p for p in survivors if p not in own]

    retained: list[dict[str, Any]] = []
    for path in foreign:
        try:
            size = path.stat().st_size
        except OSError:     # pragma: no cover - vanished between glob and stat
            continue
        retained.append({
            "path": str(path),
            "name": path.name,
            "sweep_id": sweep_id_from_iq_name(path.name),
            "size_bytes": size,
        })
    return own, retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="where the per-tile .npz and the manifest go")
    parser.add_argument("--output-root", type=Path,
                        default=Path("ota_dataset").resolve(),
                        help="the OTA capture tool --output-root (IQ lands here, briefly)")
    parser.add_argument("--sweep-id", default=None,
                        help="default: SWEEP<UTC yyyymmddThhmmss>")
    parser.add_argument("--binary", type=Path, default=default_binary_path())
    parser.add_argument("--tiles", default=None,
                        help="comma-separated tile indices; default all")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--keep-iq", action="store_true",
                        help="validation mode: retain Stage 0 tile IQ instead of deleting it")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    sweep_id = args.sweep_id or (
        "SWEEP" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tiles = tile_plan()
    if args.tiles:
        wanted = {int(x) for x in args.tiles.split(",")}
        tiles = [t for t in tiles if t.index in wanted]

    manifest_path = output_dir / "manifest.jsonl"
    started = time.monotonic()
    peak_bytes = 0
    outcomes: list[TileOutcome] = []
    output_root = args.output_root.resolve()

    # M16 task 2: one persistent session for the whole sweep instead of a
    # process relaunch per capture (docs/CAPTURE_INTERFACE.md §14). __exit__
    # always closes it -- stdin EOF, or a kill if that doesn't work -- even
    # if a tile below raises, so a crashed sweep never leaves the SDR
    # session open and locked.
    with open_session(
        binary_path=args.binary,
        technology=SURVEY_LABEL,
        session_id=sweep_id,
        location_id="lab",
        band=SURVEY_BAND,
        antenna=SURVEY_ANTENNA,
        environment=SURVEY_ENVIRONMENT,
        output_root=output_root,
        sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
        bandwidth_hz=TILE_PASSBAND_HZ,
        gain_db=GAIN_CEILING_DB,
        duration_s=DWELL_S,
    ) as capturer, manifest_path.open("w") as manifest:
        for tile in tiles:
            logger.info("tile %d/%d at %.3f MHz",
                        tile.index, len(tiles) - 1, tile.centre_hz / 1e6)
            outcome = sweep_tile(capturer, tile, output_dir, output_root, sweep_id,
                                 keep_iq=args.keep_iq)
            # docs/CAPTURE_INTERFACE.md §8.3/§14: an argument bug (old exit
            # 2) or the persistent session itself having died will hit every
            # remaining tile identically. Sweeping 28 tiles that all fail
            # the same way is the silent failure Gate 0 is written against
            # -- stop on the first one. A quality rejection is not this, and
            # never stops the sweep.
            if outcome.error and (
                "exit 2" in outcome.error
                or "exited unexpectedly" in outcome.error
                or "already exited" in outcome.error
                or "could not start" in outcome.error
            ):
                manifest.write(json.dumps(asdict(outcome)) + "\n")
                logger.error("aborting sweep: %s", outcome.error)
                return 2
            peak_bytes = max(peak_bytes, outcome.iq_bytes)
            outcomes.append(outcome)
            manifest.write(json.dumps(asdict(outcome)) + "\n")
            manifest.flush()

    elapsed = time.monotonic() - started
    rejected = [o for o in outcomes if not o.quality_passed]
    summary = {
        "sweep_id": sweep_id,
        "tile_count": len(outcomes),
        # docs/ARCHITECTURE.md D32. The sweep writes one format for all its
        # tiles; a consumer reads this instead of inferring the format from
        # whether one arbitrary tile happens to have a max-hold array.
        "psd_format_version": PSD_FORMAT_VERSION,
        "wall_clock_s": round(elapsed, 1),
        "peak_iq_bytes": peak_bytes,
        "validation_retention": bool(args.keep_iq),
        "rejected_tiles": [
            {"tile_index": o.tile_index, "centre_hz": o.centre_hz,
             "gain_db": o.gain_db, "reason": o.rejection_reason or o.error}
            for o in rejected
        ],
    }
    own, retained = classify_survivors(output_root, sweep_id)
    summary["retained_iq_from_earlier_sweeps"] = retained
    summary["retained_iq_bytes"] = sum(r["size_bytes"] for r in retained)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    logger.info("sweep %s: %d tiles in %.1f s, peak IQ %.0f MB, %d rejected, "
                "%d IQ files surviving (%d this sweep's own)",
                sweep_id, len(outcomes), elapsed, peak_bytes / 1e6,
                len(rejected), len(own) + len(retained), len(own))
    if retained:
        logger.warning(
            "%d IQ file(s) from earlier sweeps are still in %s (%.0f MB). "
            "This sweep did not leave them and does not delete them; the GUI "
            "offers the operator delete-or-ignore. %s",
            len(retained), output_root / "raw_iq" / SURVEY_LABEL,
            summary["retained_iq_bytes"] / 1e6,
            [r["name"] for r in retained],
        )
    if own and not args.keep_iq:
        logger.error("IQ survived the sweep, which Gate 0 forbids: %s", own)
        return 1
    if own and args.keep_iq:
        logger.info("validation retention: %d IQ file(s) retained from this sweep", len(own))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
