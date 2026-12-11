#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage A — turn survey PSDs into occupancy masks, and measure the detector.

Entirely offline. Reads the `.npz` files `tools/survey_sweep.py` wrote and
never touches the radio, so every number below is reproducible from committed
fixtures with no hardware.

Subcommands:

  mask        build one occupancy mask per tile and write it out
  compare     percentile vs OS-CFAR on the same PSDs: where they disagree
  falsealarm  count detections in a control sweep, at a range of margins
  sensitivity inject a synthetic carrier into a real terminated tile and find
              the in-band SNR at which detection fails
  rediscover  check a list of frequencies against a mask directory
  artefacts   characterise DC/LO leakage, images and clipping spurs

`rediscover` takes the frequencies on the command line. It is a **test
oracle**, run by a human against a list they hold; nothing in
`cellscan/survey/` knows any carrier frequency, and nothing anywhere in Stage
A reads `channel_catalogue_v3.csv` (docs/ROADMAP.md M15 design decision 6).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cellscan.survey.noise_floor import (
    DESIGN_PFA,
    design_margin_db,
    design_pfa_for_margin,
    measure_effective_averages,
    os_cfar_floor,
    percentile_floor,
)
from cellscan.survey.occupancy import (
    DEFAULT_DILATE_HZ,
    DEFAULT_MARGIN_DB,
    count_false_alarms,
    dilate_blocks,
    evaluation_mask,
    image_frequency_hz,
    occupancy_mask,
    write_occupancy_mask,
)
from cellscan.survey.psd import read_tile_psd

logger = logging.getLogger("cellscan.survey.occupancy_tool")

MARGIN_LADDER_DB = (0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0,
                    8.0, 10.0, 12.0, 15.0, 20.0)


def _tiles(psd_dir: Path) -> list[Path]:
    return sorted(psd_dir.glob("tile_*.npz"))


def _floor(psd, freq, centre, method, excluded):
    if method == "percentile":
        return percentile_floor(psd, exclude=excluded)
    if method == "os_cfar":
        return os_cfar_floor(psd, exclude=excluded)
    raise ValueError(f"unknown floor method {method!r}")


def _trace_for(tile, trace: str) -> tuple[np.ndarray, str]:
    """The PSD array `trace` selects, and which trace was actually used.

    D32: `psd_dbfs_max` is `None` on any tile whose sweep predates max-hold
    (`psd_format_version` `"1.0"`). `trace="max"` (the default) falls back to
    the mean trace with a logged warning in that case -- never zero-filled,
    per CLAUDE.md rule 8 -- while an explicit `trace="mean"` always uses the
    mean and never warns, since that is a deliberate choice, not a fallback.
    """
    if trace == "mean":
        return tile.psd_dbfs.astype(np.float64), "mean"
    if trace == "max":
        if tile.psd_dbfs_max is not None:
            return tile.psd_dbfs_max.astype(np.float64), "max"
        logger.warning(
            "tile %d (%s): psd_format_version=%s has no psd_dbfs_max -- "
            "falling back to the mean trace for this tile",
            tile.meta.tile_index, tile.meta.sweep_id, tile.meta.psd_format_version,
        )
        return tile.psd_dbfs.astype(np.float64), "mean"
    raise ValueError(f"unknown trace {trace!r}")


def _mask_for(path: Path, method: str, margin_db: float, *,
              trace: str = "max", dilate_hz: float = 0.0):
    tile = read_tile_psd(path)
    psd, used_trace = _trace_for(tile, trace)
    freq = tile.freq_hz.astype(np.float64)
    centre = float(tile.meta.centre_hz)
    excluded = evaluation_mask(freq, centre)
    floor = _floor(psd, freq, centre, method, excluded)
    mask = occupancy_mask(
        freq, psd, floor,
        margin_db=margin_db, exclude=excluded,
        meta={
            "sweep_id": tile.meta.sweep_id,
            "tile_index": tile.meta.tile_index,
            "centre_hz": centre,
            "gain_db": tile.meta.gain_db,
            "n_segments": tile.meta.n_segments,
            "quality_passed": tile.meta.quality_passed,
            "power_calibrated": False,
            "trace": used_trace,
            "trace_requested": trace,
            "dilate_hz": float(dilate_hz),
        },
    )
    if dilate_hz > 0:
        mask = dataclasses.replace(mask, blocks=tuple(dilate_blocks(mask.blocks, dilate_hz)))
    return tile, mask


# ---------------------------------------------------------------------------


def cmd_mask(args) -> int:
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = _tiles(args.psd_dir)
    if not paths:
        logger.error("no tile_*.npz under %s", args.psd_dir)
        return 1
    blocks_path = out / "blocks.jsonl"
    masks = []
    with blocks_path.open("w") as fh:
        for path in paths:
            tile, mask = _mask_for(path, args.floor, args.margin_db,
                                    trace=args.trace, dilate_hz=args.dilate_hz)
            write_occupancy_mask(out / f"mask_{tile.meta.tile_index:03d}.npz", mask)
            masks.append(mask)
            for block in mask.blocks:
                fh.write(json.dumps(
                    {"tile_index": tile.meta.tile_index,
                     "centre_hz": tile.meta.centre_hz, **asdict(block)}) + "\n")
            logger.info(
                "tile %3d  %9.3f MHz  floor %8.2f dBFS  occ %6.3f %%  blocks %3d",
                tile.meta.tile_index, tile.meta.centre_hz / 1e6,
                mask.floor_dbfs.mean(), 100 * mask.occupied_fraction,
                len(mask.blocks),
            )
    counts = count_false_alarms(masks)
    summary = {
        "psd_dir": str(args.psd_dir),
        "floor_method": args.floor,
        "margin_db": args.margin_db,
        "trace": args.trace,
        "dilate_hz": args.dilate_hz,
        "tiles": counts.tiles,
        "bins_evaluated": counts.bins_evaluated,
        "bins_occupied": counts.detections,
        "blocks": counts.blocks,
        "occupied_fraction": counts.per_bin_rate,
        "power_calibrated": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_compare(args) -> int:
    print(f"{'tile':>4} {'centre MHz':>11} {'pct':>9} {'os med':>9} "
          f"{'d med':>7} {'d min':>7} {'d max':>7} {'occ pct%':>9} {'occ os%':>9}")
    for path in _tiles(args.psd_dir):
        tile = read_tile_psd(path)
        psd, _used_trace = _trace_for(tile, args.trace)
        freq = tile.freq_hz.astype(np.float64)
        centre = float(tile.meta.centre_hz)
        ex = evaluation_mask(freq, centre)
        pf = percentile_floor(psd, exclude=ex)
        of = os_cfar_floor(psd, exclude=ex)
        d = of.floor_dbfs[~ex] - float(pf.floor_dbfs)
        mp = occupancy_mask(freq, psd, pf, margin_db=args.margin_db, exclude=ex)
        mo = occupancy_mask(freq, psd, of, margin_db=args.margin_db, exclude=ex)
        print(f"{tile.meta.tile_index:4d} {centre/1e6:11.3f} "
              f"{float(pf.floor_dbfs):9.2f} {np.median(of.floor_dbfs[~ex]):9.2f} "
              f"{np.median(d):7.2f} {d.min():7.2f} {d.max():7.2f} "
              f"{100*mp.occupied_fraction:9.3f} {100*mo.occupied_fraction:9.3f}")
    return 0


def cmd_falsealarm(args) -> int:
    """Every detection in a control sweep is a false alarm, by construction."""
    paths = _tiles(args.psd_dir)
    if not paths:
        logger.error("no tile_*.npz under %s", args.psd_dir)
        return 1

    n_eff_ratio = measure_effective_averages(200, trials=args.trials) / 200.0
    tiles = [read_tile_psd(p) for p in paths]
    n_eff = n_eff_ratio * float(np.median([t.meta.n_segments for t in tiles]))

    print(f"control sweep: {args.psd_dir}")
    print(f"floor method:  {args.floor}")
    print(f"trace:         {args.trace}")
    print(f"n_eff:         {n_eff:.1f} "
          f"({n_eff_ratio:.4f} x {tiles[0].meta.n_segments} Welch segments, measured)")
    print(f"design pfa:    {DESIGN_PFA:.1e} -> "
          f"{design_margin_db(n_eff, DESIGN_PFA):.3f} dB above a known floor")
    print()
    print(f"{'margin dB':>10} {'detections':>11} {'bins':>10} "
          f"{'measured pfa':>14} {'design pfa':>12} {'ratio':>12} {'blocks':>8}")

    rows = []
    for margin in MARGIN_LADDER_DB:
        masks = []
        for path in paths:
            _, mask = _mask_for(path, args.floor, margin, trace=args.trace)
            masks.append(mask)
        c = count_false_alarms(masks)
        design = design_pfa_for_margin(n_eff, margin)
        ratio = (c.per_bin_rate / design) if design > 0 else float("inf")
        rows.append({"margin_db": margin, "detections": c.detections,
                     "bins_evaluated": c.bins_evaluated,
                     "measured_pfa": c.per_bin_rate, "design_pfa": design,
                     "blocks": c.blocks})
        print(f"{margin:10.1f} {c.detections:11d} {c.bins_evaluated:10d} "
              f"{c.per_bin_rate:14.3e} {design:12.3e} {ratio:12.3e} {c.blocks:8d}")

    if args.json_out:
        args.json_out.write_text(json.dumps(
            {"n_eff": n_eff, "n_eff_ratio": n_eff_ratio,
             "design_pfa": DESIGN_PFA, "floor_method": args.floor,
             "rows": rows}, indent=2) + "\n")
    return 0


def cmd_sensitivity(args) -> int:
    """Inject a flat synthetic carrier into a real terminated tile.

    The injection is done in the PSD domain, which is exact for a flat
    carrier: in-band SNR ``s`` means signal power equal to ``s`` times the
    noise power *in the same bandwidth*, so every bin the carrier covers rises
    by ``10*log10(1 + 10**(s/10))`` dB. It is added to the measured PSD of a
    real terminated tile, so the noise the detector sees is this receiver's
    own, fluctuation and passband shape included -- not a Gaussian model.
    """
    tile = read_tile_psd(args.tile)
    psd = tile.psd_dbfs.astype(np.float64)
    freq = tile.freq_hz.astype(np.float64)
    centre = float(tile.meta.centre_hz)
    ex = evaluation_mask(freq, centre)
    resolution = float(np.median(np.diff(freq)))

    # Injection centres: evenly spread across the evaluated band, skipping the
    # DC exclusion, so the answer is not one lucky frequency.
    usable = freq[~ex]
    offsets = np.linspace(0.15, 0.85, args.sites)
    sites = [float(usable[int(o * (usable.size - 1))]) for o in offsets]

    print(f"tile:        {args.tile}")
    print(f"centre:      {centre/1e6:.3f} MHz   floor method: {args.floor}   "
          f"margin: {args.margin_db:.1f} dB")
    print(f"sites:       {args.sites}   snr step: {args.step:.1f} dB")
    print()
    print(f"{'carrier BW':>12} {'min detected SNR dB':>21} "
          f"{'sites detected':>15}  note")

    for bw_hz in args.bandwidths:
        n_bins = max(1, int(round(bw_hz / resolution)))
        first_all = None
        detail = []
        for snr_db in np.arange(args.low, args.high + 1e-9, args.step):
            lift_db = 10.0 * np.log10(1.0 + 10.0 ** (snr_db / 10.0))
            hits = 0
            for site in sites:
                injected = psd.copy()
                band = np.abs(freq - site) <= bw_hz / 2.0
                injected[band] += lift_db
                floor = _floor(injected, freq, centre, args.floor, ex)
                mask = occupancy_mask(freq, injected, floor,
                                      margin_db=args.margin_db, exclude=ex)
                # Detected if any occupied block overlaps the injected band.
                lo, hi = site - bw_hz / 2.0, site + bw_hz / 2.0
                if any(b.high_hz > lo and b.low_hz < hi for b in mask.blocks):
                    hits += 1
            detail.append((float(snr_db), hits))
            if hits == len(sites) and first_all is None:
                first_all = float(snr_db)
                break
        note = f"{n_bins} bins"
        if first_all is None:
            print(f"{bw_hz/1e6:9.3f} MHz {'NOT DETECTED':>21} "
                  f"{detail[-1][1]:9d}/{len(sites)}  {note}")
        else:
            print(f"{bw_hz/1e6:9.3f} MHz {first_all:21.1f} "
                  f"{len(sites):9d}/{len(sites)}  {note}")
    return 0


def cmd_rediscover(args) -> int:
    """Check that each frequency given falls inside some occupied block.

    The frequencies are supplied by the operator on the command line and are
    never read from a catalogue by any code in `cellscan/`.
    """
    masks = []
    from cellscan.survey.occupancy import read_occupancy_mask
    for path in sorted(args.mask_dir.glob("mask_*.npz")):
        masks.append((path, read_occupancy_mask(path)))
    if not masks:
        logger.error("no mask_*.npz under %s", args.mask_dir)
        return 1

    missed = 0
    print(f"{'frequency MHz':>14}  {'result':<9} {'tile':>5} "
          f"{'block MHz':>25} {'peak MHz':>12} {'peak-floor dB':>14}")
    for hz in args.frequencies:
        found = None
        for path, mask in masks:
            for block in mask.blocks:
                if block.low_hz <= hz <= block.high_hz:
                    if found is None or block.peak_over_floor_db > found[1].peak_over_floor_db:
                        found = (mask, block)
        if found is None:
            missed += 1
            print(f"{hz/1e6:14.3f}  {'MISSED':<9}")
        else:
            mask, block = found
            print(f"{hz/1e6:14.3f}  {'found':<9} "
                  f"{mask.meta.get('tile_index', -1):5d} "
                  f"{block.low_hz/1e6:11.3f}-{block.high_hz/1e6:<13.3f} "
                  f"{block.peak_hz/1e6:12.3f} {block.peak_over_floor_db:14.1f}")
    print()
    print(f"{len(args.frequencies) - missed}/{len(args.frequencies)} rediscovered, "
          f"{missed} missed")
    return 1 if missed else 0


def cmd_artefacts(args) -> int:
    """DC/LO leakage, image products and clipping spurs, from real PSDs."""
    print(f"{'tile':>4} {'centre MHz':>11} {'DC peak dBFS':>13} "
          f"{'DC over floor dB':>17} {'DC -20dB halfwidth Hz':>22} "
          f"{'clip ratio':>11}")
    halfwidths = []
    for path in _tiles(args.psd_dir):
        tile = read_tile_psd(path)
        psd = tile.psd_dbfs.astype(np.float64)
        freq = tile.freq_hz.astype(np.float64)
        centre = float(tile.meta.centre_hz)
        ex = evaluation_mask(freq, centre)
        floor = float(percentile_floor(psd, exclude=ex).floor_dbfs)
        near = np.abs(freq - centre) <= 1e6
        peak_idx = int(np.flatnonzero(near)[np.argmax(psd[near])])
        peak = psd[peak_idx]
        # Skirt: how far out the spur stays within 20 dB of its own peak.
        within = near & (psd > peak - 20.0)
        halfwidth = float(np.max(np.abs(freq[within] - centre)))
        halfwidths.append(halfwidth)
        print(f"{tile.meta.tile_index:4d} {centre/1e6:11.3f} {peak:13.2f} "
              f"{peak - floor:17.1f} {halfwidth:22.0f} "
              f"{str(tile.meta.extra.get('clipping_ratio')):>11}")
    print()
    print(f"DC/LO -20 dB half-width: max {max(halfwidths):.0f} Hz, "
          f"median {np.median(halfwidths):.0f} Hz over {len(halfwidths)} tiles")

    if args.image_of:
        print()
        print("image products: mirror of each named carrier about its tile centre")
        for path in _tiles(args.psd_dir):
            tile = read_tile_psd(path)
            psd = tile.psd_dbfs.astype(np.float64)
            freq = tile.freq_hz.astype(np.float64)
            centre = float(tile.meta.centre_hz)
            ex = evaluation_mask(freq, centre)
            floor = float(percentile_floor(psd, exclude=ex).floor_dbfs)
            for hz in args.image_of:
                if not (freq[0] <= hz <= freq[-1]):
                    continue
                mirror = image_frequency_hz(hz, centre)
                if not (freq[0] <= mirror <= freq[-1]):
                    continue
                i = int(np.argmin(np.abs(freq - hz)))
                j = int(np.argmin(np.abs(freq - mirror)))
                win = 40  # +-75 kHz, wider than any tuning error
                car = psd[max(0, i - win):i + win].max()
                img = psd[max(0, j - win):j + win].max()
                print(f"  tile {tile.meta.tile_index:3d} carrier {hz/1e6:9.3f} MHz "
                      f"{car:7.1f} dBFS -> image {mirror/1e6:9.3f} MHz "
                      f"{img:7.1f} dBFS  (rejection {car - img:5.1f} dB, "
                      f"image over floor {img - floor:5.1f} dB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--psd-dir", type=Path, required=True)
        p.add_argument("--floor", default="percentile",
                       choices=("percentile", "os_cfar"))
        p.add_argument(
            "--trace", default="max", choices=("mean", "max"),
            help="which Welch trace to threshold: 'max' (default) uses each "
            "tile's max-hold trace when the file has one (D32) and falls "
            "back to the mean trace with a logged warning when it does not; "
            "'mean' always uses the mean trace, no fallback warning.",
        )

    m = sub.add_parser("mask")
    add_common(m)
    m.add_argument("--output-dir", type=Path, required=True)
    m.add_argument("--margin-db", type=float, default=DEFAULT_MARGIN_DB)
    m.add_argument(
        "--dilate-hz", type=float, default=DEFAULT_DILATE_HZ,
        help="widen each occupied block by this many Hz on both sides "
        "before it is written to blocks.jsonl for Stage B; default: half "
        "the widest in-scope LTE channel (cellscan/model/lte_constants.py). "
        "0 disables dilation.",
    )
    m.set_defaults(func=cmd_mask)

    c = sub.add_parser("compare")
    add_common(c)
    c.add_argument("--margin-db", type=float, default=DEFAULT_MARGIN_DB)
    c.set_defaults(func=cmd_compare)

    f = sub.add_parser("falsealarm")
    add_common(f)
    f.add_argument("--trials", type=int, default=24)
    f.add_argument("--json-out", type=Path, default=None)
    f.set_defaults(func=cmd_falsealarm)

    s = sub.add_parser("sensitivity")
    s.add_argument("--tile", type=Path, required=True)
    s.add_argument("--floor", default="percentile",
                   choices=("percentile", "os_cfar"))
    s.add_argument("--margin-db", type=float, default=DEFAULT_MARGIN_DB)
    s.add_argument("--bandwidths", type=float, nargs="+",
                   default=[200e3, 4.6848e6, 20e6])
    s.add_argument("--sites", type=int, default=5)
    s.add_argument("--low", type=float, default=-10.0)
    s.add_argument("--high", type=float, default=20.0)
    s.add_argument("--step", type=float, default=0.5)
    s.set_defaults(func=cmd_sensitivity)

    r = sub.add_parser("rediscover")
    r.add_argument("--mask-dir", type=Path, required=True)
    r.add_argument("frequencies", type=float, nargs="+")
    r.set_defaults(func=cmd_rediscover)

    a = sub.add_parser("artefacts")
    add_common(a)
    a.add_argument("--image-of", type=float, nargs="*", default=[])
    a.set_defaults(func=cmd_artefacts)

    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
