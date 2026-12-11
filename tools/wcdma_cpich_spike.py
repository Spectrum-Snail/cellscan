#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M12 Stage C spike: which primary scrambling code is this cell using?

Runs the whole chain on one capture. Stage A (`tools/wcdma_spike.py`) gives
the carrier frequency offset and the PSC arrivals; Stage B
(`tools/wcdma_ssch_spike.py`) gives, for each arrival, the cells present as
(scrambling code group, frame shift); Stage C descrambles CPICH with each of
the 512 primary scrambling codes at that cell's frame boundary and reports
the winner.

The stages are re-run rather than having their answers passed in by hand
because Stage C's frame boundary has to be the one Stage B derived from the
same analysis window, and because a capture Stage A rejects has nothing for
Stage C to find.

The search deliberately covers all 512 codes rather than the 8 Stage B's
group allows. That is 64 times the work for the same answer, and it buys an
independent check: Stage B and Stage C share no sequence family, no physical
channel and no code construction, so a Stage C winner landing inside the
Stage B group is a 1-in-64 coincidence if either is wrong.

Usage:
    python tools/wcdma_cpich_spike.py path/to/capture.sigmf-meta
    python tools/wcdma_cpich_spike.py capture.sigmf-meta --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellscan.decoders.wcdma import cpich, ssch  # noqa: E402
from cellscan.decoders.wcdma.scrambling import codes_in_group  # noqa: E402
from cellscan.model.wcdma_constants import (  # noqa: E402
    CHIPS_PER_FRAME,
    CHIPS_PER_SLOT,
    SLOTS_PER_FRAME,
)
from tools.wcdma_spike import (  # noqa: E402
    analyse as stage_a_analyse,
    describe_raster,
    load_samples,
    samples_per_chip,
)
from tools.wcdma_ssch_spike import usable_slots  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta_path", type=Path)
    parser.add_argument(
        "--frames", type=int, default=20,
        help="radio frames to load; default 20. Stage C sweeps the first "
             f"{cpich.SWEEP_FRAMES} of them and confirms the winner on the rest",
    )
    parser.add_argument(
        "--save-powers", type=Path,
        help="write the 512 CPICH powers of the first cell found as .npy -- "
             "2 KB, the whole input to the Stage C decision, and the right "
             "fixture granularity since raw IQ is never committed",
    )
    parser.add_argument(
        "--force-frame-start", type=int, action="append", metavar="CHIPS",
        help="run the 512-code sweep at this chip offset into the capture "
             "even though Stage B found no cell there. The negative controls "
             "need it: without it Stage C is never actually exercised on "
             "them, and 'Stage B found nothing so Stage C did not run' is a "
             "much weaker statement than 'Stage C swept 512 codes and found "
             "nothing'. Repeatable.",
    )
    parser.add_argument(
        "--search-frame-phase", action="store_true",
        help="where Stage B found no cell at a PSC arrival, recover the frame "
             "boundary from CPICH itself by trying all 15 slot phases. Stage C "
             "is the more sensitive of the two stages, so a carrier too weak "
             "for the secondary SCH can still yield a scrambling code.",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args(argv)

    samples, fs = load_samples(args.meta_path, args.frames)
    sps = samples_per_chip(fs)
    raster = describe_raster(args.meta_path)

    stage_a, slot_profile = stage_a_analyse(samples, fs)
    arrivals = ssch.psc_arrivals(slot_profile, sps)
    floor = float(np.median(slot_profile))

    found: list[dict] = []
    powers_to_save: np.ndarray | None = None

    # One sweep per distinct frame boundary, not one per Stage B cell. Two
    # cells that share a frame boundary -- which is what 2137.400 MHz has --
    # are both visible to a single sweep, and running it twice and checking
    # the same argmax against each group in turn declares the second a
    # mismatch when nothing is wrong. See cellscan/decoders/wcdma/cpich.py.
    boundaries: dict[tuple[int, int], list] = {}
    for offset in arrivals:
        n_slots = min(
            args.frames * SLOTS_PER_FRAME, usable_slots(samples.size, offset, sps)
        )
        if n_slots < 2 * SLOTS_PER_FRAME:
            continue
        cells, _, _ = ssch.detect_cells(
            samples, sps, fs, stage_a.best_cfo_hz, offset, n_slots
        )
        for cell in cells:
            frame_start = offset + cell.frame_start_slot_index * CHIPS_PER_SLOT * sps
            boundaries.setdefault((offset, int(frame_start)), []).append(cell)

    # Fallback: an arrival Stage B could not read still has a frame boundary,
    # and CPICH can find it on its own over the 15 slot phases. Used only
    # where Stage B came back empty, so it never overrides Stage B.
    phase_found: dict[int, int] = {}
    if args.search_frame_phase:
        for offset in arrivals:
            if any(o == offset for o, _ in boundaries):
                continue
            try:
                phase, _, _ = cpich.search_frame_phase(
                    samples, sps, fs, stage_a.best_cfo_hz, offset, args.frames
                )
            except ValueError:
                continue
            frame_start = offset + phase * CHIPS_PER_SLOT * sps
            boundaries.setdefault((offset, int(frame_start)), [])
            phase_found[int(frame_start)] = phase

    for chips_offset in args.force_frame_start or []:
        key = (0, int(chips_offset) * sps)
        boundaries.setdefault(key, [])

    for (offset, frame_start), cells in sorted(boundaries.items()):
        groups = tuple(sorted({c.code_group for c in cells}))
        result, powers = cpich.analyse(
            samples, sps, fs, stage_a.best_cfo_hz, frame_start,
            args.frames, stage_b_code_groups=groups,
        )
        if args.save_powers:
            out = args.save_powers.with_name(
                args.save_powers.name.replace(
                    ".cpichpowers.npy", f".b{len(found)}.cpichpowers.npy"
                )
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, powers.astype(np.float32))
        if powers_to_save is None:
            powers_to_save = powers

        # Re-measure each gated code over as much of the capture as is left
        # after the frame boundary -- a longer average than the sweep, and so
        # a tighter number.
        available = (samples.size - frame_start) // (CHIPS_PER_FRAME * sps)
        confirm_frames = int(min(args.frames, available))
        confirmed = [
            (
                c.primary_scrambling_code,
                cpich.confirm(
                    samples, sps, fs, stage_a.best_cfo_hz, frame_start,
                    confirm_frames, c.primary_scrambling_code, result.sample_phase,
                )[0],
            )
            for c in result.cells
        ]
        arrival_db = (
            float(20.0 * np.log10(slot_profile[offset] / floor)) if offset else 0.0
        )
        found.append(
            {
                "arrival_chips": offset / sps,
                "arrival_psc_db": arrival_db,
                "stage_b_groups": list(groups),
                "stage_b_frame_shifts": sorted({c.frame_shift_slots for c in cells}),
                "frame_start_sample": int(frame_start),
                "forced": not cells,
                "frame_phase_searched": phase_found.get(int(frame_start)),
                "confirm_frames": confirm_frames,
                "confirmed_margins_db": {str(k): v for k, v in confirmed},
                "stage_c": asdict(result),
            }
        )

    codes = sorted(
        {
            cell["primary_scrambling_code"]
            for f in found
            for cell in f["stage_c"]["cells"]
        }
    )

    if args.json:
        print(
            json.dumps(
                {
                    "file": args.meta_path.name,
                    "raster": raster,
                    "best_cfo_hz": stage_a.best_cfo_hz,
                    "scrambling_codes": codes,
                    "cells": found,
                },
                indent=2,
            )
        )
        return 0 if codes else 1

    print(f"file             : {args.meta_path.name}")
    print(f"centre / raster  : {raster}")
    print(
        f"Stage A          : {'DETECTED' if stage_a.detected else 'no detection'}, "
        f"{stage_a.peak_to_floor_db:.2f} dB, CFO {stage_a.best_cfo_hz:+.0f} Hz"
    )
    print()
    for f in found:
        c = f["stage_c"]
        if f["forced"] and f["frame_phase_searched"] is not None:
            print(
                f"=== arrival {f['arrival_chips']:.1f} chips "
                f"({f['arrival_psc_db']:.2f} dB), NO Stage B cell; frame phase "
                f"{f['frame_phase_searched']} recovered from CPICH itself"
            )
        elif f["forced"]:
            print(
                f"=== FORCED frame start at chip "
                f"{f['frame_start_sample'] // sps}, no Stage B cell here"
            )
        else:
            allowed = [codes_in_group(g) for g in f["stage_b_groups"]]
            print(
                f"=== arrival {f['arrival_chips']:.1f} chips "
                f"({f['arrival_psc_db']:.2f} dB), frame shift "
                f"{f['stage_b_frame_shifts']}, Stage B group(s) "
                f"{f['stage_b_groups']} -> codes "
                + ", ".join(f"{a[0]}..{a[-1]}" for a in allowed)
            )
        for cell in c["cells"]:
            conf = f["confirmed_margins_db"][str(cell["primary_scrambling_code"])]
            print(
                f"    scrambling code **{cell['primary_scrambling_code']:3d}**  "
                f"group {cell['code_group']:2d}   "
                f"{cell['margin_db']:+6.2f} dB over the 512-code median "
                f"(gate >= {cpich.GATE_MARGIN_DB}); confirmed {conf:+.2f} dB "
                f"over {f['confirm_frames']} frames"
            )
        if not c["cells"]:
            print("    no scrambling code cleared the gate")
        print(
            f"    stopped at code {c['first_rejected_code']} at "
            f"{c['first_rejected_margin_db']:+.2f} dB"
        )
        print(
            f"    wrong alignment : {c['best_wrong_alignment_margin_db']:+6.2f} dB "
            f"(must be >= {cpich.GATE_WRONG_ALIGNMENT_MARGIN_DB} dB below the claim)"
        )
        if c["stage_b_groups"]:
            print(
                f"    Stage B groups {list(c['stage_b_groups'])} confirmed: "
                f"{c['stage_b_groups_confirmed']}"
                + (
                    f";  beyond Stage B: {list(c['groups_beyond_stage_b'])}"
                    if c["groups_beyond_stage_b"]
                    else ""
                )
            )
        print(
            f"    VERDICT         : "
            f"{'DETECTED' if c['detected'] else 'no detection -- ' + c['reason']}"
        )
    if not found:
        print("no Stage B cell to hand Stage C a frame boundary")
    print()
    print(f"SCRAMBLING CODES : {codes if codes else 'none'}")
    return 0 if codes else 1


if __name__ == "__main__":
    sys.exit(main())
