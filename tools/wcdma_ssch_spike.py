#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M12 Stage B spike: which scrambling code group, and where is the frame?

Stage A (`tools/wcdma_spike.py`) answers "is there a UMTS carrier here",
using a synchronisation code that is identical in every cell in the world.
This tool takes the slot boundary and carrier frequency offset Stage A found
and reads the **secondary** SCH: the length-15 sequence of secondary
synchronisation codes that TS 25.213 V19.0.0 §5.2.3.2 Table 4 maps onto one
of 64 scrambling code groups, and whose cyclic shift gives the radio frame
boundary that Stage A could not.

Stage A is re-run here rather than its numbers being passed in by hand,
because Stage B is meaningless on a capture Stage A rejects and because the
CFO and slot offset must come from the same analysis window as the SSC
extraction.

The estimator itself, its non-coherent design, and the argument for the
surrogate construction are all in `cellscan/decoders/wcdma/ssch.py`. The
short version of the part that is easiest to get wrong: the winning
hypothesis is a maximum over 64 code groups x 15 frame shifts, so the
surrogate must be a maximum over the same 960, and it is -- each surrogate is
a whole relabelled Table 4, not a single shuffled sequence.

Usage:
    python tools/wcdma_ssch_spike.py path/to/capture.sigmf-meta
    python tools/wcdma_ssch_spike.py capture.sigmf-meta --frames 20 \
        --save-magnitudes m.npy --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellscan.decoders.wcdma import ssch  # noqa: E402
from cellscan.model.wcdma_constants import (  # noqa: E402
    CHIPS_PER_SLOT,
    SLOTS_PER_FRAME,
    SSC_CODE_GROUPS,
    SSC_LENGTH_CHIPS,
)
from tools.wcdma_spike import (  # noqa: E402
    analyse as stage_a_analyse,
    describe_raster,
    load_samples,
    samples_per_chip,
)


def usable_slots(n_samples: int, slot_offset: int, sps: int) -> int:
    """Whole radio frames of slots that fit after the slot offset.

    Truncated to a multiple of 15 so that per-frame agreement and the
    split-half check both see whole frames, and so the frame shift a half
    reports is directly comparable to the whole.
    """
    window = SSC_LENGTH_CHIPS * sps
    step = CHIPS_PER_SLOT * sps
    fits = (n_samples - slot_offset - window) // step + 1
    return max(0, (fits // SLOTS_PER_FRAME) * SLOTS_PER_FRAME)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta_path", type=Path)
    parser.add_argument(
        "--frames", type=int, default=20,
        help="radio frames (10 ms each) to analyse; default 20 = 300 slots",
    )
    parser.add_argument(
        "--save-magnitudes", type=Path,
        help="write the (n_slots, 16) SSC magnitude matrix as .npy -- this is "
             "the whole input to the estimator and is the right fixture "
             "granularity, raw IQ never being committed",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args(argv)

    samples, fs = load_samples(args.meta_path, args.frames)
    sps = samples_per_chip(fs)
    raster = describe_raster(args.meta_path)

    stage_a, slot_profile = stage_a_analyse(samples, fs)
    arrivals = ssch.psc_arrivals(slot_profile, sps)
    floor = float(np.median(slot_profile))

    # One search per PSC arrival. Cells found at different arrivals are
    # different cells; a group found at two arrivals is the same cell seen
    # through two paths and is reported once.
    per_arrival: list[tuple[int, float, list, object, int]] = []
    magnitudes = None
    seen: set[int] = set()
    for offset in arrivals:
        n_slots = min(
            args.frames * SLOTS_PER_FRAME, usable_slots(samples.size, offset, sps)
        )
        if n_slots < 2 * SLOTS_PER_FRAME:
            continue
        cells, rejected, mag = ssch.detect_cells(
            samples, sps, fs, stage_a.best_cfo_hz, offset, n_slots
        )
        arrival_db = float(20.0 * np.log10(slot_profile[offset] / floor))
        per_arrival.append((offset, arrival_db, cells, rejected, n_slots))
        if magnitudes is None:
            magnitudes = mag
        seen.update(c.code_group for c in cells)

    code_groups = sorted(seen)

    if args.save_magnitudes and magnitudes is not None:
        args.save_magnitudes.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_magnitudes, magnitudes.astype(np.float32))

    if args.json:
        payload = {
            "file": args.meta_path.name,
            "raster": raster,
            "stage_a": {
                "detected": stage_a.detected,
                "peak_to_floor_db": stage_a.peak_to_floor_db,
                "best_cfo_hz": stage_a.best_cfo_hz,
                "measured_period_chips": stage_a.measured_period_chips,
                "psc_specificity_db": stage_a.psc_specificity_db,
                "peak_offset_chips": stage_a.peak_offset_chips,
                "longest_consecutive_slot_run": stage_a.longest_consecutive_slot_run,
            },
            "code_groups": code_groups,
            "arrivals": [
                {
                    "slot_offset_chips": off / sps,
                    "psc_peak_to_floor_db": db,
                    "n_slots": n,
                    "cells": [asdict(c) for c in cells],
                    "first_rejected": asdict(rej) if rej is not None else None,
                }
                for off, db, cells, rej, n in per_arrival
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0 if code_groups else 1

    print(f"file             : {args.meta_path.name}")
    print(f"centre / raster  : {raster}")
    print(
        f"Stage A          : {'DETECTED' if stage_a.detected else 'no detection'}, "
        f"{stage_a.peak_to_floor_db:.2f} dB peak/floor, CFO {stage_a.best_cfo_hz:+.0f} Hz, "
        f"period {stage_a.measured_period_chips}, specificity "
        f"{stage_a.psc_specificity_db:+.2f} dB"
    )
    print(
        f"PSC arrivals     : "
        + ", ".join(
            f"{off / sps:.1f} chips ({db:.2f} dB)" for off, db, _, _, _ in per_arrival
        )
    )
    print()

    for off, db, cells, rejected, n in per_arrival:
        print(
            f"=== arrival at {off / sps:.1f} chips, PSC {db:.2f} dB over the "
            f"slot floor, {n // SLOTS_PER_FRAME} frames"
        )
        for i, c in enumerate(cells, start=1):
            print(
                f"  cell {i}: code group {c.code_group}, frame shift "
                f"{c.frame_shift_slots} slots (analysed slot "
                f"{c.frame_start_slot_index} is spec slot #0)"
            )
            print(
                "      SSC row    : "
                + " ".join(f"{v:2d}" for v in SSC_CODE_GROUPS[c.code_group])
            )
            print(
                f"      score      : {c.best_score:6.3f}   specificity "
                f"{c.specificity_db:+6.2f} dB (gate >= {ssch.GATE_SPECIFICITY_DB})"
            )
            print(
                f"      wrong-per  : {c.wrong_period_margin_db:+6.2f} dB "
                f"(gate >= {ssch.GATE_WRONG_PERIOD_MARGIN_DB});  frames "
                f"{c.frames_agreeing}/{c.n_frames} (gate >= "
                f"{int(np.ceil(c.n_frames * ssch.GATE_FRAME_AGREEMENT_FRACTION))});  "
                f"halves {'AGREE' if c.halves_agree else 'DISAGREE'}"
            )
        if not cells:
            print("  no cell cleared the gate")
        if rejected is not None:
            print(
                f"  stopped at group {rejected.code_group} (score "
                f"{rejected.best_score:.3f}, specificity "
                f"{rejected.specificity_db:+.2f} dB, frames "
                f"{rejected.frames_agreeing}/{rejected.n_frames})"
            )
    print()
    print(f"CODE GROUPS      : {code_groups if code_groups else 'none'}")
    return 0 if code_groups else 1


if __name__ == "__main__":
    sys.exit(main())
