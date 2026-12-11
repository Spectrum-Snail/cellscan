#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage E driver: SIB scheduling, reassembly, LAC and Cell Identity.

Stage D (`tools/wcdma_stage_d.py`) decodes a MIB from 20 radio frames. Stage E
needs far more than 20 frames -- SIB1 repeats every 64 frames, so one
occurrence of it spans 640 ms -- and Stage D found that the frame boundary
walks at 0.54 ppm, which destroys a window that long
(`docs/WCDMA_DECODER.md` §10.6). So this driver differs from Stage D's in
exactly two places:

* **Detection still runs on the plugin's fixed 20 frames**, and the
  enumeration of boundaries and cells is Stage D's `find_boundaries`
  unchanged, so the cells decoded here are the cells the production path
  finds. Nothing is hand-picked.
* **Extraction runs over the whole capture with timing tracking**
  (`cellscan/decoders/wcdma/timing.py`): the frame boundary is measured at
  anchors across the capture, a line is fitted, and each radio frame is
  taken from its own corrected start. The untracked pass rate over the same
  window is measured alongside, because "the tracking was necessary" is a
  claim that should carry its own evidence.

Nothing here is on the runtime path: no plugin, no CLI, no store (Stage F).
No capture is written, moved or deleted.

Usage:
    python tools/wcdma_stage_e.py ota_dataset/raw_iq/wcdma/*.sigmf-meta \\
        --json out.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellscan.decoders.wcdma import pccpch, sib_collect, timing
from cellscan.decoders.wcdma.scrambling import group_of_code
from cellscan.model.wcdma_constants import CHIPS_PER_SLOT, SLOTS_PER_FRAME
from tools.wcdma_spike import analyse as stage_a_analyse
from tools.wcdma_spike import load_samples, samples_per_chip
from tools.wcdma_stage_d import find_boundaries, force_control_codes

logger = logging.getLogger("wcdma_stage_e")

DETECT_FRAMES = 20
"""`plugin.ANALYSIS_FRAMES`, unchanged -- see the module docstring."""


def _crc_passes(decodes: list[sib_collect.TtiDecode]) -> int:
    return sum(1 for d in decodes if d.crc_ok)


def _choose_hypothesis(frames_soft: np.ndarray) -> tuple[int | None, dict[int, list]]:
    """The TTI pairing the CRC selects, exactly as Stage D adjudicates it.

    Both pairings are decoded and the one with CRC passes wins; if both have
    passes, or neither does, this returns ``None`` and the caller records a
    null result. There is no scoring and no tie-break.
    """
    by_hypothesis = {h: sib_collect.tti_decodes(frames_soft, h) for h in (0, 1)}
    passing = {h: _crc_passes(d) for h, d in by_hypothesis.items()}
    winners = [h for h, n in passing.items() if n > 0]
    if len(winners) != 1:
        return None, by_hypothesis
    return winners[0], by_hypothesis


def _schedule_record(schedule) -> dict:
    return {
        "tag": schedule.scheduling_tag,
        "sib_type": schedule.sib_type,
        "value_tag": schedule.value_tag,
        "seg_count": schedule.seg_count,
        "sib_rep": schedule.sib_rep,
        "sib_pos": schedule.sib_pos,
        "positions": list(schedule.positions),
    }


def _occurrence_record(occurrence) -> dict:
    return {
        "cycle": occurrence.cycle,
        "expected_sfns": list(occurrence.expected_sfns),
        "found_sfns": list(occurrence.found_sfns),
        "missing_sfns": list(occurrence.missing_sfns),
        "complete": occurrence.complete,
        "error": occurrence.error,
        # The reassembled bits, committed so the ASN.1 half of the live claim
        # can be re-checked by `pytest` on a machine with no radio -- the same
        # arrangement Stage D made for its transport blocks.
        "payload_hex": None if occurrence.payload is None else occurrence.payload.hex(),
    }


def run_cell(
    samples: np.ndarray,
    sps: int,
    fs: float,
    cfo_hz: float,
    frame_start: int,
    sample_phase: int,
    code: int,
    n_frames: int,
) -> dict:
    """One cell, tracked across the whole capture, to a full identity set."""
    track = timing.estimate_frame_timing(
        samples, sps, fs, cfo_hz, frame_start, n_frames, code
    )
    starts = timing.frame_starts(track, n_frames)
    # The last frame's start has drifted; make sure it still fits.
    frame_samples = SLOTS_PER_FRAME * CHIPS_PER_SLOT * sps
    usable = int(np.searchsorted(starts + frame_samples + sps, samples.size))
    starts = starts[:usable]

    chips = timing.to_chips_tracked(samples, sps, fs, cfo_hz, starts, sample_phase)
    tracked = pccpch.extract_from_chips(chips, len(starts), code, sample_phase=sample_phase)

    nominal = np.arange(len(starts)) * frame_samples + frame_start
    untracked_chips = timing.to_chips_tracked(
        samples, sps, fs, cfo_hz, nominal, sample_phase
    )
    untracked = pccpch.extract_from_chips(
        untracked_chips, len(starts), code, sample_phase=sample_phase
    )

    hypothesis, by_hypothesis = _choose_hypothesis(tracked.frames_soft)
    _untracked_h, untracked_decodes = _choose_hypothesis(untracked.frames_soft)

    record: dict = {
        "psc": int(code),
        "group": group_of_code(int(code)),
        "frame_start": int(frame_start),
        "sample_phase": int(sample_phase),
        "n_frames_tracked": int(len(starts)),
        "timing": {
            "drift_samples_per_frame": round(track.drift_samples_per_frame, 5),
            "ppm": round(track.ppm, 4),
            "residual_rms_samples": round(track.residual_rms_samples, 3),
            "fit_ok": track.fit_ok,
            "n_anchors": len(track.anchor_frames),
            "anchor_offsets": list(track.anchor_offsets),
            "worst_anchor_margin_db": (
                round(min(track.anchor_margins_db), 2) if track.anchor_margins_db else None
            ),
        },
        "mod_index_tracked": round(tracked.modulation_index, 4),
        "mod_index_untracked": round(untracked.modulation_index, 4),
        "crc_pass_tracked": {h: _crc_passes(d) for h, d in by_hypothesis.items()},
        "crc_pass_untracked": {h: _crc_passes(d) for h, d in untracked_decodes.items()},
        "n_tti": {h: len(d) for h, d in by_hypothesis.items()},
        "tti_hypothesis": hypothesis,
    }

    if hypothesis is None:
        record["identity"] = None
        record["note"] = "CRC selected no TTI pairing over the tracked window"
        return record

    decodes = by_hypothesis[hypothesis]
    alignment = sib_collect.sfn_alignment(decodes)
    identity = sib_collect.identity_from_decodes(decodes)

    record["sfn"] = (
        None
        if alignment is None
        else {
            "sfn_at_tti_zero": alignment.sfn_at_tti_zero,
            "n_agree": alignment.n_agree,
            "n_disagree": alignment.n_disagree,
            "wrapped": alignment.wrapped,
        }
    )
    record["n_mib"] = sum(1 for d in decodes if d.mib is not None)
    record["mib_value_tags"] = sorted(
        {d.mib["mib-ValueTag"] for d in decodes if d.mib is not None}
    )
    record["schedules"] = [_schedule_record(s) for s in identity.schedules]
    record["sib1_occurrences"] = [_occurrence_record(o) for o in identity.sib1]
    record["sib3_occurrences"] = [_occurrence_record(o) for o in identity.sib3]
    record["off_schedule_segments"] = (
        {}
        if alignment is None
        else sib_collect.off_schedule_segments(decodes, alignment, identity.schedules)
    )
    record["identity"] = {
        "plmn": None if identity.plmn is None else "".join(identity.plmn),
        "lac": identity.lac,
        "cell_identity": identity.cell_identity,
        "cn_domain": {
            key: vars(value) for key, value in identity.cn_domain.items()
        },
        "complete": identity.complete,
        "notes": identity.notes,
    }
    return record


def run_capture(meta_path: Path, max_frames: int | None, n_control_codes: int = 0) -> dict:
    started = time.monotonic()
    samples, fs = load_samples(meta_path, max_frames or 10_000)
    sps = samples_per_chip(fs)
    frame_samples = SLOTS_PER_FRAME * CHIPS_PER_SLOT * sps
    n_frames_total = int(samples.size // frame_samples)

    detect = samples[: (DETECT_FRAMES + 1) * frame_samples]
    stage_a, slot_profile = stage_a_analyse(detect, fs)
    cfo_hz = stage_a.best_cfo_hz

    record: dict = {
        "capture": meta_path.stem,
        "sample_rate_hz": fs,
        "cfo_hz": cfo_hz,
        "n_frames_available": n_frames_total,
        "detect_frames": DETECT_FRAMES,
        "cells": [],
    }

    boundaries = find_boundaries(detect, sps, fs, cfo_hz, slot_profile, DETECT_FRAMES)
    record["n_boundaries"] = len(boundaries)

    for boundary in boundaries:
        if n_control_codes:
            # A capture with no cell has an empty cell list, so Gate C's
            # enumeration hands Stage E nothing and "no identity" would mean
            # only "we did not look". Stage C §9.5 and Stage D §10.4 answered
            # that by *forcing* the strongest scrambling codes through the
            # identical path; Stage E forces the same ones, timing tracking
            # and all, and reports what the whole chain does with noise.
            codes, phase, _median = force_control_codes(
                detect, sps, fs, cfo_hz, boundary.frame_start,
                DETECT_FRAMES, n_control_codes,
            )
            entries = [(code, None, phase, True) for code in codes]
        else:
            entries = [
                (c.primary_scrambling_code, c.margin_db, boundary.sample_phase, False)
                for c in boundary.cells
            ]

        for code, margin_db, phase, forced in entries:
            available = (samples.size - boundary.frame_start) // frame_samples - 1
            try:
                entry = run_cell(
                    samples, sps, fs, cfo_hz,
                    boundary.frame_start, phase, code, int(available),
                )
            except ValueError as exc:
                logger.warning("%s psc %d: %s", meta_path.stem, code, exc)
                continue
            entry["psc_margin_db"] = None if margin_db is None else round(margin_db, 2)
            entry["forced"] = forced
            entry["frame_start_source"] = boundary.source
            record["cells"].append(entry)

    record["elapsed_s"] = round(time.monotonic() - started, 1)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", nargs="+", type=Path)
    parser.add_argument("--control-codes", type=int, default=0,
                        help="force this many scrambling codes through the whole "
                             "path instead of decoding detected cells; for a "
                             "negative control, which has no cells to detect")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="cap the extraction window, in 10 ms radio frames")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    records = []
    for meta in args.meta:
        if not meta.with_suffix(".sigmf-data").exists():
            logger.warning("%s: no .sigmf-data on disk, skipping", meta.stem)
            continue
        logger.info("=== %s ===", meta.stem)
        record = run_capture(meta, args.max_frames, args.control_codes)
        records.append(record)
        for cell in record["cells"]:
            identity = cell["identity"] or {}
            logger.info(
                "  psc %3d  %.3f ppm  MI %.3f (untracked %.3f)  CRC %s  "
                "PLMN %s  LAC %s  CID %s",
                cell["psc"], cell["timing"]["ppm"], cell["mod_index_tracked"],
                cell["mod_index_untracked"], cell["crc_pass_tracked"],
                identity.get("plmn"), identity.get("lac"),
                identity.get("cell_identity"),
            )

    if args.json:
        args.json.write_text(json.dumps(records, indent=1) + "\n")
        logger.info("wrote %s", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
