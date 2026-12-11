#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage D driver: end-to-end MIB decode from a live capture, offline.

Reads a retained `.sigmf-meta`, re-derives the whole M12 chain on its IQ
(Stage A's CFO and PSC arrivals, Stage B's code group and frame boundary,
Stage C's primary scrambling code and sub-chip phase), extracts P-CCPCH soft
bits with M13 Stage C, and pushes every TTI of both TTI pairings through
M13 Stage A's Viterbi decoder and Stage B's ASN.1. **The CRC-16 is the only
adjudicator.**

Nothing here is on the runtime path: no plugin, no CLI, no store are touched
(that is Stage F). This tool exists because 2.1 GB of IQ cannot live in
`pytest`, and because the enumeration it does -- one Stage C sweep per
distinct frame boundary, then every scrambling code found at that boundary
separately -- is the enumeration `docs/WCDMA_DECODER.md` §5.5's
argmax-over-two-cells hazard demands. Two cells sharing a BCH observation
window are both reported; neither is dropped for being second.

No capture is written, moved or deleted.

Usage:
    python tools/wcdma_stage_d.py ota_dataset/raw_iq/wcdma/*.sigmf-meta \\
        --frames 20 --json out.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellscan.decoders.wcdma import bch_system_info, cpich, pccpch, ssch
from cellscan.decoders.wcdma.scrambling import group_of_code
from cellscan.model.wcdma_constants import CHIPS_PER_SLOT, SLOTS_PER_FRAME
from tools.wcdma_spike import analyse as stage_a_analyse
from tools.wcdma_spike import load_samples, samples_per_chip
from tools.wcdma_ssch_spike import usable_slots

logger = logging.getLogger("wcdma_stage_d")


@dataclass
class Boundary:
    """One distinct 10 ms frame boundary, and every cell sitting on it."""

    offset: int
    frame_start: int
    source: str
    stage_b_groups: tuple[int, ...]
    cells: list  # CpichCell
    sample_phase: int


def find_boundaries(samples, sps, fs, cfo_hz, slot_profile, n_frames) -> list[Boundary]:
    """`plugin._find_cells`, with the frame boundary and sample phase kept.

    Stage C's §9.8 note -- "the frame boundary and sub-chip sample phase
    Stage C needs are computed by `plugin.py::_find_cells` and then
    discarded. That seam has to be widened" -- is what this function is.
    The enumeration is deliberately identical to the plugin's so that the
    cells Stage D decodes are the cells the production path finds; only the
    two discarded values are carried out.
    """
    arrivals = ssch.psc_arrivals(slot_profile, sps)

    boundaries: dict[tuple[int, int], list] = {}
    for offset in arrivals:
        n_slots = min(n_frames * SLOTS_PER_FRAME, usable_slots(samples.size, offset, sps))
        if n_slots < 2 * SLOTS_PER_FRAME:
            continue
        ssch_cells, _, _ = ssch.detect_cells(samples, sps, fs, cfo_hz, offset, n_slots)
        for cell in ssch_cells:
            frame_start = offset + cell.frame_start_slot_index * CHIPS_PER_SLOT * sps
            boundaries.setdefault((offset, int(frame_start)), []).append(cell)

    recovered: set[int] = set()
    for offset in arrivals:
        if any(o == offset for o, _ in boundaries):
            continue
        try:
            phase, _, _ = cpich.search_frame_phase(samples, sps, fs, cfo_hz, offset, n_frames)
        except ValueError:
            continue
        frame_start = offset + phase * CHIPS_PER_SLOT * sps
        boundaries.setdefault((offset, int(frame_start)), [])
        recovered.add(int(frame_start))

    out: list[Boundary] = []
    for (offset, frame_start), ssch_cells in sorted(boundaries.items()):
        groups = tuple(sorted({c.code_group for c in ssch_cells}))
        result, _powers = cpich.analyse(
            samples, sps, fs, cfo_hz, frame_start, n_frames, stage_b_code_groups=groups
        )
        out.append(
            Boundary(
                offset=int(offset),
                frame_start=int(frame_start),
                source="stage_c_recovered" if frame_start in recovered else "stage_b",
                stage_b_groups=groups,
                cells=list(result.cells),
                sample_phase=int(result.sample_phase),
            )
        )
    return out


def force_control_codes(samples, sps, fs, cfo_hz, frame_start, n_frames, n_codes):
    """The strongest `n_codes` scrambling codes on a capture with no cell.

    A negative control has nothing to detect, so Gate C's cell list is empty
    and there is nothing to hand Stage C. M13 Stage C's answer (§9.5) was to
    *force* the strongest codes through the identical path and show they are
    noise; Stage D forces the same ones and shows they never clear a CRC.
    Forcing the strongest is the least favourable choice for the null and
    therefore the right one.
    """
    result, powers = cpich.analyse(samples, sps, fs, cfo_hz, frame_start, n_frames)
    order = [int(i) for i in np.argsort(powers)[::-1][:n_codes]]
    return order, int(result.sample_phase), float(np.median(powers))


def run_capture(
    meta_path: Path,
    n_frames: int,
    control: bool,
    n_control_codes: int,
    extract_frames: int | None = None,
) -> dict:
    started = time.monotonic()
    # One frame of headroom past the analysis window: the frame boundary
    # Stage B finds is up to a whole radio frame into the capture, and Stage C
    # then wants `n_frames` full frames *from that boundary*. Loading exactly
    # `n_frames` leaves it short by however far in the boundary sits.
    #
    # `extract_frames` decouples the *extraction* window from the *detection*
    # window. Detection stays at the plugin's fixed 20 frames so the cells
    # found are the cells the production path finds; extraction may run much
    # longer, which is what gives the negative controls enough trials for
    # "zero CRC passes" to mean more than "we did not look very hard"
    # (docs/WCDMA_DECODER.md §10). The 10 ms frame grid is deterministic once
    # the boundary is known, so extending forward needs no re-detection.
    n_extract = max(n_frames, extract_frames or n_frames)
    samples, fs = load_samples(meta_path, n_extract + 1)
    sps = samples_per_chip(fs)
    frame_samples = SLOTS_PER_FRAME * CHIPS_PER_SLOT * sps
    detect = samples[: (n_frames + 1) * frame_samples]
    stage_a, slot_profile = stage_a_analyse(detect, fs)
    cfo_hz = stage_a.best_cfo_hz

    record: dict = {
        "capture": meta_path.stem,
        "control": control,
        "n_frames": n_frames,
        "n_extract_frames": n_extract,
        "sample_rate_hz": fs,
        "cfo_hz": cfo_hz,
        "sightings": [],
    }

    boundaries = find_boundaries(detect, sps, fs, cfo_hz, slot_profile, n_frames)
    record["n_boundaries"] = len(boundaries)

    for boundary in boundaries:
        if control:
            codes, phase, _median = force_control_codes(
                detect, sps, fs, cfo_hz, boundary.frame_start, n_frames, n_control_codes
            )
            entries = [(code, None, phase, True) for code in codes]
        else:
            entries = [
                (c.primary_scrambling_code, c.margin_db, boundary.sample_phase, False)
                for c in boundary.cells
            ]

        for code, margin_db, phase, forced in entries:
            try:
                usable = (samples.size - boundary.frame_start) // frame_samples
                result = pccpch.extract(
                    samples, sps, fs, cfo_hz, boundary.frame_start,
                    min(n_extract, usable), code, sample_phase=phase,
                )
            except ValueError as exc:
                logger.warning("%s psc %d: %s", meta_path.stem, code, exc)
                continue

            report = bch_system_info.sweep(result.tti)
            alt_report = (
                bch_system_info.sweep(result.tti_alternate)
                if result.tti_alternate is not None
                else None
            )
            record["sightings"].append(
                _sighting_record(boundary, code, margin_db, phase, forced, result, report, alt_report)
            )

    record["elapsed_s"] = round(time.monotonic() - started, 1)
    return record


def _sighting_record(boundary, code, margin_db, phase, forced, result, report, alt_report) -> dict:
    passes = [
        {
            "tti_hypothesis": a.tti_hypothesis,
            "tti_index": a.tti_index,
            "sfn_prime": a.sfn_prime,
            "payload_branch": a.payload_branch,
            "plmn": bch_system_info.plmn_string(a.plmn),
            "asn1_error": a.asn1_error,
            "transport_block_hex": bch_system_info.transport_block_to_bytes(
                a.transport_block
            ).hex(),
        }
        for a in report.passes
    ]
    entry = {
        "psc": int(code),
        "group": group_of_code(int(code)),
        "psc_margin_db": None if margin_db is None else round(margin_db, 2),
        "forced": forced,
        "frame_start": boundary.frame_start,
        "boundary_offset": boundary.offset,
        "frame_start_source": boundary.source,
        "stage_b_groups": list(boundary.stage_b_groups),
        "sample_phase": phase,
        "sttd": result.sttd.sttd,
        "sttd_applied": result.sttd_applied,
        "a2_ratio_db": round(result.sttd.antenna2_ratio_db, 2)
        if np.isfinite(result.sttd.antenna2_ratio_db) else None,
        "mod_index": round(result.modulation_index, 4),
        "est_eb_n0_db": _round_or_none(
            bch_system_info.estimated_eb_n0_db(result.frames_soft)
        ),
        "n_attempts": report.n_attempts,
        "n_crc_pass": report.n_crc_pass,
        "n_mib": report.n_mib,
        "expected_chance_passes": round(report.expected_chance_passes, 5),
        "tti_hypothesis_selected": report.tti_hypothesis_consensus(),
        "plmn_consensus": bch_system_info.plmn_string(report.plmn_consensus()),
        "plmns_seen": sorted(
            {bch_system_info.plmn_string(a.plmn) for a in report.mibs if a.plmn}
        ),
        "passes": passes,
    }
    if alt_report is not None:
        # Stage C abstained on the STTD hypothesis, so both were extracted.
        entry["alternate_sttd_hypothesis"] = {
            "n_attempts": alt_report.n_attempts,
            "n_crc_pass": alt_report.n_crc_pass,
            "n_mib": alt_report.n_mib,
            "plmn_consensus": bch_system_info.plmn_string(alt_report.plmn_consensus()),
        }
    return entry


def _round_or_none(value: float) -> float | None:
    return None if not np.isfinite(value) else round(float(value), 2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", nargs="+", type=Path)
    parser.add_argument("--frames", type=int, default=20,
                        help="analysis window in 10 ms radio frames (plugin uses 20)")
    parser.add_argument("--extract-frames", type=int, default=None,
                        help="P-CCPCH extraction window, if longer than --frames. "
                             "Detection still runs on --frames only.")
    parser.add_argument("--control-codes", type=int, default=3,
                        help="scrambling codes forced through a negative control")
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
            # M12 §4.8 deleted some captures' IQ while keeping their metadata.
            # Skipping loudly beats a FileNotFoundError halfway through a
            # 20-minute sweep, and beats silently pretending the capture ran.
            logger.warning("%s: no .sigmf-data on disk, skipping", meta.stem)
            continue
        control = "negctrl" in meta.stem
        logger.info("=== %s (%s) ===", meta.stem, "control" if control else "live")
        record = run_capture(
            meta, args.frames, control, args.control_codes, args.extract_frames
        )
        records.append(record)
        for s in record["sightings"]:
            logger.info(
                "  psc %3d  MI %.3f  Eb/N0 %s dB  %d/%d CRC  %d MIB  PLMN %s",
                s["psc"], s["mod_index"], s["est_eb_n0_db"],
                s["n_crc_pass"], s["n_attempts"], s["n_mib"], s["plmn_consensus"],
            )

    if args.json:
        args.json.write_text(json.dumps(records, indent=1) + "\n")
        logger.info("wrote %s", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
