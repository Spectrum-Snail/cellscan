#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capture and independently audit Stage A around the 2122.4 MHz carrier.

The capture is deliberately offset from the RF carrier so the receiver's DC
exclusion cannot hide the centre.  The raw SigMF pair is retained.  The PSD,
floor, threshold, occupancy mask and resulting blocks are recorded in a JSON
evidence file so a Stage C/decoder result cannot be confused with a Stage A
result.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.registry import ota_default_binary_path as default_binary_path
from cellscan.capture.registry import open_capturer
from cellscan.survey.noise_floor import percentile_floor
from cellscan.survey.occupancy import DEFAULT_MARGIN_DB, evaluation_mask, occupancy_mask
from cellscan.survey.psd import DEFAULT_NPERSEG, to_dbfs, welch_psd, welch_psd_from_file

SAMPLE_RATE_HZ = 7.68e6
BANDWIDTH_HZ = 5.0e6
DURATION_S = 3.0
GAIN_DB = 55.0


def _request(root: Path, session_id: str, capture_id: str, tune_hz: float) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=tune_hz,
        bandwidth_hz=BANDWIDTH_HZ,
        sample_rate_hz=SAMPLE_RATE_HZ,
        duration_s=DURATION_S,
        gain_db=GAIN_DB,
        band="B1",
        antenna="unknown",
        environment="indoor",
        session_id=session_id,
        location_id="lab",
        capture_id=capture_id,
        output_root=root,
        technology="wcdma",
    )


def _temporal_evidence(data_path: Path, sample_rate_hz: float, centre_hz: float,
                       target_hz: float, chunks: int = 8) -> list[dict]:
    """Repeat the Stage A chain on short consecutive chunks to measure persistence."""
    n_samples = data_path.stat().st_size // 8
    raw = np.memmap(data_path, dtype=np.float32, mode="r", shape=(n_samples, 2))
    rows = []
    chunk_size = n_samples // chunks
    for index in range(chunks):
        start = index * chunk_size
        end = n_samples if index == chunks - 1 else (index + 1) * chunk_size
        samples = raw[start:end, 0] + 1j * raw[start:end, 1]
        psd = welch_psd(samples, sample_rate_hz, nperseg=DEFAULT_NPERSEG)
        freq_hz = psd.freq_hz + centre_hz
        psd_dbfs = to_dbfs(psd.power_per_bin)
        excluded = evaluation_mask(freq_hz, centre_hz)
        floor = percentile_floor(psd_dbfs, exclude=excluded)
        mask = occupancy_mask(
            freq_hz, psd_dbfs, floor, margin_db=DEFAULT_MARGIN_DB,
            centre_hz=centre_hz, exclude=excluded,
            meta={"controlled_capture": True, "target_hz": target_hz},
        )
        target_index = int(np.argmin(np.abs(freq_hz - target_hz)))
        rows.append({
            "chunk_index": index,
            "start_s": float(start / sample_rate_hz),
            "end_s": float(end / sample_rate_hz),
            "target_dbfs": float(psd_dbfs[target_index]),
            "floor_dbfs": float(floor.as_array(freq_hz.size)[target_index]),
            "threshold_dbfs": float(mask.threshold_dbfs[target_index]),
            "target_excluded": bool(excluded[target_index]),
            "target_occupied": bool(mask.occupied[target_index]),
            "n_blocks": len(mask.blocks),
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=default_binary_path())
    parser.add_argument("--target-hz", type=float, required=True)
    parser.add_argument("--tune-hz", type=float, required=True)
    parser.add_argument("--duration-s", type=float, default=DURATION_S)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    session_id = f"WCDMA_STAGEA_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    capture_id = f"{session_id}_capture"
    request = replace(_request(root, session_id, capture_id, args.tune_hz),
                      duration_s=args.duration_s)

    try:
        try:
            result = open_capturer(
                binary_path=args.binary
            ).capture(request)
            rejection = None
        except CaptureRejected as exc:
            result = exc.result
            rejection = str(exc)
    except (CaptureError, OSError) as exc:
        logging.error("controlled targeted capture failed: %s", exc)
        return 1

    psd = welch_psd_from_file(result.data_path, result.actual_rate_hz)
    freq_hz = psd.freq_hz + result.actual_centre_hz
    psd_dbfs = to_dbfs(psd.power_per_bin)
    excluded = evaluation_mask(freq_hz, result.actual_centre_hz)
    floor = percentile_floor(psd_dbfs, exclude=excluded)
    mask = occupancy_mask(
        freq_hz, psd_dbfs, floor, margin_db=DEFAULT_MARGIN_DB,
        centre_hz=result.actual_centre_hz, exclude=excluded,
        meta={"controlled_capture": True, "target_hz": args.target_hz},
    )
    target_index = int(np.argmin(np.abs(freq_hz - args.target_hz)))
    nearby = np.abs(freq_hz - args.target_hz) <= 2.5e6
    target_psd = psd_dbfs[target_index]
    target_floor = floor.as_array(freq_hz.size)[target_index]
    target_threshold = mask.threshold_dbfs[target_index]
    target_blocks = [asdict(b) for b in mask.blocks if b.low_hz <= args.target_hz <= b.high_hz]
    if target_blocks:
        miss_reason = None
    elif excluded[target_index]:
        miss_reason = "target bin excluded by DC/edge mask"
    elif target_psd <= target_threshold:
        miss_reason = "target bin below local floor-plus-margin threshold"
    elif np.count_nonzero(mask.occupied & nearby) == 0:
        miss_reason = "occupied mask removed the target neighbourhood"
    else:
        miss_reason = "target neighbourhood occupied but segmentation did not produce an overlapping block"

    evidence = {
        "target_hz": args.target_hz,
        "requested_tune_hz": args.tune_hz,
        "actual_tune_hz": result.actual_centre_hz,
        "capture_id": capture_id,
        "data_path": str(result.data_path),
        "meta_path": str(result.meta_path),
        "capture_timing": {
            "requested_dwell_s": result.requested_dwell_s,
            "capture_elapsed_s": result.capture_elapsed_s,
            "requested_sample_count": result.requested_sample_count,
            "returned_sample_count": result.sample_count,
            "timing_valid": result.timing_valid,
        },
        "quality_rejection": rejection,
        "measured_signal": {
            "peak_frequency_hz_in_capture": float(freq_hz[int(np.argmax(psd_dbfs))]),
            "peak_dbfs": float(np.max(psd_dbfs)),
            "target_bin_dbfs": float(target_psd),
            "target_floor_dbfs": float(target_floor),
            "target_peak_over_floor_db": float(target_psd - target_floor),
            "target_threshold_dbfs": float(target_threshold),
            "occupied_bandwidth_hz_above_threshold": float(np.count_nonzero(mask.occupied) * np.median(np.diff(freq_hz))),
            "n_welch_segments": psd.n_segments,
            "temporal_persistence": _temporal_evidence(
                result.data_path, result.actual_rate_hz, result.actual_centre_hz, args.target_hz,
            ),
        },
        "stage_a_evidence": {
            "before_mask": {
                "n_bins": int(freq_hz.size),
                "excluded_bins": int(np.count_nonzero(excluded)),
                "target_excluded": bool(excluded[target_index]),
                "target_dbfs": float(target_psd),
            },
            "after_floor_threshold": {
                "floor_method": floor.method,
                "target_floor_dbfs": float(target_floor),
                "target_threshold_dbfs": float(target_threshold),
                "target_occupied": bool(mask.occupied[target_index]),
                "occupied_bins": int(mask.n_occupied),
            },
            "after_segmentation": {
                "blocks": [asdict(b) for b in mask.blocks],
                "target_overlapping_blocks": target_blocks,
                "miss_reason": miss_reason,
            },
        },
    }
    (root / "stage_a_2122_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
