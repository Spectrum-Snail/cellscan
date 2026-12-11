#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small A/B retune-integrity diagnostic for the OTA capture path.

The default pair is two known WCDMA carriers 5 MHz apart.  Their occupied
bands land at different baseband offsets after a retune, so a stale A capture
in a B slot remains inside the 10 MHz passband and is directly observable.
The first samples are analysed in sequential windows; the report is evidence,
not a command/read-back success claim.

This intentionally uses one ``--stdin-session`` and does no full sweep.  IQ is
retained under the requested output root for independent re-analysis.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.registry import open_session

logger = logging.getLogger("cellscan.tools.retune_integrity")

SAMPLE_RATE_HZ = 15.36e6
BANDWIDTH_HZ = 10.0e6
GAIN_DB = 55.0
FRESH_BAND_HALF_WIDTH_HZ = 2.2e6
MATCH_MARGIN_DB = 2.0
WINDOW_COUNT = 8


def _psd_summary(samples: np.ndarray, sample_rate_hz: float) -> dict:
    nfft = min(16_384, 2 ** int(np.floor(np.log2(max(256, samples.size)))))
    if samples.size < nfft:
        nfft = samples.size
    window = np.hanning(nfft)
    starts = range(0, samples.size - nfft + 1, max(1, nfft // 2))
    spectra = []
    for start in starts:
        spec = np.fft.fftshift(np.fft.fft(samples[start:start + nfft] * window))
        spectra.append(np.abs(spec) ** 2 / max(1.0, np.sum(window) ** 2))
    if not spectra:
        raise ValueError("capture is shorter than the PSD window")
    power = np.mean(np.asarray(spectra), axis=0)
    offsets = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / sample_rate_hz))
    peak_indices = np.argsort(power)[-8:][::-1]
    floor = float(np.median(power))
    return {
        "nfft": int(nfft),
        "noise_floor_linear": floor,
        "peak_over_floor_db": float(10.0 * np.log10(max(power[peak_indices[0]], 1e-30) / max(floor, 1e-30))),
        "strongest_peaks": [
            {"offset_hz": float(offsets[i]), "power_db": float(10.0 * np.log10(max(power[i], 1e-30)))}
            for i in peak_indices
        ],
    }


def _window_observations(samples: np.ndarray, sample_rate_hz: float, requested_hz: float,
                         other_hz: float, marker_hz: float | None = None) -> list[dict]:
    windows = np.array_split(samples, WINDOW_COUNT)
    rows = []
    expected = 0.0
    stale_offset = other_hz - requested_hz
    for index, window in enumerate(windows):
        summary = _psd_summary(window, sample_rate_hz)
        # WCDMA is wideband; compare integrated power in the expected fresh
        # band with the translated band where the other tune would appear.
        nfft = summary["nfft"]
        win = np.hanning(nfft)
        spectrum = np.abs(np.fft.fftshift(np.fft.fft(window[:nfft] * win))) ** 2
        local_offsets = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / sample_rate_hz))
        fresh_band = np.abs(local_offsets - expected) <= FRESH_BAND_HALF_WIDTH_HZ
        stale_band = np.abs(local_offsets - stale_offset) <= FRESH_BAND_HALF_WIDTH_HZ
        fresh_db = float(10.0 * np.log10(max(np.mean(spectrum[fresh_band]), 1e-30)))
        stale_db = float(10.0 * np.log10(max(np.mean(spectrum[stale_band]), 1e-30)))
        if marker_hz is None and fresh_db >= stale_db + MATCH_MARGIN_DB:
            match = "fresh_requested_frequency"
        elif marker_hz is None and stale_db >= fresh_db + MATCH_MARGIN_DB:
            # The other carrier is physically inside this wide capture.  This
            # is not stale data: a stale sample buffer would leave the old
            # marker at offset 0, not translate it by other_hz-requested_hz.
            match = "other_carrier_in_fresh_capture"
        elif marker_hz is None:
            match = "ambiguous_or_no_signal"
        else:
            marker_offset = marker_hz - requested_hz
            marker_band = np.abs(local_offsets - marker_offset) <= FRESH_BAND_HALF_WIDTH_HZ
            stale_stream_band = np.abs(local_offsets) <= FRESH_BAND_HALF_WIDTH_HZ
            marker_power_db = float(10.0 * np.log10(max(np.mean(spectrum[marker_band]), 1e-30)))
            stale_stream_power_db = float(10.0 * np.log10(max(np.mean(spectrum[stale_stream_band]), 1e-30)))
            if abs(requested_hz - marker_hz) <= 1.0:
                match = "marker_at_tuned_centre"
            elif marker_power_db >= stale_stream_power_db + MATCH_MARGIN_DB:
                match = "fresh_marker_translated"
            elif stale_stream_power_db >= marker_power_db + MATCH_MARGIN_DB:
                match = "stale_previous_tune_at_zero"
            else:
                match = "ambiguous_or_no_signal"
        row = {
            "window_index": index,
            "window_start_s": float(index * samples.size / WINDOW_COUNT / sample_rate_hz),
            "window_end_s": float((index + 1) * samples.size / WINDOW_COUNT / sample_rate_hz),
            "expected_fresh_band_centre_offset_hz": expected,
            "expected_stale_band_centre_offset_hz": stale_offset,
            "fresh_band_power_db": fresh_db,
            "stale_band_power_db": stale_db,
            "match": match,
            "psd": summary,
        }
        if marker_hz is not None:
            row.update({
                "marker_offset_hz": float(marker_offset),
                "marker_band_power_db": marker_power_db,
                "stale_stream_zero_band_power_db": stale_stream_power_db,
            })
        rows.append(row)
    return rows


def _request(output_root: Path, session_id: str, capture_id: str, frequency_hz: float,
             sample_rate_hz: float, bandwidth_hz: float, technology: str, band: str) -> CaptureRequest:
    return CaptureRequest(
        centre_freq_hz=frequency_hz,
        bandwidth_hz=bandwidth_hz,
        sample_rate_hz=sample_rate_hz,
        duration_s=0.25,
        gain_db=GAIN_DB,
        band=band,
        antenna="unknown",
        environment="indoor",
        session_id=session_id,
        location_id="lab",
        capture_id=capture_id,
        output_root=output_root,
        technology=technology,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-a", type=float, required=True)
    parser.add_argument("--frequency-b", type=float, required=True)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--sample-rate", type=float, default=SAMPLE_RATE_HZ)
    parser.add_argument("--bandwidth", type=float, default=BANDWIDTH_HZ)
    parser.add_argument("--technology", default="wcdma")
    parser.add_argument("--band", default="B1")
    parser.add_argument("--marker-frequency", type=float, default=None,
                        help="fixed RF marker used to distinguish translated fresh data from stale offset-zero data")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.cycles < 1:
        parser.error("--cycles must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    session_id = f"RETUNE_AB_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    sequence = [("A", args.frequency_a), ("B", args.frequency_b)] * args.cycles
    records: list[dict] = []

    try:
        with open_session(
            binary_path=args.binary,
            technology=args.technology,
            session_id=session_id,
            location_id="lab",
            band=args.band,
            antenna="unknown",
            environment="indoor",
            output_root=output_root,
            sample_rate_hz=args.sample_rate,
            bandwidth_hz=args.bandwidth,
            gain_db=GAIN_DB,
            duration_s=0.25,
        ) as capturer:
            for index, (label, frequency_hz) in enumerate(sequence):
                other_hz = args.frequency_b if label == "A" else args.frequency_a
                capture_id = f"{session_id}_{label}_{index:02d}"
                started = time.monotonic()
                try:
                    result = capturer.capture(_request(
                        output_root, session_id, capture_id, frequency_hz,
                        args.sample_rate, args.bandwidth, args.technology, args.band))
                    rejected = None
                except CaptureRejected as exc:
                    result = exc.result
                    rejected = str(exc)
                samples = np.fromfile(result.data_path, dtype=np.complex64)
                records.append({
                    "sequence_index": index,
                    "label": label,
                    "requested_centre_hz": frequency_hz,
                    "actual_centre_hz": result.actual_centre_hz,
                    "capture_id": capture_id,
                    "elapsed_wall_after_wrapper_s": time.monotonic() - started,
                    "requested_dwell_s": result.requested_dwell_s,
                    "capture_elapsed_s": result.capture_elapsed_s,
                    "requested_sample_count": result.requested_sample_count,
                    "returned_sample_count": result.sample_count,
                    "stream_operations": list(result.stream_operations),
                    "quality_passed": result.quality_passed,
                    "rejection": rejected,
                    "windows": _window_observations(
                        samples, result.actual_rate_hz, frequency_hz, other_hz, args.marker_frequency),
                })
                logger.info("%s %.3f MHz: %s", label, frequency_hz / 1e6,
                            records[-1]["windows"][0]["match"])
    except (CaptureError, OSError, ValueError) as exc:
        logger.error("retune diagnostic failed: %s", exc)
        return 1

    report = {
        "session_id": session_id,
        "frequency_a_hz": args.frequency_a,
        "frequency_b_hz": args.frequency_b,
        "sample_rate_hz": args.sample_rate,
        "bandwidth_hz": args.bandwidth,
        "cycles": args.cycles,
        "first_samples_explicitly_windowed": True,
        "captures": records,
    }
    if args.marker_frequency is not None:
        report["gate"] = {
            "mode": "fixed_marker",
            "marker_frequency_hz": args.marker_frequency,
            "pass": all(
                r["quality_passed"] and
                r["requested_sample_count"] == r["returned_sample_count"] and
                r["capture_elapsed_s"] is not None and
                all(w["match"] in {"marker_at_tuned_centre", "fresh_marker_translated"}
                    for w in r["windows"])
                for r in records
            ),
            "criterion": (
                "marker at offset 0 when tuned to 810 MHz; marker translated to "
                "the requested offset after retune, never stale at offset 0"
            ),
        }
    (output_root / "retune_integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if len(records) == len(sequence) and report.get("gate", {}).get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
