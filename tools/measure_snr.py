#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Estimate in-channel SNR and ADC utilisation from a SigMF capture.

Two different questions get confused when a capture "looks weak":

  1. SNR -- set by the antenna, the environment, and the receiver's own noise
     figure. Gain does NOT improve it. This is what decides whether srsRAN can
     decode.
  2. ADC utilisation (rms dBFS) -- set by the gain. Raising it only helps if
     quantisation noise is currently above the analogue noise floor.

If SNR is unchanged between two captures at different gains, you are
analogue-noise-limited and more gain buys nothing. If SNR improves with gain,
quantisation was the limit and it was worth raising. Run this on both and
compare -- that is the whole point of the tool.

Usage:
    python3 tools/measure_snr.py <capture.sigmf-meta> --occupied-bw 9e6
    python3 tools/measure_snr.py a.sigmf-meta b.sigmf-meta --occupied-bw 9e6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

NFFT = 4096


def analyse(meta_path: Path, occupied_bw: float, seconds: float) -> dict:
    meta = json.loads(meta_path.read_text())
    g = meta["global"]
    fs = float(g.get("ota:actual_sample_rate_hz", g["core:sample_rate"]))
    data = meta_path.with_suffix(".sigmf-data")
    x = np.fromfile(data, dtype=np.complex64, count=int(seconds * fs))
    if x.size < NFFT * 8:
        raise SystemExit(f"{meta_path.name}: too few samples")

    win = np.hanning(NFFT)
    segs = x.size // NFFT
    acc = np.zeros(NFFT)
    for i in range(segs):
        acc += np.abs(np.fft.fftshift(np.fft.fft(x[i * NFFT:(i + 1) * NFFT] * win))) ** 2
    psd = acc / segs
    freqs = np.fft.fftshift(np.fft.fftfreq(NFFT, 1.0 / fs))

    # In-channel: inside the occupied bandwidth, excluding the DC bins, which
    # carry the direct-conversion spike rather than signal.
    dc_guard = 20e3
    in_band = (np.abs(freqs) < occupied_bw / 2) & (np.abs(freqs) > dc_guard)

    # Noise reference: outside the channel but inside the receiver's useful
    # bandwidth, with a margin for filter roll-off at the edges.
    useful = fs * 0.80078125
    lo, hi = occupied_bw / 2 * 1.10, useful / 2 * 0.95
    noise_band = (np.abs(freqs) > lo) & (np.abs(freqs) < hi)
    if noise_band.sum() < 32:
        raise SystemExit(
            f"{meta_path.name}: no clean guard region between {lo/1e6:.2f} and "
            f"{hi/1e6:.2f} MHz. Capture at a higher rate to leave room for a "
            "noise reference, or pass a smaller --occupied-bw.")

    sig_plus_noise = float(np.mean(psd[in_band]))
    noise = float(np.mean(psd[noise_band]))
    signal = max(sig_plus_noise - noise, 1e-30)
    snr_db = 10 * np.log10(signal / noise)

    rms_dbfs = 20 * np.log10(np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-30)
    peak_dbfs = 20 * np.log10(np.max(np.abs(x)) + 1e-30)

    return {
        "name": meta_path.stem,
        "fs": fs,
        "gain_hint": g.get("ota:reference_level_readback_dbm"),
        "snr_db": snr_db,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "papr_db": peak_dbfs - rms_dbfs,
        "noise_bins": int(noise_band.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", type=Path, nargs="+")
    ap.add_argument("--occupied-bw", type=float, required=True,
                    help="occupied channel bandwidth in Hz (9e6 for 50 PRB, "
                         "13.5e6 for 75 PRB)")
    ap.add_argument("-s", "--seconds", type=float, default=0.5)
    args = ap.parse_args()

    rows = [analyse(m, args.occupied_bw, args.seconds) for m in args.meta]

    print(f"{'capture':<34} {'reflevel':>9} {'rms dBFS':>9} {'peak':>7} "
          f"{'PAPR':>6} {'SNR dB':>7}")
    print("-" * 76)
    for r in rows:
        rl = f"{r['gain_hint']:.0f}" if r["gain_hint"] is not None else "?"
        print(f"{r['name'][:34]:<34} {rl:>9} {r['rms_dbfs']:>9.1f} "
              f"{r['peak_dbfs']:>7.1f} {r['papr_db']:>6.1f} {r['snr_db']:>7.1f}")

    print()
    best = max(rows, key=lambda r: r["snr_db"])
    print(f"Best SNR: {best['snr_db']:.1f} dB ({best['name']})")
    print()
    print("Reading this:")
    print("  SNR > 15 dB   comfortable for LTE. Cell search, MIB, and SIB1 all")
    print("                work well below this; srsRAN manages near 0 dB.")
    print("  SNR 5-15 dB   workable. Expect SIB1 to need a few repetitions.")
    print("  SNR < 5 dB    marginal. Antenna or placement, not gain.")
    print()
    if len(rows) > 1:
        spread = max(r["snr_db"] for r in rows) - min(r["snr_db"] for r in rows)
        print(f"  SNR spread across captures: {spread:.1f} dB")
        if spread < 1.5:
            print("  -> SNR is flat across gains: you are ANALOGUE-NOISE-LIMITED.")
            print("     More gain will not improve decoding. Set the gain to the")
            print("     highest value that does not clip and stop tuning it.")
        else:
            print("  -> SNR moves with gain: quantisation was limiting. Use the")
            print("     highest gain that does not clip.")
    else:
        print("  Pass two captures at different gains to find out whether more")
        print("  gain would help at all.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
