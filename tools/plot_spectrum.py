#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plot the power spectrum of a SigMF capture for visual comparison against
the vendor's spectrum application (M0_PROCEDURE.md step 4c).

The vertical scale is uncalibrated: the OTA capture tool reflevel = -gain_db mapping
is a convention, not a calibration. Compare SHAPE and FREQUENCY against the vendor's spectrum application
display, never absolute levels.

Usage:
    python3 tools/plot_spectrum.py <capture.sigmf-meta> [-o out.png] [-s SECONDS]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DTYPES = {"cf32_le": np.complex64, "cf64_le": np.complex128}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", type=Path, help="path to the .sigmf-meta file")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="output PNG (default: alongside the capture)")
    ap.add_argument("-s", "--seconds", type=float, default=1.0,
                    help="seconds of capture to analyse (default: 1.0)")
    ap.add_argument("-n", "--nfft", type=int, default=4096, help="FFT size")
    args = ap.parse_args()

    if not args.meta.exists():
        print(f"error: {args.meta} not found", file=sys.stderr)
        return 2

    meta = json.loads(args.meta.read_text())
    g = meta["global"]

    # The APPLIED rate, not the requested one. See CAPTURE_INTERFACE.md 8.5.
    fs = float(g.get("ota:actual_sample_rate_hz", g["core:sample_rate"]))
    fc = float(meta["captures"][0]["core:frequency"])
    datatype = g["core:datatype"]

    if datatype not in DTYPES:
        print(f"error: unsupported datatype {datatype!r}", file=sys.stderr)
        return 2
    dtype = DTYPES[datatype]

    data_path = args.meta.with_suffix(".sigmf-data")
    if not data_path.exists():
        print(f"error: {data_path} not found (interrupted capture?)", file=sys.stderr)
        return 2

    # Size check: catches a capture killed mid-write, since the OTA capture tool has no
    # SIGINT handler. See CAPTURE_INTERFACE.md 8.4.
    expected = int(g["ota:sample_count"]) * np.dtype(dtype).itemsize
    actual = data_path.stat().st_size
    if actual != expected:
        print(f"WARNING: size {actual} != sample_count*{np.dtype(dtype).itemsize} "
              f"= {expected} -- capture may be truncated", file=sys.stderr)

    count = int(min(args.seconds * fs, actual // np.dtype(dtype).itemsize))
    x = np.fromfile(data_path, dtype=dtype, count=count)
    if x.size < args.nfft:
        print(f"error: only {x.size} samples read, need at least {args.nfft}",
              file=sys.stderr)
        return 1

    # Welch-style average of |FFT|^2 over non-overlapping Hann-windowed segments.
    win = np.hanning(args.nfft)
    segs = x.size // args.nfft
    acc = np.zeros(args.nfft)
    for i in range(segs):
        seg = x[i * args.nfft:(i + 1) * args.nfft] * win
        acc += np.abs(np.fft.fftshift(np.fft.fft(seg))) ** 2
    psd_db = 10.0 * np.log10(acc / segs + 1e-20)

    freqs_mhz = (np.fft.fftshift(np.fft.fftfreq(args.nfft, 1.0 / fs)) + fc) / 1e6

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = args.output or args.meta.with_suffix(".spectrum.png")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(freqs_mhz, psd_db, lw=0.7)
    ax.axvline(fc / 1e6, color="r", ls="--", lw=0.8, label=f"fc = {fc/1e6:.4f} MHz")
    ax.set_xlabel("MHz")
    ax.set_ylabel("dB (uncalibrated)")
    ax.set_title(f"{args.meta.stem}   fs={fs/1e6:.4f} MS/s   {segs} x {args.nfft}-pt")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=110)

    # A large spike in the centre bin is normal on direct-conversion receivers.
    # Worth recording: it is a plausible suspect if a decode later fails.
    centre = args.nfft // 2
    skirt = np.concatenate([psd_db[centre - 40:centre - 5], psd_db[centre + 6:centre + 41]])
    dc_excess = psd_db[centre] - float(np.median(skirt))

    print(f"fs            : {fs/1e6:.4f} MS/s ({g.get('ota:selected_decimation', 'n/a')})")
    print(f"fc            : {fc/1e6:.4f} MHz")
    print(f"analysed      : {x.size} samples ({x.size/fs:.3f} s), {segs} segments")
    print(f"span          : {freqs_mhz[0]:.3f} to {freqs_mhz[-1]:.3f} MHz")
    print(f"peak          : {freqs_mhz[int(np.argmax(psd_db))]:.4f} MHz")
    print(f"DC excess     : {dc_excess:+.1f} dB above the local median")
    print(f"written       : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
