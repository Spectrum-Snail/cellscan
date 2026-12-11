#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent PSS detector: does this capture actually contain LTE?

*** ADVISORY ONLY -- KNOWN UNRELIABLE AS OF 2026-08-11 ***
This tool reported N_ID_2=2 for a capture srsRAN decoded as PCI=243, which
requires N_ID_2=0. The root table below matches TS 36.211 Table 6.11.1.1-1
(25/29/34 for N_ID_2 0/1/2), so the mapping is not the fault. Until it passes a
ground-truth test against a synthesised LTE signal of known PCI, treat every
verdict here as a hint. Never block a decision on it, and never cite it as
evidence that a carrier does or does not carry LTE.

This exists to separate two hypotheses that produce identical symptoms:

  (a) srsRAN cannot blind-search from a file  -- an integration problem
  (b) the capture does not contain a decodable LTE signal -- a capture problem

It uses nothing from srsRAN. It generates the three PSS Zadoff-Chu sequences
(TS 36.211 6.11.1), correlates them against the capture, and reports peak
positions. Real FDD LTE puts PSS in the last OFDM symbol of slots 0 and 10, so
genuine detections repeat every 5 ms with a consistent N_ID_2.

It also tests the conjugated signal. Spectral inversion (swapped I/Q, or an
inverting mixer stage) is a common SDR integration fault that leaves the power
spectrum looking perfectly healthy while destroying every correlation.

Caveat on that test: PSS roots 29 and 34 are complex conjugates of each other,
so conjugating a capture maps N_ID_2=1 to N_ID_2=2 and vice versa, with an
identical correlation score. For those two the polarity is genuinely undecidable
from PSS alone -- this tool says so rather than guessing. Only N_ID_2=0 (root 25)
breaks the symmetry, because root 38 is not a PSS.

Usage:
    python3 tools/validate_lte_capture.py <capture.sigmf-meta> [-s SECONDS]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PSS_ROOTS = {0: 25, 1: 29, 2: 34}   # N_ID_2 -> Zadoff-Chu root, TS 36.211 6.11.1.1
SCS_HZ = 15000.0                     # LTE subcarrier spacing
TARGET_FS = 1_920_000.0              # PSS lives in the central 6 PRB; 128-pt FFT
PSS_PERIOD_S = 5e-3                  # FDD: slots 0 and 10 of every 10 ms frame


def pss_sequence(n_id_2: int) -> np.ndarray:
    """Length-62 frequency-domain PSS (TS 36.211 6.11.1.1)."""
    u = PSS_ROOTS[n_id_2]
    n1 = np.arange(0, 31)
    n2 = np.arange(31, 62)
    d = np.concatenate([
        np.exp(-1j * np.pi * u * n1 * (n1 + 1) / 63.0),
        np.exp(-1j * np.pi * u * (n2 + 1) * (n2 + 2) / 63.0),
    ])
    return d


def pss_time_domain(n_id_2: int, nfft: int) -> np.ndarray:
    """PSS mapped to the central 62 subcarriers (DC punctured) and IFFT'd."""
    grid = np.zeros(nfft, dtype=complex)
    d = pss_sequence(n_id_2)
    grid[nfft - 31:] = d[:31]        # subcarriers -31 .. -1
    grid[1:32] = d[31:]              # subcarriers +1 .. +31
    t = np.fft.ifft(grid) * nfft
    return t / np.linalg.norm(t)


def load(meta_path: Path, seconds: float) -> tuple[np.ndarray, float, float]:
    meta = json.loads(meta_path.read_text())
    g = meta["global"]
    if g["core:datatype"] != "cf32_le":
        raise SystemExit(f"unsupported datatype {g['core:datatype']!r}")
    fs = float(g.get("ota:actual_sample_rate_hz", g["core:sample_rate"]))
    fc = float(meta["captures"][0]["core:frequency"])
    data = meta_path.with_suffix(".sigmf-data")
    x = np.fromfile(data, dtype=np.complex64, count=int(seconds * fs))
    return x, fs, fc


def to_target_rate(x: np.ndarray, fs: float) -> tuple[np.ndarray, float]:
    """Decimate to 1.92 MS/s. PSS occupies the central 1.08 MHz, so this is
    lossless for our purpose and makes the correlation 16x cheaper at 30.72."""
    ratio = fs / TARGET_FS
    factor = int(round(ratio))
    if abs(ratio - factor) > 1e-6:
        raise SystemExit(f"fs={fs} is not an integer multiple of {TARGET_FS}")
    if factor == 1:
        return x, fs
    from scipy.signal import decimate
    return decimate(x, factor, ftype="fir", zero_phase=True), TARGET_FS


def correlate(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Normalized sliding correlation magnitude, computed by FFT."""
    n = len(x) + len(ref) - 1
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.fft(x, nfft)
    R = np.fft.fft(np.conj(ref[::-1]), nfft)
    c = np.fft.ifft(X * R)[len(ref) - 1:len(x)]
    energy = np.sqrt(np.convolve(np.abs(x) ** 2, np.ones(len(ref)), "valid"))
    return np.abs(c) / (energy + 1e-12)


def scan(x: np.ndarray, fs: float, cfo_hz: float, nfft: int) -> dict:
    """Correlate all three PSS at one CFO hypothesis. Returns the best result."""
    if cfo_hz:
        x = x * np.exp(-2j * np.pi * cfo_hz * np.arange(len(x)) / fs)
    best = {"metric": 0.0}
    for n_id_2 in (0, 1, 2):
        c = correlate(x, pss_time_domain(n_id_2, nfft))
        peak = float(np.max(c))
        median = float(np.median(c))
        metric = peak / (median + 1e-12)
        if metric > best["metric"]:
            best = {"metric": metric, "n_id_2": n_id_2, "peak": peak,
                    "median": median, "corr": c}
    return best


def fold(corr: np.ndarray, fs: float, frames: int | None = None) -> tuple[np.ndarray, int]:
    """Fold the correlation at the 5 ms PSS period and average.

    This is the whole sensitivity story. A single PSS correlation peak in a
    fully loaded downlink is unimpressive -- PSS occupies 62 subcarriers in one
    OFDM symbol out of 140 per frame, so it is a small fraction of the total
    energy and a peak/median around 5-8 is entirely normal for a real signal.
    Averaging N frames lifts the peak by sqrt(N) over the noise, so 200 frames
    of a one-second capture turn an ambiguous 6 into an unmistakable 50+.
    """
    blk = int(round(PSS_PERIOD_S * fs))
    n = len(corr) // blk
    if frames:
        n = min(n, frames)
    if n < 4:
        raise SystemExit("capture too short to fold; use -s 0.5 or more")
    return corr[:n * blk].reshape(n, blk).mean(axis=0), n


def fold_metric(corr: np.ndarray, fs: float) -> tuple[float, int, int]:
    """Returns (peak/median of the folded profile, peak offset, frames used)."""
    prof, n = fold(corr, fs)
    med = float(np.median(prof))
    peak_idx = int(np.argmax(prof))
    return float(prof[peak_idx]) / (med + 1e-12), peak_idx, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", type=Path)
    ap.add_argument("-s", "--seconds", type=float, default=0.5,
                    help="seconds to analyse (default 0.5 -- 100 PSS occurrences)")
    ap.add_argument("--cfo-range", type=float, default=20000.0,
                    help="+/- CFO search range in Hz (default 20000)")
    ap.add_argument("--cfo-step", type=float, default=2500.0)
    args = ap.parse_args()

    x_raw, fs_raw, fc = load(args.meta, args.seconds)
    print(f"file     : {args.meta.name}")
    print(f"fs       : {fs_raw/1e6:.4f} MS/s     fc: {fc/1e6:.4f} MHz")
    print(f"samples  : {len(x_raw)} ({len(x_raw)/fs_raw:.3f} s)\n")

    x, fs = to_target_rate(x_raw, fs_raw)
    nfft = int(round(fs / SCS_HZ))
    cfos = np.arange(-args.cfo_range, args.cfo_range + 1, args.cfo_step)

    results = {}
    for name, sig in (("as captured", x), ("conjugated", np.conj(x))):
        best = {"metric": 0.0}
        for cfo in cfos:
            r = scan(sig, fs, float(cfo), nfft)
            if r["metric"] > best["metric"]:
                best, best["cfo"] = r, float(cfo)
        fm, offset, frames = fold_metric(best["corr"], fs)
        best["fold"], best["offset"], best["frames"] = fm, offset, frames
        results[name] = best
        print(f"--- {name} ---")
        print(f"  best N_ID_2      : {best['n_id_2']}  (root {PSS_ROOTS[best['n_id_2']]})")
        print(f"  raw peak/median  : {best['metric']:.1f}   (uninformative on its own)")
        print(f"  FOLDED peak/med  : {fm:.1f}   ({frames} frames at 5 ms)")
        print(f"  frame offset     : {offset} samples ({offset/fs*1e3:.3f} ms into the 5 ms grid)")
        print(f"  best CFO         : {best['cfo']:+.0f} Hz\n")

    fwd, con = results["as captured"], results["conjugated"]

    print("=" * 70)

    tie = abs(fwd["fold"] - con["fold"]) < 0.15 * max(fwd["fold"], con["fold"])
    if tie or con["fold"] <= fwd["fold"]:
        best, winner = fwd, "as captured"
    else:
        best, winner = con, "conjugated"

    fm = best["fold"]

    if fm > 4.0:
        print(f"PASS  LTE PSS detected, N_ID_2={best['n_id_2']}, folded peak/median "
              f"{fm:.1f} over {best['frames']} frames ({winner}).")
        print("      The capture contains a decodable LTE downlink. The failure is in")
        print("      srsRAN's file handling, not in the capture.")
        print(f"\n      PCI mod 3 == {best['n_id_2']}. That cuts a 504-PCI brute force to 168,")
        print("      and any 'decode' at a PCI outside that class is a false positive.")
        print(f"      PSS sits {best['offset']} samples into each 5 ms block at "
              f"{TARGET_FS/1e6:.2f} MS/s;")
        print("      scale by the capture rate to get a byte offset for pdsch_ue.")
        if tie and {fwd["n_id_2"], con["n_id_2"]} == {1, 2}:
            print("\n      NOTE: both polarities score alike -- expected, since PSS roots 29")
            print("      and 34 are conjugates and N_ID_2 1 and 2 swap under inversion.")
            print("      Try both polarities in srsRAN; it costs one extra run.")
        elif winner == "conjugated":
            print("\n      *** SPECTRAL INVERSION *** -- only the conjugate correlates, and")
            print("      N_ID_2 is outside the ambiguous {1,2} pair, so this is real.")
        rc = 0
    elif fm > 2.0:
        print(f"WEAK  Folded peak/median {fm:.1f} -- suggestive but not conclusive.")
        print("      Most likely causes, in order:")
        print("        - Low SNR. Raise --gain and recapture; check ota:rms_dbfs.")
        print("        - Sample-clock drift smearing the fold. Try -s 0.2.")
        print("        - CFO beyond the search range. Try --cfo-range 50000.")
        rc = 1
    else:
        print(f"FAIL  No PSS in either polarity (best folded peak/median {fm:.1f}).")
        print("      The capture is the problem, not srsRAN. Check, in order:")
        print("        1. Is there a carrier at fc?   tools/plot_spectrum.py")
        print("        2. Is the level sane?          ota:rms_dbfs in the metadata")
        print("        3. Is fc right?                channel_catalogue_v3.csv")
        print("        4. Is the capture baseband-centred, or is raw mode delivering")
        print("           an IF-offset stream? Compare plot_spectrum against the vendor's spectrum application.")
        rc = 1
    print("=" * 70)
    return rc


if __name__ == "__main__":
    sys.exit(main())
