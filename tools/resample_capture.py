#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rational resample of a SigMF capture, for rates the ECO cannot produce natively.

The case this exists for: 15 MHz LTE (75 PRB) needs 23.04 MS/s, which is not an
integer division of the ECO's 61.44 MHz raw clock. Capture at 30.72 MS/s and
resample by 3/4.

Deliberately separate from decimate_capture.py. Integer decimation is trivially
safe; rational resampling has a real filter design behind it and deserves its own
tool, its own tests, and its own provenance fields in the metadata.

Usage:
    python3 tools/resample_capture.py <in.sigmf-meta> --target-rate 23.04e6
    python3 tools/resample_capture.py <in.sigmf-meta> --up 3 --down 4
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

CHUNK = 1 << 22          # ~4M input samples per pass
FILTER_HALF_LEN = 32     # resample_poly default window is 10*max(up,down)+1


def chained_ratio(gl: dict, up: int, down: int, fs_in: float) -> tuple[str, float]:
    """The (ratio string, original rate) to stamp on a resample's metadata.

    A single resample is stamped exactly as before ("<up>/<down>", unreduced,
    source rate). When the source already carries `cellscan:resample_ratio`
    (a derived file resampled again, as the LTE plugin does for 75 PRB), the
    ratios are composed and reduced, and the earliest rate is kept, so that
    `(requested // down) * up` in `cellscan.capture.sigmf` stays the true count
    for the chain. Exact when each stage's output length is divisible by the
    next stage's `down` (true for 768/625 then 3/4); otherwise the composed
    figure can differ from the written count by the second stage's floor.
    """
    prev = gl.get("cellscan:resample_ratio")
    if prev is None:
        return f"{up}/{down}", fs_in
    p_up, _, p_down = str(prev).partition("/")
    tot_up, tot_down = int(p_up) * up, int(p_down) * down
    g = math.gcd(tot_up, tot_down)
    return f"{tot_up // g}/{tot_down // g}", float(gl.get("cellscan:resampled_from_hz", fs_in))


def resample_recording(
    meta_path: Path,
    up: int,
    down: int,
    output_meta: Path | None = None,
    chunk_size: int = CHUNK,
    progress_callback: Callable[[int], None] | None = None,
) -> Path:
    """Rational resample of a SigMF recording, returning the output meta path.

    The UHD backend's path. main() keeps its own loop, because the OTA backend's LTE path
    runs this file as a script and its output must not change: that loop
    zero-pads the end of every chunk, which this one does not.

    Refuses existing output. Corrects annotations[0]["core:sample_count"] to
    the written count when annotations exist. Never raises ota:actual_rate_verified:
    copies it and forces false if the source lacks it. The output sample count
    for input length n (multiple of down) is exactly (n // down) * up.
    """
    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text())
    gl = meta["global"]
    if gl["core:datatype"] != "cf32_le":
        raise ValueError(f"unsupported datatype {gl['core:datatype']!r}")

    fs_in = float(gl.get("ota:actual_sample_rate_hz", gl["core:sample_rate"]))
    fs_out = fs_in * up / down

    if up == down:
        raise ValueError("up == down: nothing to do")

    src = meta_path.with_suffix(".sigmf-data")
    out_meta = output_meta or meta_path.with_name(
        f"{meta_path.stem}_rs{up}on{down}.sigmf-meta"
    )
    out_data = out_meta.with_suffix(".sigmf-data")

    # Refuse existing output files
    for dest in (out_meta, out_data):
        if dest.exists():
            raise FileExistsError(f"{dest}: already exists; refusing to overwrite")

    file_size = src.stat().st_size
    total_in_samples = file_size // 8  # interleaved float32 I/Q (8 bytes per complex sample)
    usable_in_samples = (total_in_samples // down) * down

    # Overlap-save filter window calculations:
    # resample_poly's default filter half-length at upsampled rate is 10 * max(up, down).
    # In input sample units, the filter delay is ceil(10 * max(up, down) / up).
    # We round P (past history) and F (future lookahead) up to a multiple of down.
    m_val = max(up, down)
    filter_half_in = int(math.ceil(10.0 * m_val / up))
    p_down = max(1, int(math.ceil(filter_half_in / down)))
    p_samples = p_down * down
    f_samples = p_samples

    step = max(down, (chunk_size // down) * down)
    written = 0

    with open(src, "rb") as fin, open(out_data, "xb") as fout:
        a_idx = 0
        while a_idx < usable_in_samples:
            b_idx = min(usable_in_samples, a_idx + step)
            # Ensure b_idx is a multiple of down
            b_idx = ((b_idx - a_idx) // down) * down + a_idx
            if b_idx == a_idx:
                break

            s_idx = max(0, a_idx - p_samples)
            e_idx = min(usable_in_samples, b_idx + f_samples)

            fin.seek(s_idx * 8)
            count = e_idx - s_idx
            segment = np.fromfile(fin, dtype=np.complex64, count=count)
            if segment.size == 0:
                break

            y = resample_poly(segment, up, down)
            drop_start = ((a_idx - s_idx) // down) * up
            keep_count = ((b_idx - a_idx) // down) * up

            keep = y[drop_start : drop_start + keep_count]
            keep.astype(np.complex64).tofile(fout)
            written += keep.size
            if progress_callback is not None:
                progress_callback(written)

            a_idx = b_idx

    new = copy.deepcopy(meta)
    new["global"]["core:sample_rate"] = fs_out
    new["global"]["ota:actual_sample_rate_hz"] = fs_out
    new["global"]["ota:sample_count"] = written
    ratio_text, from_hz = chained_ratio(gl, up, down, fs_in)
    new["global"]["cellscan:resampled_from_hz"] = from_hz
    new["global"]["cellscan:resample_ratio"] = ratio_text
    new["global"]["cellscan:source_file"] = src.name
    new["global"]["cellscan:filter"] = (
        f"scipy.signal.resample_poly up={up} down={down} "
        f"(Kaiser-windowed FIR, default beta)"
    )

    # Never raise ota:actual_rate_verified: copy it, and force false if the source lacks it.
    source_verified = meta.get("global", {}).get("ota:actual_rate_verified", False)
    new["global"]["ota:actual_rate_verified"] = bool(source_verified)

    # Correct annotations[0]["core:sample_count"] to the written count, when annotations exist.
    if "annotations" in new and isinstance(new["annotations"], list) and len(new["annotations"]) > 0:
        if isinstance(new["annotations"][0], dict):
            new["annotations"][0]["core:sample_count"] = written

    with open(out_meta, "xb") as f_meta:
        f_meta.write(json.dumps(new, indent=2).encode("utf-8"))

    return out_meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--target-rate", type=float)
    g.add_argument("--up", type=int)
    ap.add_argument("--down", type=int)
    ap.add_argument("-o", "--output", type=Path, default=None)
    args = ap.parse_args()

    meta = json.loads(args.meta.read_text())
    gl = meta["global"]
    if gl["core:datatype"] != "cf32_le":
        raise SystemExit(f"unsupported datatype {gl['core:datatype']!r}")
    fs_in = float(gl.get("ota:actual_sample_rate_hz", gl["core:sample_rate"]))

    if args.up:
        if not args.down:
            raise SystemExit("--up requires --down")
        up, down = args.up, args.down
    else:
        frac = Fraction(args.target_rate / fs_in).limit_denominator(64)
        up, down = frac.numerator, frac.denominator
        exact = fs_in * up / down
        if abs(exact - args.target_rate) > 1.0:
            raise SystemExit(
                f"{args.target_rate} is not a simple rational multiple of {fs_in}\n"
                f"nearest with denominator <= 64 is {up}/{down} = {exact}")

    fs_out = fs_in * up / down
    print(f"in    : {fs_in/1e6:.4f} MS/s")
    print(f"out   : {fs_out/1e6:.4f} MS/s   ({up}/{down})")
    if up == down:
        raise SystemExit("up == down: nothing to do")

    src = args.meta.with_suffix(".sigmf-data")
    out_meta = args.output or args.meta.with_name(
        f"{args.meta.stem}_rs{up}on{down}.sigmf-meta")
    out_data = out_meta.with_suffix(".sigmf-data")

    # Overlap-add across chunk boundaries: carry FILTER_HALF_LEN*down input
    # samples of history so the polyphase filter never sees a discontinuity,
    # and drop the corresponding output samples from every chunk but the first.
    overlap_in = FILTER_HALF_LEN * down
    overlap_out = FILTER_HALF_LEN * up
    carry = np.zeros(0, dtype=np.complex64)
    written = 0
    first = True

    with open(src, "rb") as fin, open(out_data, "wb") as fout:
        while True:
            block = np.fromfile(fin, dtype=np.complex64, count=CHUNK)
            if block.size == 0:
                break
            buf = np.concatenate([carry, block])
            usable = (buf.size // down) * down
            if usable <= 2 * overlap_in:
                carry = buf
                continue
            y = resample_poly(buf[:usable], up, down)
            keep = y if first else y[overlap_out:]
            keep.astype(np.complex64).tofile(fout)
            written += keep.size
            first = False
            carry = buf[usable - overlap_in:]
            print(f"  ... {written} samples out", end="\r", flush=True)

    print(f"\nwrote : {written} samples ({out_data.stat().st_size/1e9:.3f} GB)")

    new = copy.deepcopy(meta)
    new["global"]["core:sample_rate"] = fs_out
    new["global"]["ota:actual_sample_rate_hz"] = fs_out
    new["global"]["ota:sample_count"] = written
    ratio_text, from_hz = chained_ratio(gl, up, down, fs_in)
    new["global"]["cellscan:resampled_from_hz"] = from_hz
    new["global"]["cellscan:resample_ratio"] = ratio_text
    new["global"]["cellscan:source_file"] = src.name
    new["global"]["cellscan:filter"] = (
        f"scipy.signal.resample_poly up={up} down={down} "
        f"(Kaiser-windowed FIR, default beta)")
    out_meta.write_text(json.dumps(new, indent=2))
    print(f"meta  : {out_meta.name}")
    print(f"\nPass to srsRAN as base_srate={int(round(fs_out))}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
