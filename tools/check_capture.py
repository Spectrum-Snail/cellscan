#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify a .sigmf-meta file against the checks in docs/M0_PROCEDURE.md Step 3.

Promoted from the throwaway snippet in that document to a maintained script,
per docs/ROADMAP.md M1. Uses the backend capability data for the receiver
model check. This is a standalone sanity check for output from the OTA capture
tool, including the M0 fixtures already on disk.

Usage:
    python tools/check_capture.py path/to/capture.sigmf-meta
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cellscan.capture.registry import device_capabilities


def check_capture(meta_path: Path) -> bool:
    m = json.loads(meta_path.read_text())
    g, a = m["global"], m["annotations"][0]
    data_path = meta_path.with_suffix(".sigmf-data")
    size = data_path.stat().st_size
    count = g["ota:sample_count"]

    model = device_capabilities("ota").receiver_model_substring
    checks = [
        ("rate verified", g["ota:actual_rate_verified"] is True),
        ("mode is raw", g["ota:receiver_mode"] == "raw"),
        (
            "rate matches",
            abs(g["ota:actual_sample_rate_hz"] - g["ota:requested_sample_rate_hz"]) < 1.0,
        ),
        ("datatype", g["core:datatype"] == "cf32_le"),
        ("device matches configured receiver", model is not None and model in g["ota:device_model"]),
        ("agc off", g["ota:agc_enabled"] is False),
        ("size = n*8", size == count * 8),
        ("quality passed", a["ota:quality_passed"] is True),
        ("no drops", a["ota:dropped_sample_count"] == 0),
        ("stream stable", a["ota:stream_unstable"] is False),
    ]

    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print()
    print("decimation :", g["ota:selected_decimation"])
    print("evidence   :", g["ota:actual_rate_evidence"])
    print("rms dBFS   :", round(a["ota:rms_dbfs"], 1), " peak:", round(a["ota:peak_dbfs"], 1))

    return all(ok for _, ok in checks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta_path", type=Path, help="path to a .sigmf-meta file")
    args = parser.parse_args(argv)

    if not args.meta_path.exists():
        print(f"error: {args.meta_path} does not exist", file=sys.stderr)
        return 1

    passed = check_capture(args.meta_path)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
