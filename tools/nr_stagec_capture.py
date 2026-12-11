# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage C capture driver — one capture at a known NR carrier, for the
external-tool spike.

Stage A/B's sweep captures kept only their SigMF metadata; the IQ was not
retained (`docs/NR_DECODER.md` §2). The Stage C tool spike needs an actual
IQ file, so this takes a fresh one at the *same* tile centre Stage A and
Stage B detected on -- 2663.55 MHz, tile t054, which carries the Stage A
GSCN point (30 kHz SCS, docs/NR_DECODER.md §2.5) at a -4.2 MHz baseband offset. Same rate, gain,
duration, band and label as the Stage B captures, so that a disagreement
between this session's tool and Stage B's PCI cannot be blamed on a
different acquisition.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.registry import open_capturer

logger = logging.getLogger("nr_stagec_capture")

# docs/NR_DECODER.md §2/§3: the tile the SSB was detected in, and the GSCN
# point inside it. Both are findings on record, not new choices.
SAMPLE_RATE_HZ = 15.36e6          # Stage 0 §1.6: decimation 1 / 4, verified
GAIN_DB = 42.0                    # as the Stage B captures
DURATION_S = 2.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-id", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("ota_dataset").resolve())
    parser.add_argument("--duration", type=float, default=DURATION_S)
    parser.add_argument("--centre-hz", type=float, required=True)
    parser.add_argument("--band", required=True)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)

    request = CaptureRequest(
        centre_freq_hz=args.centre_hz,
        bandwidth_hz=SAMPLE_RATE_HZ * 0.8,
        sample_rate_hz=SAMPLE_RATE_HZ,
        duration_s=args.duration,
        gain_db=GAIN_DB,
        band=args.band,
        antenna="default",
        environment="indoor",
        session_id=args.capture_id,
        location_id="lab",
        capture_id=args.capture_id,
        output_root=args.output_root.resolve(),
        technology="nr5g",
    )
    try:
        capturer = open_capturer()
        capturer.capture(request)
    except CaptureRejected as exc:
        logger.error("capture rejected: %s", exc)
        return 1
    except CaptureError as exc:
        logger.error("capture failed: %s", exc)
        return 2

    meta = args.output_root.resolve() / "raw_iq" / "nr5g" / f"{args.capture_id}.sigmf-meta"
    ann = json.loads(meta.read_text())["annotations"][0]
    logger.info(
        "accepted: rms %.2f dBFS  clip %.6f  dropped %d  samples %d",
        ann["ota:rms_dbfs"], ann["ota:clipping_ratio"],
        ann["ota:dropped_sample_count"], ann["core:sample_count"],
    )
    logger.info("data: %s", meta.with_suffix(".sigmf-data"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
