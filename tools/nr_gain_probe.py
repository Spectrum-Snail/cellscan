# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find the working gain for a frequency, by the rule in CAPTURE_INTERFACE §4b.

Written during M11 Stage A, when every n78 tile above 3396 MHz was rejected by
the OTA capture tool's own quality gate with

    RMS -100.43 dBFS is below min -100.00 dBFS (likely no signal present)

at the gain 42 dB that every other band in the sweep used happily. That is not
a statement about the band being empty; -100 dBFS is close to the ADC's own
floor, which means the capture was quantisation-limited rather than
noise-limited, and docs/CAPTURE_INTERFACE.md §4b is explicit that in that
regime more gain buys real SNR. A null swept at a gain the receiver cannot
work at would not be evidence of anything.

The rule this implements, verbatim from §4b: **use the highest gain that gives
`ota:clipping_ratio == 0`, then stop.**
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest
from cellscan.capture.registry import open_capturer

logger = logging.getLogger("nr_gain_probe")

DEFAULT_GAINS = (42.0, 50.0, 58.0, 66.0, 74.0, 82.0)


def probe(
    centre_hz: float,
    gains: tuple[float, ...],
    output_root: Path,
    band: str,
    sample_rate_hz: float = 15.36e6,
    duration_s: float = 1.0,
) -> list[dict]:
    capturer = open_capturer()
    rows = []
    for gain_db in gains:
        capture_id = f"m11a_gainprobe_{int(centre_hz)}_g{int(gain_db)}"
        request = CaptureRequest(
            centre_freq_hz=centre_hz,
            bandwidth_hz=sample_rate_hz * 0.8,
            sample_rate_hz=sample_rate_hz,
            duration_s=duration_s,
            gain_db=gain_db,
            band=band,
            antenna="default",
            environment="indoor",
            session_id="m11a_gainprobe",
            location_id="lab",
            capture_id=capture_id,
            output_root=output_root,
            technology="nr5g",
        )
        row = {"centre_hz": centre_hz, "gain_db": gain_db, "capture_id": capture_id}
        try:
            capturer.capture(request)
            row["accepted"] = True
        except CaptureRejected as exc:
            row["accepted"] = False
            row["reject"] = str(exc)
        except CaptureError as exc:
            row["accepted"] = False
            row["error"] = str(exc)
            rows.append(row)
            logger.error("gain %.0f dB: %s", gain_db, exc)
            continue

        meta_path = output_root / "raw_iq" / "nr5g" / f"{capture_id}.sigmf-meta"
        annotation = json.loads(meta_path.read_text())["annotations"][0]
        row.update(
            {
                "rms_dbfs": annotation["ota:rms_dbfs"],
                "peak_dbfs": annotation["ota:peak_dbfs"],
                "clipping_ratio": annotation["ota:clipping_ratio"],
                "noise_floor_dbfs": annotation["ota:approx_noise_floor_dbfs"],
                "quality_passed": annotation["ota:quality_passed"],
                "reject_reasons": annotation.get("ota:reject_reasons", []),
            }
        )
        logger.info(
            "%.3f MHz gain %5.1f dB -> rms %7.2f  peak %7.2f  clip %.6f  %s",
            centre_hz / 1e6, gain_db, row["rms_dbfs"], row["peak_dbfs"],
            row["clipping_ratio"], "PASS" if row["quality_passed"] else "REJECT",
        )
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centre-freq", type=float, required=True)
    parser.add_argument("--band", default="n78")
    parser.add_argument("--gains", type=float, nargs="*", default=list(DEFAULT_GAINS))
    parser.add_argument("--output-root", type=Path, default=Path("ota_dataset").resolve())
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    rows = probe(args.centre_freq, tuple(args.gains), args.output_root.resolve(), args.band)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    usable = [r for r in rows if r.get("clipping_ratio") == 0.0 and r.get("quality_passed")]
    if usable:
        best = max(usable, key=lambda r: r["gain_db"])
        logger.info("highest gain with zero clipping and a passing gate: %.0f dB",
                    best["gain_db"])
    else:
        logger.warning("no gain in %s produced an accepted capture", args.gains)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
