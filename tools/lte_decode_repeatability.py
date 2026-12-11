#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Characterize decoder repeatability on identical input, offline.

Select session/frequency pairs on the command line. Each selected capture is
prepared once, then decoded repeatedly from identical bytes; the output
summarizes outcome agreement without storing IQ samples.

Example:
    python tools/lte_decode_repeatability.py --pairs SESSION:FREQ_HZ [SESSION:FREQ_HZ ...] --repeats 8
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import numpy as np

from cellscan.decoders.lte.parsers import parse_found_cell
from cellscan.decoders.lte.srsue_runner import run_srsue
from cellscan.survey.classify import align_centre, Subband
from cellscan.survey.detection_thresholds import threshold_for
from cellscan.survey.hypotheses import Technology

from tools.lte_candidate_decode import (
    best_capture,
    FALLBACK_DECODE_RATE_HZ,
    load_manifest,
    LTE_SAMPLE_RATES_HZ,
    STOP_MARKERS,
    TIMEOUT_S,
    _load_survey_classify,
)

logger = logging.getLogger("cellscan.survey.lte_decode_repeatability")

# Matches the candidate decoder's default per-attempt bound.
DEFAULT_REPEATS = 8


def _prepare_baseband(
    centre_hz: float, captures: list[dict], sc, window_s: float
) -> tuple[np.ndarray, float, dict, object] | tuple[None, None, None, None]:
    """Candidate selection and baseband extraction, run exactly once.

    Mirrors `tools/lte_candidate_decode.py::decode_candidate()`'s own
    mixing step precisely (same DC-mix-at-native-rate-or-Subband-extract
    branch) so the bytes handed to `srsue` here are the same bytes that
    function would produce -- this is not a second implementation of the
    extraction, it is the same one, called once instead of once per repeat.
    """
    capture, det = best_capture(captures, centre_hz, sc, window_s)
    if capture is None:
        return None, None, None, None

    iq, fs, actual = sc.load_window(Path(capture["meta_path"]), window_s)
    iq, tune = align_centre(iq, fs, actual)
    if fs in LTE_SAMPLE_RATES_HZ:
        decode_rate = fs
        t = np.arange(len(iq), dtype=np.float64) / fs
        baseband = (
            iq * np.exp(-2j * np.pi * (centre_hz - tune) * t)
        ).astype(np.complex64)
    else:
        decode_rate = FALLBACK_DECODE_RATE_HZ
        baseband = Subband(iq, fs).extract(centre_hz - tune, decode_rate)
    return baseband.astype(np.complex64), decode_rate, capture, det


def repeat_decode(
    session: str,
    centre_hz: float,
    captures: list[dict],
    sc,
    window_s: float,
    repeats: int,
    *,
    timeout_s: float = TIMEOUT_S,
) -> list[dict]:
    """`repeats` independent `srsue` invocations against one fixed byte file.

    Each row is one attempt. `outcome`/`pci`/`n_prb` are what varies (or
    does not) if `srsue` is not perfectly repeatable on identical input --
    the repeatability question while reporting aggregate outcome rates.
    """
    provenance = threshold_for(Technology.LTE).as_record()
    baseband, decode_rate, capture, det = _prepare_baseband(
        centre_hz, captures, sc, window_s
    )
    if baseband is None:
        logger.warning("%s %.3f MHz: no covering capture, skipped",
                       session, centre_hz / 1e6)
        return [{
            "session": session, "centre_hz": centre_hz, "attempt": None,
            "outcome": "no_capture", "threshold": provenance,
        }]

    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="cellscan-repeat-") as tmp:
        data_path = Path(tmp) / f"cand_{int(centre_hz)}.sigmf-data"
        baseband.tofile(data_path)
        for attempt in range(repeats):
            started = time.monotonic()
            text = run_srsue(data_path, decode_rate, timeout_s=timeout_s,
                             stop_markers=STOP_MARKERS)
            elapsed = time.monotonic() - started
            cell = parse_found_cell(text)
            row = {
                "session": session,
                "capture_id": capture["capture_id"],
                "centre_hz": centre_hz,
                "attempt": attempt,
                "elapsed_s": round(elapsed, 1),
                "outcome": "cell_found" if cell else "no_cell",
                "pci": getattr(cell, "pci", None) if cell else None,
                "n_prb": getattr(cell, "prb", None) if cell else None,
                "detector_surrogate_margin_db": det.margin_db if det else None,
                "threshold": provenance,
            }
            rows.append(row)
            logger.info(
                "%s %.3f MHz attempt %d/%d: %s%s in %.1fs",
                session, centre_hz / 1e6, attempt + 1, repeats, row["outcome"],
                f" PCI {row['pci']} ({row['n_prb']} PRB)" if cell else "",
                elapsed,
            )
    return rows


def summarize(rows: list[dict]) -> dict:
    """Agreement rate and the distinct outcomes/PCIs actually observed."""
    attempted = [r for r in rows if r["attempt"] is not None]
    n = len(attempted)
    outcomes = [r["outcome"] for r in attempted]
    pcis = [r["pci"] for r in attempted if r["pci"] is not None]
    from collections import Counter
    outcome_counts = Counter(outcomes)
    pci_counts = Counter(pcis)
    majority_outcome, majority_n = (
        outcome_counts.most_common(1)[0] if outcome_counts else (None, 0)
    )
    return {
        "n_attempts": n,
        "outcome_counts": dict(outcome_counts),
        "pci_counts": dict(pci_counts),
        "majority_outcome": majority_outcome,
        "agreement_rate": (majority_n / n) if n else None,
        "repeatable": len(outcome_counts) <= 1 and len(pci_counts) <= 1,
    }


def _parse_pair(spec: str) -> tuple[str, float]:
    session, freq = spec.split(":", 1)
    return session, float(freq)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", nargs="+", required=True,
                        help="session and centre frequency in Hz, e.g. SESSION:800000000")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--repeats-for", nargs="*", default=[],
        help="override --repeats for one pair, SESSION:FREQ_HZ=N",
    )
    parser.add_argument("--window-s", type=float, default=None)
    parser.add_argument("--timeout-s", type=float, default=TIMEOUT_S)
    parser.add_argument("--output", type=Path,
                        default=Path("survey_out/lte_threshold_validation/"
                                     "repeatability.jsonl"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    overrides: dict[tuple[str, float], int] = {}
    for spec in args.repeats_for:
        pair_spec, n = spec.split("=", 1)
        session, freq = _parse_pair(pair_spec)
        overrides[(session, freq)] = int(n)

    sc = _load_survey_classify()
    manifest_cache: dict[str, tuple[Path, dict]] = {}

    all_rows: list[dict] = []
    summaries: dict[str, dict] = {}
    for spec in args.pairs:
        session, centre_hz = _parse_pair(spec)
        if session not in manifest_cache:
            manifest_cache[session] = load_manifest(Path(f"survey_out/{session}"))
        base, manifest = manifest_cache[session]
        captures = manifest["captures"]
        dwell_s = manifest.get("dwell_s", 0.25)
        window_s = args.window_s or dwell_s
        repeats = overrides.get((session, centre_hz), args.repeats)

        rows = repeat_decode(session, centre_hz, captures, sc, window_s,
                             repeats, timeout_s=args.timeout_s)
        all_rows.extend(rows)
        key = f"{session}:{centre_hz/1e6:.3f}MHz"
        summaries[key] = summarize(rows)
        logger.info("%s: %s", key, summaries[key])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fh:
        for row in all_rows:
            fh.write(json.dumps(row) + "\n")
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summaries, indent=2))

    n_repeatable = sum(1 for s in summaries.values() if s["repeatable"])
    logger.info("%d/%d candidate-sessions fully repeatable -> %s, %s",
               n_repeatable, len(summaries), args.output, summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
