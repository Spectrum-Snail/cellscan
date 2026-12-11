#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Attempt an srsRAN cell search + MIB decode on LTE candidates, offline.

Offline. No hardware. This tool attempts to identify LTE candidates using
retained IQ from an existing session.

**Why a partial decode is still a real one.** `cellscan/decoders/lte/plugin.py`
declares a 20 s dwell because SIB1 -- which carries the PLMN and the cell
identity -- repeats on an 80 ms period and needs many looks. The retained
targeted captures are **0.25 s**, eighty times short of that, so a full
`CellReport` is not available offline and this tool does not pretend to
produce one. What *is* available is the step before it:

* **PSS and SSS give a PCI** in 0…503 -- a 504-way consistency check, and the
  thing docs/SURVEY.md §9.12's R2 identifies as the decisive fix. It is also
  checkable against the detector without any further decoding, because
  TS 36.211 §6.11 makes PCI = 3·N_ID^(1) + N_ID^(2): **`pci % 3` must equal
  the N_ID^(2) the correlator selected**, and no correlation score can
  imitate that agreement;
* **the MIB is carried on PBCH and is CRC-16 protected**, so a MIB that
  decodes is a hard confirmation that an LTE cell is transmitting there, not a
  correlation score. It also reports the carrier's real bandwidth in PRB,
  which the survey never knew.

The candidate is mixed to DC at the capture's **own** sample rate and handed
to srsue whole. See `FALLBACK_DECODE_RATE_HZ` for why it is not decimated
first, which is a measured decision and not an obvious one.

Usage:
    python tools/lte_candidate_decode.py --session-dir survey_out/SESSION \
        --candidates FREQ_HZ [FREQ_HZ ...]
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
from cellscan.survey.lte_pss import candidate_tier
from cellscan.survey.lte_statistics import LtePssEvidenceCorrelator

logger = logging.getLogger("cellscan.survey.lte_candidate_decode")

_REPO_ROOT = Path(__file__).resolve().parents[1]

# TS 36.101 Table 5.6-1's standard LTE sample rates. srsue's file source is
# handed one of these; nothing else is offered to it.
LTE_SAMPLE_RATES_HZ = (1_920_000.0, 3_840_000.0, 7_680_000.0,
                       15_360_000.0, 23_040_000.0, 30_720_000.0)

# The rate a capture is reduced to when its own rate is not an LTE rate --
# 61.44 MS/s tile captures are the only case, and 30.72 is the standard rate
# one decimation-by-two below it.
FALLBACK_DECODE_RATE_HZ = 30_720_000.0

# The narrowest LTE rate, and the minimum clearance a candidate needs to the
# capture's passband edge before a decode is attempted at all.
MIN_CLEARANCE_HZ = 1_920_000.0

# **Measured, and it decides the method.** PSS/SSS/PBCH all live in the
# central 1.08 MHz of a carrier, so decimating to 1.92 MS/s ought to be
# sufficient and it is not: at 1.92 MS/s srsue's cell search needs about 2 s
# of file to lock, while at the capture's native 30.72 MS/s it locks on
# 0.25 s. A short capture decoded at 30.72 MS/s did not decode at 1.92 MS/s,
# while a longer capture did. Targeted captures are short, so this tool
# **shifts the candidate to DC at the
# capture's own rate and does not decimate**. That single change took the
# offline decode yield from 0 to several.

# Cell search plus MIB only. `cellscan/decoders/lte/plugin.py` additionally
# waits for `"cellIdentity"`, which needs SIB1 and therefore its 20 s dwell.
STOP_MARKERS = ("Found Cell:",)

# Generous against a 0.25 s file: wall clock here is CPU-bound decode time,
# not file time (docs/srsran_usage.md), and a failed search must still return.
TIMEOUT_S = 90.0


def _load_survey_classify():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "_survey_classify_dec", _REPO_ROOT / "tools" / "survey_classify.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_survey_classify_dec"] = module
    spec.loader.exec_module(module)
    return module


def best_capture(
    captures: list[dict], centre_hz: float, sc, window_s: float
) -> tuple[dict | None, object]:
    """The covering capture on which the **detector scores highest**.

    Not the one with the most passband to spare, which was the first thing
    tried and was wrong: a 61.44 MS/s tile capture holds any narrow carrier
    comfortably and is the *weakest* look at it, because its gain was set for
    a wide span. A wide capture can score higher peak-to-floor while a
    targeted capture scores higher on the candidate statistic -- choosing on clearance would
    have handed srsue samples the detector never fired on, and a `no_cell`
    from those would have proved nothing.

    Choosing on the detector's own peak-to-floor means the decode attempt is
    made on **the samples the detection was made from**, which is the only
    version of this test that can falsify anything. A capture is still
    rejected outright if the candidate is not clear of its passband edge by
    the decode bandwidth -- `SURVEY_GAP_ANALYSIS.md` §9.3's skirt lesson.

    Uses `LtePssEvidenceCorrelator.evidence` rather than the plain
    `LtePssCorrelator.analyse` so the per-occasion N_ID^(2) plurality
    (`resolve_n_id_2`, docs/SURVEY.md §9V) is available for the PCI-agreement
    check below -- `analyse` alone has no occasions to vote with.
    """
    best, best_score, best_det = None, -np.inf, None
    for c in captures:
        if c.get("error") or not c.get("meta_path"):
            continue
        half = c["sample_rate_hz"] * 0.8 / 2.0
        if half - abs(centre_hz - c["tune_hz"]) < MIN_CLEARANCE_HZ:
            continue
        try:
            iq, fs, actual = sc.load_window(Path(c["meta_path"]), window_s)
        except SystemExit:
            continue
        iq, tune = align_centre(iq, fs, actual)
        det = LtePssEvidenceCorrelator(iq, fs).evidence(centre_hz, tune, window_s)
        if det is None:
            continue
        # On the **surrogate margin**, not peak-to-floor: the margin is the
        # statistic that fires (docs/SURVEY.md §9R.4), and peak-to-floor is
        # known to be higher on a wide tile capture that the detector never
        # fired on -- wide captures can have higher peak-to-floor scores while
        # targeted captures have higher candidate margins.
        if det.margin_db > best_score:
            best, best_score, best_det = c, det.margin_db, det
    return best, best_det


def decode_candidate(
    centre_hz: float,
    captures: list[dict],
    sc,
    window_s: float,
    *,
    timeout_s: float = TIMEOUT_S,
    provenance: dict | None = None,
) -> dict:
    """One candidate, start to finish: best capture, baseband, srsue, parse.

    The whole per-candidate body `main` used to run inline, factored out so
    `tools/lte_candidate_pipeline.py` (docs/SURVEY.md §9V.9's clustering and
    weak-candidate dispatch) can call the exact same decode path rather than
    a reimplementation of it -- the same reason `best_capture` reuses
    `LtePssEvidenceCorrelator` instead of a second correlator pass.
    """
    if provenance is None:
        provenance = threshold_for(Technology.LTE).as_record()

    capture, det = best_capture(captures, centre_hz, sc, window_s)
    if capture is None:
        logger.warning("%.3f MHz: no capture holds it with %.2f MHz to spare",
                       centre_hz / 1e6, MIN_CLEARANCE_HZ / 1e6)
        return {"centre_hz": centre_hz, "outcome": "no_capture",
                "threshold": provenance}

    iq, fs, actual = sc.load_window(Path(capture["meta_path"]), window_s)
    iq, tune = align_centre(iq, fs, actual)
    # Mix the candidate to DC at the capture's own rate. Decimating
    # first is what the first version did and it cost every decode --
    # see FALLBACK_DECODE_RATE_HZ's note.
    if fs in LTE_SAMPLE_RATES_HZ:
        decode_rate = fs
        t = np.arange(len(iq), dtype=np.float64) / fs
        baseband = (
            iq * np.exp(-2j * np.pi * (centre_hz - tune) * t)
        ).astype(np.complex64)
    else:
        decode_rate = FALLBACK_DECODE_RATE_HZ
        try:
            baseband = Subband(iq, fs).extract(centre_hz - tune, decode_rate)
        except ValueError as exc:
            logger.warning("%.3f MHz: %s", centre_hz / 1e6, exc)
            return {"centre_hz": centre_hz, "outcome": "off_grid",
                    "error": str(exc), "threshold": provenance}

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cellscan-decode-") as tmp:
        data_path = Path(tmp) / f"cand_{int(centre_hz)}.sigmf-data"
        baseband.astype(np.complex64).tofile(data_path)
        try:
            text = run_srsue(data_path, decode_rate,
                             timeout_s=timeout_s,
                             stop_markers=STOP_MARKERS)
        except Exception as exc:                          # noqa: BLE001
            logger.error("%.3f MHz: srsue failed: %s", centre_hz / 1e6, exc)
            return {"centre_hz": centre_hz, "outcome": "srsue_error",
                    "error": str(exc), "threshold": provenance}
    elapsed = time.monotonic() - started
    cell = parse_found_cell(text)

    tier = candidate_tier(det.best_ptf_db, det.margin_db, det.fold_period_ms) if det else None
    row = {
        "centre_hz": centre_hz,
        "capture_id": capture["capture_id"],
        "tune_hz": capture["tune_hz"],
        "capture_rate_hz": capture["sample_rate_hz"],
        "decode_rate_hz": decode_rate,
        "window_s": window_s,
        "elapsed_s": round(elapsed, 1),
        "outcome": "cell_found" if cell else "no_cell",
        "pci": getattr(cell, "pci", None) if cell else None,
        "n_prb": getattr(cell, "prb", None) if cell else None,
        "detector_peak_to_floor_db": det.best_ptf_db if det else None,
        "detector_surrogate_margin_db": det.margin_db if det else None,
        # The raw single-window argmax -- kept for continuity with earlier
        # records, and because it is what `LtePssCorrelator.analyse`'s
        # `best_n_id_2` (the production classifier's field) reports too.
        "detector_n_id_2": det.best_n_id_2 if det else None,
        # docs/SURVEY.md §9V: the per-occasion plurality (`resolve_n_id_2`),
        # which is what the PCI-agreement check below is measured against.
        "detector_n_id_2_resolved": det.resolved_n_id_2 if det else None,
        "detector_n_id_2_votes": list(det.n_id_2_votes) if det else None,
        "detector_fold_period_ms": det.fold_period_ms if det else None,
        "detector_tier": tier,
        "detector_fires": (tier == "normal") if det else None,
        # Recorded on every result, per the stage's requirement.
        "threshold": provenance,
    }
    # The check no correlation score can imitate: PCI mod 3 must equal the
    # N_ID^(2) the detector selected. TS 36.211 §6.11: PCI = 3*N_ID^(1) +
    # N_ID^(2). Measured against the resolved (per-occasion plurality)
    # value, not the raw argmax -- docs/SURVEY.md §9.6 found the argmax
    # disagrees with decoded PCI observations while the
    # plurality does not.
    if row["pci"] is not None and row["detector_n_id_2_resolved"] is not None:
        row["pci_mod_3"] = row["pci"] % 3
        row["n_id_2_agrees"] = (
            (row["pci"] % 3) == row["detector_n_id_2_resolved"]
        )
    logger.info(
        "%.3f MHz [%s]: %s%s  (detector %+.2f dB, N_ID2=%s/%s) in %.0f s",
        centre_hz / 1e6, capture["capture_id"], row["outcome"],
        f" PCI {row['pci']} ({row['n_prb']} PRB)" if cell else "",
        row["detector_surrogate_margin_db"] or float("nan"),
        row["detector_n_id_2"], row["detector_n_id_2_resolved"], elapsed,
    )
    return row


def load_manifest(session_dir: Path) -> tuple[Path, dict]:
    """The captures manifest, from either a Stage C root or its `classify/`
    subdirectory -- `tools/lte_statistic_bakeoff.py`'s own `_session_paths`
    resolves the same ambiguity the same way."""
    base = session_dir
    if not (base / "manifest.json").is_file():
        base = session_dir / "classify"
    manifest = json.loads((base / "manifest.json").read_text())
    return base, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--candidates", type=float, nargs="+", required=True)
    parser.add_argument("--window-s", type=float, default=None,
                        help="seconds of the capture to hand srsue; default is "
                             "the whole retained dwell")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--timeout-s", type=float, default=TIMEOUT_S,
                        help="a successful cell search returns in ~1 s; this "
                             "bounds the failures")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    sc = _load_survey_classify()
    base, manifest = load_manifest(args.session_dir)
    captures = manifest["captures"]
    dwell_s = manifest.get("dwell_s", 0.25)
    window_s = args.window_s or dwell_s

    provenance = threshold_for(Technology.LTE).as_record()
    output = args.output or (base / "lte_candidate_decode.jsonl")

    rows = [
        decode_candidate(centre_hz, captures, sc, window_s,
                         timeout_s=args.timeout_s, provenance=provenance)
        for centre_hz in args.candidates
    ]

    with output.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    found = sum(1 for r in rows if r.get("outcome") == "cell_found")
    logger.info("%d/%d candidates produced a cell -> %s", found, len(rows), output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
