#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Extract and score LTE PSS evidence for a statistic comparison.

Offline: reads retained IQ and existing score files. Evidence and control-grid
subcommands process the supplied session. The ceiling subcommand also needs
operator-supplied frequencies for a synthetic and captured signal.

Example:
    python tools/lte_statistic_bakeoff.py evidence --session-dir survey_out/SESSION
    python tools/lte_statistic_bakeoff.py control-grid --session-dir survey_out/SESSION
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cellscan.survey.classify import ANALYSIS_WINDOW_S, align_centre
from cellscan.survey.lte_pss import (
    CORRELATION_RATE_HZ,
    PSS_GRID_SUBCARRIERS,
    synthesise_pss_train,
)
from cellscan.survey.lte_statistics import LtePssEvidenceCorrelator

logger = logging.getLogger("cellscan.survey.lte_bakeoff")

_REPO_ROOT = Path(__file__).resolve().parents[1]

# The LTE PSS correlator's own band: 128 subcarriers of 15 kHz, TS 36.211
# §6.11.1.2 plus `lte_pss.PSS_GRID_SUBCARRIERS`. A test centre must have this
# whole band inside the capture's usable passband or the correlator is reading
# the anti-alias skirt -- which is exactly the defect
# `SURVEY_GAP_ANALYSIS.md` §9.3 diagnosed at 763.000 MHz.
PSS_BAND_HZ = PSS_GRID_SUBCARRIERS * 15_000.0

# TS 36.101 §5.7.3: the E-UTRA channel raster is 100 kHz.
EARFCN_RASTER_HZ = 100_000.0

# `targeted.py` places DC at least this far above the block. Test centres are
# kept this far clear of the capture's own DC spur for the same reason.
DC_GUARD_HZ = 500_000.0


def _load_survey_classify():
    """`tools/survey_classify.py`'s capture reader, reused rather than copied.

    It carries CLAUDE.md rule 3's gate -- rate verified, quality passed, no
    dropped samples -- and re-implementing that here would be a second place
    for it to drift.
    """
    spec = importlib.util.spec_from_file_location(
        "_survey_classify", _REPO_ROOT / "tools" / "survey_classify.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_survey_classify"] = module
    spec.loader.exec_module(module)
    return module


def _session_paths(
    session_dir: Path, *, need_scores: bool = True
) -> tuple[Path, Path | None]:
    """(manifest, scores) for a Stage C, Stage F or terminated session.

    Stage C wrote them at the session root; Stage F's live runs put the
    classification pass under `classify/`. The terminated control
    (`tools/survey_terminated_iq.py`) has a manifest and no `scores.jsonl` at
    all, because Stage B never proposed a hypothesis there -- nothing is
    transmitting, which is the point of it -- so `control-grid` asks for the
    manifest alone.
    """
    for base in (session_dir, session_dir / "classify"):
        if not (base / "manifest.json").is_file():
            continue
        scores = base / "scores.jsonl"
        if scores.is_file():
            return base / "manifest.json", scores
        if not need_scores:
            return base / "manifest.json", None
    what = "manifest.json + scores.jsonl" if need_scores else "manifest.json"
    raise SystemExit(f"{session_dir}: no {what} (or classify/)")


def lte_tests(scores_path: Path) -> dict[int, list[float]]:
    """Every (capture index -> centres) pair that already carries an LTE score."""
    out: dict[int, list[float]] = {}
    with scores_path.open() as fh:
        for line in fh:
            row = json.loads(line)
            if any(s["technology"] == "lte" for s in row["scores"]):
                out.setdefault(row["capture_index"], []).append(row["centre_hz"])
    return {k: sorted(set(v)) for k, v in out.items()}


def run_evidence(args: argparse.Namespace) -> int:
    sc = _load_survey_classify()
    manifest_path, scores_path = _session_paths(args.session_dir)
    manifest = json.loads(manifest_path.read_text())
    captures = {c["index"]: c for c in manifest["captures"]}
    plan = lte_tests(scores_path)

    output = args.output or (manifest_path.parent / "lte_evidence.jsonl")
    total = sum(len(v) for v in plan.values())
    logger.info("%d LTE tests over %d captures -> %s", total, len(plan), output)

    started = time.monotonic()
    done = 0
    with output.open("w") as fh:
        for index in sorted(plan):
            capture = captures[index]
            if capture.get("error") or not capture.get("meta_path"):
                logger.warning("capture %d has no data", index)
                continue
            iq, fs, actual = sc.load_window(Path(capture["meta_path"]), args.window_s)
            iq, centre = align_centre(iq, fs, actual)
            corr = LtePssEvidenceCorrelator(iq, fs)
            t0 = time.monotonic()
            n_here = 0
            for freq in plan[index]:
                ev = corr.evidence(freq, centre, args.window_s)
                if ev is None:
                    continue
                row = asdict(ev)
                row["capture_index"] = index
                row["capture_id"] = capture["capture_id"]
                row["tune_hz"] = capture["tune_hz"]
                row["capture_rate_hz"] = capture["sample_rate_hz"]
                row["block_low_hz"] = capture["block_low_hz"]
                row["block_high_hz"] = capture["block_high_hz"]
                fh.write(json.dumps(row) + "\n")
                n_here += 1
            done += n_here
            elapsed = time.monotonic() - t0
            logger.info(
                "capture %d: %d tests, %.1f s (%.3f s/test) [%d/%d]",
                index, n_here, elapsed,
                elapsed / max(n_here, 1), done, total,
            )
    logger.info("%d evidence rows in %.1f s (%.3f s/test)",
                done, time.monotonic() - started,
                (time.monotonic() - started) / max(done, 1))
    return 0


def control_grid_centres(capture: dict) -> list[float]:
    """EARFCN-raster centres whose whole PSS band fits the control's passband.

    The empty-spectrum control is one capture, so §9.0's negative population
    would be one test unless the *same IQ* is offered more centres. Every
    centre here sees the same receiver, the same ripple and the same noise as
    the single control test §4.5 reports, and none of them is near anything
    that transmits -- which is what makes them usable for deriving a gate.

    Excluded, for the reasons `targeted.py` and docs/SURVEY.md §1.5 give:
    anything within `DC_GUARD_HZ` of the capture's own DC spur, and anything
    whose PSS band would reach outside the declared usable passband into the
    uncharacterised anti-alias skirt.
    """
    tune = capture["tune_hz"]
    half = capture["passband_hz"] / 2.0
    guard = PSS_BAND_HZ / 2.0
    low, high = tune - half + guard, tune + half - guard
    first = int(np.ceil(low / EARFCN_RASTER_HZ))
    last = int(np.floor(high / EARFCN_RASTER_HZ))
    return [
        f
        for i in range(first, last + 1)
        for f in (i * EARFCN_RASTER_HZ,)
        if abs(f - tune) >= DC_GUARD_HZ + guard
    ]


def run_control_grid(args: argparse.Namespace) -> int:
    sc = _load_survey_classify()
    manifest_path, _ = _session_paths(args.session_dir, need_scores=False)
    manifest = json.loads(manifest_path.read_text())
    controls = [c for c in manifest["captures"] if c["kind"] != "block"]
    if args.tiles:
        wanted = {int(x) for x in args.tiles.split(",")}
        controls = [c for c in controls if c["index"] in wanted]
    if not controls:
        raise SystemExit(f"{args.session_dir}: no control capture in the manifest")

    output = args.output or (manifest_path.parent / "lte_control_grid.jsonl")
    n = 0
    with output.open("w") as fh:
        for capture in controls:
            iq, fs, actual = sc.load_window(Path(capture["meta_path"]), args.window_s)
            iq, centre = align_centre(iq, fs, actual)
            corr = LtePssEvidenceCorrelator(iq, fs)
            centres = control_grid_centres(capture)
            logger.info("control %s: %d grid centres over %.2f MHz of passband",
                        capture["capture_id"], len(centres),
                        capture["passband_hz"] / 1e6)
            for freq in centres:
                ev = corr.evidence(freq, centre, args.window_s)
                if ev is None:
                    continue
                row = asdict(ev)
                row["capture_index"] = capture["index"]
                row["capture_id"] = capture["capture_id"]
                row["tune_hz"] = capture["tune_hz"]
                row["capture_rate_hz"] = capture["sample_rate_hz"]
                fh.write(json.dumps(row) + "\n")
                n += 1
    logger.info("%d control-grid evidence rows -> %s", n, output)
    return 0


# ---------------------------------------------------------------------------
# The ceiling test, both ways
# ---------------------------------------------------------------------------

# Sweep levels used to compare synthetic injection with a captured signal.
CEILING_INJECTION_DB = (-45.0, -40.0, -36.0, -32.0, -28.0, -24.0, -20.0,
                        -12.0, -6.0, 0.0, 10.0, 20.0, 30.0)
CEILING_SCALE_DB = (-24.0, -20.0, -16.0, -12.0, -9.0, -6.0, -3.0, 0.0,
                    3.0, 6.0, 12.0, 20.0, 30.0, 40.0)

def run_ceiling(args: argparse.Namespace) -> int:
    if args.synthetic_site_hz is None or args.real_site_hz is None:
        raise SystemExit("ceiling requires --synthetic-site-hz and --real-site-hz")
    synthetic_site_hz = args.synthetic_site_hz
    real_site_hz = args.real_site_hz
    sc = _load_survey_classify()
    manifest_path, scores_path = _session_paths(args.session_dir)
    manifest = json.loads(manifest_path.read_text())
    captures = {c["index"]: c for c in manifest["captures"]}
    plan = lte_tests(scores_path)
    where = {}
    for index, centres in plan.items():
        for site in (synthetic_site_hz, real_site_hz):
            if any(abs(f - site) < 1.0 for f in centres) and site not in where:
                where[site] = index
    for site in (synthetic_site_hz, real_site_hz):
        if site not in where:
            raise SystemExit(f"{site/1e6:.3f} MHz is not in this session's LTE tests")

    output = args.output or (manifest_path.parent / "lte_ceiling.jsonl")
    rows: list[dict] = []

    # -- (a) synthetic injection, docs/SURVEY.md §4.6's own construction.
    capture = captures[where[synthetic_site_hz]]
    iq, fs, actual = sc.load_window(Path(capture["meta_path"]), args.window_s)
    iq, centre = align_centre(iq, fs, actual)
    rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
    clean = synthesise_pss_train(
        len(iq), fs, synthetic_site_hz - centre, n_id_2=0, snr_db=60.0,
        rng=np.random.default_rng(20260829),
    )
    # Noise-free: the injection level is set here, not by the synthesiser's
    # own SNR, so the sweep is over injected *level* exactly as §4.6's is.
    clean = clean - np.mean(clean)
    clean_rms = float(np.sqrt(np.mean(np.abs(clean) ** 2)))
    for level_db in CEILING_INJECTION_DB:
        scale = rms * (10.0 ** (level_db / 20.0)) / clean_rms
        mix = (iq + (clean * scale).astype(np.complex64)).astype(np.complex64)
        ev = LtePssEvidenceCorrelator(mix, fs).evidence(
            synthetic_site_hz, centre, args.window_s
        )
        row = asdict(ev)
        row.update(kind="synthetic_injection", level_db=level_db,
                   site_hz=synthetic_site_hz, capture_id=capture["capture_id"])
        rows.append(row)
        logger.info("synthetic %+6.1f dB: ptf %6.2f  S0 %+6.2f  S1 %+6.2f",
                    level_db, ev.best_ptf_db,
                    ev.best_ptf_db - ev.surrogate_best_db,
                    ev.best_root_ptf_db - ev.second_root_ptf_db)

    # -- (b) a real carrier's capture, scaled. The carrier and its own noise
    #    scale together, so this measures how each statistic responds to a
    #    real channel's coherence rather than to a channel-free one.
    capture = captures[where[real_site_hz]]
    iq, fs, actual = sc.load_window(Path(capture["meta_path"]), args.window_s)
    iq, centre = align_centre(iq, fs, actual)
    # Scaling the whole capture is a no-op for every scale-invariant statistic
    # here, so the carrier is scaled *against a fixed noise floor*: the
    # capture's own out-of-band noise, re-drawn at the measured level, is what
    # the carrier is raised and lowered relative to.
    noise_rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
    rng = np.random.default_rng(20260829)
    added = (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))
    added = (added * (noise_rms / np.sqrt(2.0))).astype(np.complex64)
    for level_db in CEILING_SCALE_DB:
        gain = 10.0 ** (level_db / 20.0)
        mix = ((iq * gain) + added).astype(np.complex64)
        ev = LtePssEvidenceCorrelator(mix, fs).evidence(
            real_site_hz, centre, args.window_s
        )
        row = asdict(ev)
        row.update(kind="real_scaled", level_db=level_db,
                   site_hz=real_site_hz, capture_id=capture["capture_id"])
        rows.append(row)
        logger.info("real     %+6.1f dB: ptf %6.2f  S0 %+6.2f  S1 %+6.2f",
                    level_db, ev.best_ptf_db,
                    ev.best_ptf_db - ev.surrogate_best_db,
                    ev.best_root_ptf_db - ev.second_root_ptf_db)

    with output.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    logger.info("%d ceiling rows -> %s", len(rows), output)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evidence", "control-grid", "ceiling"))
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--window-s", type=float, default=ANALYSIS_WINDOW_S,
                        help="analysis window; the bake-off's is Stage C's own "
                             "100 ms, and every statistic sees the same one")
    parser.add_argument("--synthetic-site-hz", type=float, default=None,
                        help="ceiling test synthetic injection frequency")
    parser.add_argument("--real-site-hz", type=float, default=None,
                        help="ceiling test captured-signal frequency")
    parser.add_argument("--tiles", default=None,
                        help="control-grid only: comma-separated capture "
                             "indices, so a 28-tile terminated control can be "
                             "split across workers")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return {
        "evidence": run_evidence,
        "control-grid": run_control_grid,
        "ceiling": run_ceiling,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
