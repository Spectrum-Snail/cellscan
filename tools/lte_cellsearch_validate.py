#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate LTE cell-search results against supplied truth data.

The tool reads retained capture metadata, decoder observations, and truth rows.
It writes all generated files under --out-dir.

Example:
    python tools/lte_cellsearch_validate.py recall --out-dir OUT --sweeps SESSION_A SESSION_B
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from cellscan.capture.sigmf import read_capture_result  # noqa: E402
from cellscan.model.arfcn import bands_containing_hz  # noqa: E402
from cellscan.model.lte_constants import EARFCN_STEP_HZ  # noqa: E402
from cellscan.survey.hypotheses import (  # noqa: E402
    Technology,
    blocks_from_jsonl,
    hypotheses_for_blocks,
    stitch_blocks,
)
from cellscan.survey.targeted import productive_blocks  # noqa: E402
from cellscan.survey.lte_cellsearch import (  # noqa: E402
    FILTER_PASSBAND_EDGE_HZ,
    CentreResult,
    ScanJob,
    scan_capture,
    scan_jobs,
)
from cellscan.survey.targeted import passband_hz  # noqa: E402
from tools.survey_classify import KNOWN_CARRIERS_HZ, NEGATIVE_CONTROLS_HZ  # noqa: E402
from tools.survey_truth_compare import (  # noqa: E402
    TOLERANCE_HZ,
    TruthRow,
    load_truth_csv,
    truth_carriers,
)

logger = logging.getLogger("cellscan.tools.lte_cellsearch_validate")

LTE_IQ_DIR = _REPO / "ota_dataset" / "raw_iq" / "lte"
SANITY_WINDOW_S = 0.5


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _near_truth(freq_hz: float, truth: list[TruthRow], tol_hz: float) -> list[TruthRow]:
    return [t for t in truth if abs(t.centre_hz - freq_hz) <= tol_hz]


# ---------------------------------------------------------------------------
# sanity
# ---------------------------------------------------------------------------


def cmd_sanity(args: argparse.Namespace) -> int:
    truth = [t for t in load_truth_csv(args.truth_csv) if t.technology == "lte"]
    tol = TOLERANCE_HZ["lte"]
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    rows: list[dict[str, Any]] = []
    for meta in sorted(LTE_IQ_DIR.glob("*.sigmf-meta")):
        raw = json.loads(meta.read_text())
        freq = float(raw["captures"][0]["core:frequency"])
        near = _near_truth(freq, truth, tol)
        if not near:
            continue
        data = meta.with_suffix(".sigmf-data")
        obs = conn.execute(
            "SELECT pci, confidence, extra FROM observations WHERE source = ?",
            (f"sigmf:{meta.stem}",),
        ).fetchall()
        srsue = [
            {"pci": o["pci"], "n_rb": json.loads(o["extra"]).get("dl_prb"),
             "confidence": o["confidence"]}
            for o in obs
        ]
        row: dict[str, Any] = {
            "capture": meta.stem, "centre_hz": freq,
            "netmonster": [{"centre_hz": t.centre_hz, "pci": t.pci, "status": t.decode_status} for t in near],
            "srsue": srsue, "iq_on_disk": data.is_file(),
        }
        if not data.is_file():
            row["verdict"] = "iq_deleted"
            rows.append(row)
            continue
        if not srsue or all(s["pci"] is None for s in srsue):
            row["verdict"] = "no_srsue_found_cell_to_compare"
        result = scan_capture(meta, [freq], window_s=SANITY_WINDOW_S)[0]
        row["cellsearch"] = result.as_record()
        expected = {(s["pci"], s["n_rb"]) for s in srsue if s["pci"] is not None}
        found = {
            "confirmed": {(c.pci, c.n_rb) for c in result.cells},
            "single_crc": {(c.pci, (c.first_crc_pass or {}).get("n_rb"))
                           for c in result.candidates if c.crc_passes},
        }
        row["found"] = {g: sorted(v) for g, v in found.items()}
        if "verdict" not in row:
            row["verdict"] = {}
            for gate, cells in found.items():
                if result.error:
                    row["verdict"][gate] = "helper_error"
                elif expected & cells:
                    row["verdict"][gate] = "match"
                elif cells:
                    row["verdict"][gate] = "mismatch"
                else:
                    row["verdict"][gate] = "no_mib"
        rows.append(row)
        logger.info("%s: srsue %s, cellsearch %s -> %s", meta.stem,
                    sorted(expected), row["found"], row["verdict"])
    conn.close()
    _write_jsonl(args.out_dir / "sanity.jsonl", rows)
    counts = defaultdict(int)
    for r in rows:
        counts[json.dumps(r["verdict"], sort_keys=True)] += 1
    print(f"sanity: {len(rows)} captures at NetMonster LTE frequencies:")
    for verdict, n in sorted(counts.items()):
        print(f"  {n:3d} x {verdict}")
    for r in rows:
        if not r["iq_on_disk"]:
            continue
        print(f"  {r['capture']:45s} {r['centre_hz'] / 1e6:9.3f} MHz  srsue={[(s['pci'], s['n_rb']) for s in r['srsue']]}"
              f"  cellsearch={r.get('found')}  {r['verdict']}")
    return 0


# ---------------------------------------------------------------------------
# sweep plumbing shared by negative and recall
# ---------------------------------------------------------------------------


def _usable_captures(sweep_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((sweep_dir / "classify" / "manifest.json").read_text())
    out = []
    for c in manifest["captures"]:
        if c.get("error") or not c.get("meta_path") or not c.get("quality_passed", True):
            logger.warning("%s capture %s unusable: %s", sweep_dir.name, c["index"],
                           c.get("error") or c.get("rejection_reason"))
            continue
        out.append(c)
    return out


def _raster_across_passband(capture: dict[str, Any]) -> list[float]:
    """Every 100 kHz point whose PBCH band sits inside the usable passband."""
    half = passband_hz(capture["sample_rate_hz"]) / 2.0 - FILTER_PASSBAND_EDGE_HZ
    lo = np.ceil((capture["tune_hz"] - half) / EARFCN_STEP_HZ) * EARFCN_STEP_HZ
    hi = np.floor((capture["tune_hz"] + half) / EARFCN_STEP_HZ) * EARFCN_STEP_HZ
    return [float(f) for f in np.arange(lo, hi + 1.0, EARFCN_STEP_HZ)]


def passband_lte_jobs(sweep_dir: Path) -> list[ScanJob]:
    """Every legal EARFCN across each retained block capture's usable passband.

    Independent of Stage B: separates "Stage B never proposed this centre"
    (a coverage question) from "the search ran there and found nothing" (a
    detector question) on sweeps whose blocks predate dilation (dd00388).
    """
    jobs = []
    for c in _usable_captures(sweep_dir):
        if c["kind"] != "block":
            continue
        centres = [f for f in _raster_across_passband(c) if bands_containing_hz(f)]
        if centres:
            jobs.append(ScanJob(meta_path=c["meta_path"], centres_hz=tuple(centres),
                                capture_index=c["index"], capture_id=c["capture_id"]))
    return jobs


def stage_c_lte_jobs(sweep_dir: Path) -> list[ScanJob]:
    """The LTE centres tools/survey_classify.py::classify_capture tests, per capture."""
    blocks = stitch_blocks(blocks_from_jsonl(sweep_dir / "masks" / "blocks.jsonl"))
    per_block = hypotheses_for_blocks(blocks)
    productive = productive_blocks(blocks, per_block)
    extra = sorted(set(KNOWN_CARRIERS_HZ) | set(NEGATIVE_CONTROLS_HZ))
    jobs = []
    for c in _usable_captures(sweep_dir):
        hyps = productive[c["index"]][1] if c["kind"] == "block" else []
        centres = {round(h.centre_hz, 3) for h in hyps if h.technology is Technology.LTE}
        centres |= {
            round(float(f), 3) for f in extra
            if c["block_low_hz"] - 1e6 <= f <= c["block_high_hz"] + 1e6
        }
        if centres:
            jobs.append(ScanJob(meta_path=c["meta_path"], centres_hz=tuple(sorted(centres)),
                                capture_index=c["index"], capture_id=c["capture_id"]))
    return jobs


# ---------------------------------------------------------------------------
# negative
# ---------------------------------------------------------------------------


def cmd_negative(args: argparse.Namespace) -> int:
    jobs: list[tuple[str, ScanJob]] = []
    for sweep in args.sweeps:
        for c in _usable_captures(args.survey_out / sweep):
            if c["kind"] == "control_empty":
                jobs.append((f"{sweep}:control_empty", ScanJob(
                    meta_path=c["meta_path"], centres_hz=tuple(_raster_across_passband(c)),
                    capture_index=c["index"], capture_id=c["capture_id"])))
    term_manifest = json.loads((args.terminated_dir / "manifest.json").read_text())
    term_entries = term_manifest.get("captures") or term_manifest.get("tiles") or []
    for entry in term_entries:
        meta = entry.get("meta_path")
        if not meta or not Path(meta).is_file() or not Path(meta).with_suffix(".sigmf-data").is_file():
            continue
        result = read_capture_result(Path(meta))
        fs, centre = float(result.actual_rate_hz), float(result.actual_centre_hz)
        half = passband_hz(fs) / 2.0 - FILTER_PASSBAND_EDGE_HZ
        centres = np.arange(np.ceil((centre - half) / args.term_stride_hz) * args.term_stride_hz,
                            centre + half, args.term_stride_hz)
        jobs.append(("terminated-control", ScanJob(meta_path=meta, centres_hz=tuple(float(f) for f in centres),
                                            capture_id=Path(meta).stem)))
    started = time.monotonic()
    results = scan_jobs([j for _, j in jobs], workers=args.workers, window_s=args.window_s)
    elapsed = time.monotonic() - started
    by_capture: dict[str, list[CentreResult]] = defaultdict(list)
    for r in results:
        by_capture[r.capture_id].append(r)
    rows, total_centres, total_mib, total_peaks, errors, total_single = [], 0, 0, 0, 0, 0
    for label, job in jobs:
        rs = by_capture[job.capture_id]
        mib = [(r.centre_hz, c.pci, c.n_rb) for r in rs for c in r.cells]
        single = [(r.centre_hz, c.pci, (c.first_crc_pass or {}).get("n_rb")) for r in rs for c in r.candidates if c.crc_passes]
        peaks = sum(len(r.candidates) for r in rs)
        errs = sum(1 for r in rs if r.error)
        total_centres += len(rs)
        total_mib += len(mib)
        total_peaks += peaks
        errors += errs
        total_single += len(single)
        rows.append({"population": label, "capture_id": job.capture_id, "centres": len(rs),
                     "pss_peaks": peaks, "mib_found": mib, "single_crc_passes": single, "errors": errs})
    _write_jsonl(args.out_dir / "negative.jsonl", rows)
    _write_jsonl(args.out_dir / "negative_centres.jsonl", [r.as_record() for r in results])
    print(f"negative: {len(jobs)} captures, {total_centres} centres, {total_peaks} PSS peaks "
          f"handed to the MIB stage, {total_mib} confirmed MIBs, {total_single} single CRC passes, "
          f"{errors} helper errors, "
          f"{elapsed:.1f} s wall with {args.workers} workers")
    for row in rows:
        flag = "  <-- MIB" if row["mib_found"] else ""
        print(f"  {row['population']:40s} {row['capture_id']:40s} centres={row['centres']:4d} "
              f"peaks={row['pss_peaks']:4d} mib={row['mib_found']} single_crc={row['single_crc_passes']}{flag}")
    return 0 if total_mib == 0 else 1


# ---------------------------------------------------------------------------
# recall
# ---------------------------------------------------------------------------


# The two gates compared. "confirmed" is the helper's mib_found (two
# consistent CRC passes) and is what Stage C uses; "single_crc" is the first
# CRC pass alone, measured so the cost of confirmation is visible.
GATES = ("confirmed", "single_crc")


def _cells_for_gate(results: list[CentreResult], gate: str) -> list[tuple[CentreResult, int, int | None]]:
    out = []
    for r in results:
        for c in r.candidates:
            if gate == "confirmed" and c.mib_found:
                out.append((r, c.pci, c.n_rb))
            elif gate == "single_crc" and c.crc_passes > 0:
                out.append((r, c.pci, (c.first_crc_pass or {}).get("n_rb")))
    return out


def _failure_reason(truth: TruthRow, results: list[CentreResult], tol_hz: float) -> dict[str, Any]:
    """Why a truth carrier was not recalled, from what was actually scanned."""
    near = [r for r in results if abs(r.centre_hz - truth.centre_hz) <= tol_hz]
    if not near:
        return {"reason": "no_centre_scanned",
                "detail": "no Stage B LTE hypothesis within tolerance in any retained capture"}
    exact = [r for r in near if abs(r.centre_hz - truth.centre_hz) < 1.0] or near
    if all(r.error for r in exact):
        return {"reason": "helper_error", "detail": [r.error for r in exact]}
    detail = [
        {"capture": r.capture_id, "centre_mhz": r.centre_hz / 1e6, "rate_msps": (r.input_rate_hz or 0) / 1e6,
         "offset_mhz": round((r.offset_hz or 0) / 1e6, 3), "window_s": r.window_s, "clipped": r.passband_clipped,
         "peaks": [(c.pci, round(c.psr, 2), c.crc_passes, c.mib_attempts) for c in r.candidates]}
        for r in exact
    ]
    if not any(r.candidates for r in exact):
        return {"reason": "no_pss_peak", "detail": detail}
    if any(c.crc_passes for r in exact for c in r.candidates):
        return {"reason": "single_crc_pass_not_confirmed", "detail": detail}
    return {"reason": "pss_peak_but_no_crc_pass", "detail": detail}


def score_gate(results: list[CentreResult], gate: str, identity: list[TruthRow],
               every: list[TruthRow], tol: float) -> dict[str, Any]:
    found = _cells_for_gate(results, gate)
    recalled, missed = [], []
    for t in identity:
        hits = sorted({(r.centre_hz, pci, n_rb) for r, pci, n_rb in found if abs(r.centre_hz - t.centre_hz) <= tol})
        if hits:
            recalled.append({"truth_centre_hz": t.centre_hz, "netmonster_pci": t.pci, "cells": hits,
                             "netmonster_pci_among_them": t.pci in {h[1] for h in hits}})
        else:
            missed.append({"truth_centre_hz": t.centre_hz, "netmonster_pci": t.pci,
                           **_failure_reason(t, results, tol)})
    outside = sorted({(r.centre_hz, pci, n_rb, r.capture_id) for r, pci, n_rb in found
                      if not _near_truth(r.centre_hz, every, tol)})
    return {"gate": gate, "recall": f"{len(recalled)}/{len(identity)}", "n_recalled": len(recalled),
            "recalled": recalled, "missed": missed, "detections_outside_netmonster": outside}


def cmd_recall(args: argparse.Namespace) -> int:
    truth_all = [t for t in load_truth_csv(args.truth_csv) if t.technology == "lte"]
    identity = truth_carriers(truth_all, "lte", decoded_only=True)
    every = truth_carriers(truth_all, "lte", decoded_only=False)
    tol = TOLERANCE_HZ["lte"]
    exit_code = 0
    for sweep in args.sweeps:
        sweep_dir = args.survey_out / sweep
        jobs = stage_c_lte_jobs(sweep_dir) if args.centres == "stageb" else passband_lte_jobs(sweep_dir)
        n_centres = sum(len(j.centres_hz) for j in jobs)
        logger.info("%s: %d captures, %d LTE centres, %d workers", sweep, len(jobs), n_centres, args.workers)
        started = time.monotonic()
        results = scan_jobs(jobs, workers=args.workers, window_s=args.window_s)
        elapsed = time.monotonic() - started
        tag = f"recall_{args.centres}_{sweep}"
        _write_jsonl(args.out_dir / f"{tag}.jsonl", [r.as_record() for r in results])
        errors = [r for r in results if r.error]
        summary = {
            "sweep": sweep, "centre_set": args.centres, "captures": len(jobs), "centres": n_centres, "workers": args.workers,
            "window_s_requested": args.window_s, "wall_clock_s": round(elapsed, 1),
            "summed_per_centre_s": round(sum(r.elapsed_s or 0.0 for r in results), 1),
            "helper_errors": len(errors),
            "gates": {g: score_gate(results, g, identity, every, tol) for g in GATES},
        }
        (args.out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=str))

        print(f"\n== {sweep} [{args.centres} centres]: {n_centres} LTE centres in {len(jobs)} captures, {elapsed:.1f} s wall with "
              f"{args.workers} workers ({summary['summed_per_centre_s']} s summed per-centre), "
              f"{len(errors)} helper errors")
        for gate in GATES:
            g = summary["gates"][gate]
            print(f"-- gate {gate}: LTE recall vs NetMonster identity-bearing carriers {g['recall']}")
            for hit in g["recalled"]:
                note = "" if hit["netmonster_pci_among_them"] else f"  (NetMonster PCI {hit['netmonster_pci']} not among them)"
                cells = [(round(c / 1e6, 3), p, n) for c, p, n in hit["cells"]]
                print(f"  hit   {hit['truth_centre_hz'] / 1e6:9.3f} MHz  {cells}{note}")
            for miss in g["missed"]:
                print(f"  MISS  {miss['truth_centre_hz'] / 1e6:9.3f} MHz  NetMonster PCI {miss['netmonster_pci']}: "
                      f"{miss['reason']}  {miss['detail']}")
            outside = [(round(c / 1e6, 3), p, n, cap) for c, p, n, cap in g["detections_outside_netmonster"]]
            print(f"  cells outside every NetMonster LTE carrier (±{tol / 1e3:.0f} kHz): {outside or 'none'}")
        confirmed = summary["gates"]["confirmed"]
        if confirmed["n_recalled"] < args.min_recalled or confirmed["detections_outside_netmonster"]:
            exit_code = 1
    return exit_code


# ---------------------------------------------------------------------------
# scores -- judge live sweeps from their own Stage C output
# ---------------------------------------------------------------------------


def lte_cells_from_scores(rows: list[dict[str, Any]]) -> list[tuple[float, int, int | None]]:
    """(centre_hz, pci, n_rb) for every confirmed cell in a scores.jsonl."""
    out = []
    for row in rows:
        detail = row.get("detail") or {}
        if row.get("technology") != "lte" or detail.get("gate") != "pbch_crc":
            continue
        for cell in detail.get("cells", []):
            out.append((float(row["centre_hz"]), int(cell["pci"]), cell.get("n_rb")))
    return out


def cmd_scores(args: argparse.Namespace) -> int:
    """Live-sweep judgement (docs/LTE_CELLSEARCH.md §7): per sweep, recall of
    the identity-bearing NetMonster carriers from Stage C's own confirmed
    cells, every confirmed cell outside all NetMonster carriers, and the
    carrier set's agreement across the sweeps given."""
    truth_all = [t for t in load_truth_csv(args.truth_csv) if t.technology == "lte"]
    identity = truth_carriers(truth_all, "lte", decoded_only=True)
    every = truth_carriers(truth_all, "lte", decoded_only=False)
    tol = TOLERANCE_HZ["lte"]
    recalled_sets: dict[str, set[float]] = {}
    verdicts = {}
    for sweep in args.sweeps:
        path = args.survey_out / sweep / "classify" / "scores.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        cells = lte_cells_from_scores(rows)
        if not any((r.get("detail") or {}).get("gate") == "pbch_crc" for r in rows) and not cells:
            logger.warning("%s: no cell-search rows at all -- was this sweep run before D38?", sweep)
        recalled = {t.centre_hz for t in identity if any(abs(c - t.centre_hz) <= tol for c, _, _ in cells)}
        outside = sorted({(c, p, n) for c, p, n in cells if not _near_truth(c, every, tol)})
        recalled_sets[sweep] = recalled
        verdicts[sweep] = len(recalled) >= 12
        print(f"\n== {sweep}: LTE recall {len(recalled)}/{len(identity)} "
              f"({'PASS' if verdicts[sweep] else 'FAIL'} against >= 12/13)")
        for t in identity:
            got = sorted({(p, n) for c, p, n in cells if abs(c - t.centre_hz) <= tol})
            print(f"  {'hit ' if t.centre_hz in recalled else 'MISS'} {t.centre_hz / 1e6:9.3f} MHz  "
                  f"NetMonster PCI {t.pci}  cells {got}")
        print(f"  confirmed cells outside every NetMonster LTE carrier: "
              f"{[(round(c / 1e6, 3), p, n) for c, p, n in outside] or 'none'}")
    if len(recalled_sets) > 1:
        union = set().union(*recalled_sets.values())
        common = set.intersection(*recalled_sets.values())
        print(f"\ncarrier set across {len(recalled_sets)} sweeps: {len(common)} recalled in every sweep, "
              f"{len(union)} in at least one; differing: {sorted(f / 1e6 for f in union - common) or 'none'}")
        consistent = union == common
    else:
        consistent = True
    return 0 if all(verdicts.values()) and consistent else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("sanity", "negative", "recall", "scores"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sweeps", nargs="+", required=True,
                        help="sweep ids under --survey-out to evaluate")
    parser.add_argument("--survey-out", type=Path, default=_REPO / "survey_out")
    parser.add_argument("--truth-csv", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=_REPO / "cellscan_output.sqlite3")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--window-s", type=float, default=0.5)
    parser.add_argument("--term-stride-hz", type=float, default=1_000_000.0)
    parser.add_argument("--centres", choices=("stageb", "passband"), default="stageb",
                        help="recall: Stage B's LTE hypotheses (what Stage C runs), or every "
                        "legal EARFCN across each retained capture's usable passband")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--min-recalled", type=int, default=1, help="minimum recalled LTE reference carriers for a passing sweep")
    parser.add_argument("--terminated-dir", type=Path, help="terminated-input control directory for negative validation")
    args = parser.parse_args(argv)
    if args.command == "negative" and args.terminated_dir is None:
        parser.error("negative requires --terminated-dir")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    return {"sanity": cmd_sanity, "negative": cmd_negative, "recall": cmd_recall,
            "scores": cmd_scores}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
