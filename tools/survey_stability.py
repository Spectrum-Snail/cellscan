#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sweep-to-sweep stability analysis over existing survey records.

Pure measurement: no hardware, no store writes (the results store is opened
read-only), nothing under `survey_out/` is modified. Given N completed sweeps
it reports

1. **Repeatability per cell** -- every cell its own row (CLAUDE.md rule 11),
   its outcome in each sweep, a stability class, and whether it is a
   NetMonster truth cell.
2. **Where lost cells were lost** -- for every cell not decoded in every
   sweep, the stage at which it was absent (a: no Stage C evidence for it,
   b: Stage C evidence but never dispatched, c: dispatched but Stage E did
   not decode it) with the Stage C evidence metric the stored rows carry.
3. **Timing stability** -- wall clock, stage walls, serial radio time,
   worker-seconds, head-of-line and Stage E idle, disk and thermal figures,
   as min / max / mean / coefficient of variation across sweeps.
4. **A settings check** -- what the records say each sweep ran with; sweeps
   whose recorded settings differ are refused unless
   `--allow-mixed-settings`. What cannot be recovered is stated, not guessed.
5. **A verdict against gates** (PROVISIONAL defaults, `--gates` overrides).

Exit status: 0 only if every gate passes; 1 if a gate fails or could not be
evaluated; 2 if the sweeps were refused (mixed settings, incomplete, missing).

The exact-identity COUNT is reported but is deliberately not a default gate:
it moves by one or two on marginal cells independent of any code change (see
docs/STABILITY.md). The identity gate is expressed on the core set instead.

This tool measures sweep-to-sweep repeatability. It cannot tell RF change from
pipeline non-determinism: that needs the replay half (same IQ in, same result
out), which is a design note in docs/STABILITY.md and is not built.

Usage:
    python tools/survey_stability.py --sweep-ids A B C [--gates gates.json]
        [--json out.json] [--allow-mixed-settings] [--allow-incomplete]
        [--reference-core core.json] [--write-core core.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sqlite3
import statistics
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import survey_truth_compare as stc  # noqa: E402

logger = logging.getLogger("survey_stability")

DEFAULT_DB = REPO_ROOT / "cellscan_output.sqlite3"
DEFAULT_SURVEY_OUT = REPO_ROOT / "survey_out"

# --------------------------------------------------------------------------
# PROVISIONAL gate defaults. Starting values taken from the eight sweeps of
# 2026-10-02 .. 2026-10-05 (wall clocks 17-30 min, per-sweep carrier recall
# LTE 11-13/13, WCDMA 4-5/5, GSM 8-11/15). They are NOT validated thresholds;
# the operator sets them per campaign with --gates.
# --------------------------------------------------------------------------
DEFAULT_GATES: dict[str, Any] = {
    "max_wall_clock_s": 1800.0,            # PROVISIONAL: slowest recent sweep ~30 min incl. throttle
    "max_wall_clock_cv": 0.15,             # PROVISIONAL: coefficient of variation across sweeps
    "require_stage_c_coverage_complete": True,
    "min_carrier_recall": {"lte": 12, "wcdma": 4, "gsm": 6},  # PROVISIONAL
    "identity_core_min_sweeps_n_minus": 1,  # core must be decoded in >= N-1 of N sweeps
}

TECHNOLOGIES = stc.TECHNOLOGIES + ("nr",)
NR_TOLERANCE_HZ = 100_000.0  # this tool's own matching choice, as truth_compare's TOLERANCE_HZ
OUTCOME_RANK = {"decoded": 4, "partial": 3, "unverified": 2, "decode_failed": 1}
OUTCOME_ABBREV = {"decoded": "D", "partial": "P", "unverified": "U", "decode_failed": "F", None: "-"}
CLASS_STABLE = "stable"
CLASS_NEAR = "near-stable"
CLASS_INTERMITTENT = "intermittent"
CLASS_NEVER = "never-decoded-seen"
GUARD_CMD_TRUNCATION = 160   # guard_tasks.csv truncates cmd at this many characters (observed)
EXIT_OK, EXIT_GATES, EXIT_REFUSED = 0, 1, 2
STAGE_KEYS = {
    "stage0": ("psd", "stage_status.json"),
    "stageA": ("masks", "stage_status.json"),
    "stageC_capture": ("classify", "stage_status.json"),
    "stageC_classify": ("classify", "classify_stage_status.json"),
    "stageE_dispatch": ("classify", "dispatch_stage_status.json"),
}
NOT_RECORDED = "not recorded"
CORE_SCHEMA_VERSION = 1


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass
class FindingRow:
    technology: str
    centre_hz: float
    outcome: str
    pci: int | None
    cell_id: int | str | None
    confidence: str | None = None
    source: str | None = None
    surrogate_margin_db: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SweepData:
    sweep_id: str
    findings: list[FindingRow] = field(default_factory=list)
    truth_findings: list[stc.Finding] = field(default_factory=list)
    identity_findings: list[stc.IdentityFinding] = field(default_factory=list)
    scores: list[dict[str, Any]] | None = None       # None: scores.jsonl absent
    run: dict[str, Any] | None = None
    stages: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    timing_rows: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_done: list[str] | None = None
    manifest: dict[str, Any] | None = None           # dwell_s, gain ladder only
    guard_log: str | None = None
    guard_system: list[dict[str, str]] | None = None
    guard_cmds: list[str] = field(default_factory=list)
    preflight: dict[str, Any] | None = None
    timeline_events: list[dict[str, Any]] | None = None
    sweep_row: dict[str, Any] | None = None          # store `sweeps` row (fingerprint, location)
    missing: list[str] = field(default_factory=list)  # inputs that were not found


@dataclass
class CellTrack:
    technology: str
    centre_hz: float
    pci: int | None
    cell_id: int | str | None
    outcomes: dict[str, str | None]
    decoded_n: int = 0
    stability_class: str = ""
    truth: str = "not in truth"
    notes: list[str] = field(default_factory=list)

    @property
    def basis(self) -> str:
        if self.cell_id is not None:
            return "pci+cell_id" if self.pci is not None else "cell_id"
        return "pci/psc only" if self.pci is not None else "carrier only"

    def key(self) -> tuple[str, float, int | None, int | str | None]:
        return (self.technology, self.centre_hz, self.pci, self.cell_id)

    def label(self) -> str:
        pci_name = "psc" if self.technology == "wcdma" else "pci"
        parts = []
        if self.pci is not None:
            parts.append(f"{pci_name}={self.pci}")
        if self.cell_id is not None:
            cid = self.cell_id if isinstance(self.cell_id, str) else hex(self.cell_id)
            parts.append(f"cid={cid}")
        return " ".join(parts) or "(no identity)"


@dataclass
class LossAttribution:
    sweep_id: str
    outcome: str | None
    stage: str                 # a | b | c | undeterminable
    reason: str
    stage_c_evidence: dict[str, Any]
    stage_e: dict[str, Any]


# --------------------------------------------------------------------------
# Small pure helpers
# --------------------------------------------------------------------------


def tolerance_hz(technology: str) -> float:
    return stc.TOLERANCE_HZ.get(technology, NR_TOLERANCE_HZ)


def parse_utc(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def norm_cell_id(value: Any) -> int | str | None:
    return stc._norm_cell_id(value)


def value_stats(values: Iterable[float | None]) -> dict[str, Any]:
    """min / max / mean / coefficient of variation (sample standard deviation
    over the mean) of the values that are present. CV needs two values."""
    present = [float(v) for v in values if v is not None]
    if not present:
        return {"n": 0, "min": None, "max": None, "mean": None, "cv": None}
    mean = statistics.fmean(present)
    cv = None
    if len(present) >= 2 and mean != 0:
        cv = statistics.stdev(present) / mean
    return {"n": len(present), "min": min(present), "max": max(present), "mean": mean, "cv": cv}


def classify_stability(decoded_n: int, n_sweeps: int) -> str:
    if n_sweeps >= 1 and decoded_n == n_sweeps:
        return CLASS_STABLE
    if n_sweeps >= 2 and decoded_n == n_sweeps - 1:
        return CLASS_NEAR
    if decoded_n >= 1:
        return CLASS_INTERMITTENT
    return CLASS_NEVER


def best_outcome(outcomes: Iterable[str]) -> str | None:
    ranked = [o for o in outcomes if o in OUTCOME_RANK]
    return max(ranked, key=OUTCOME_RANK.__getitem__) if ranked else None


# --------------------------------------------------------------------------
# Part 1: cells and repeatability
# --------------------------------------------------------------------------


def build_tracks(
    findings_by_sweep: dict[str, list[FindingRow]], sweep_ids: list[str]
) -> list[CellTrack]:
    """One track per cell. Full-identity rows (cell identity present) define
    cells keyed (technology, carrier, PCI/PSC, cell identity). A row lacking
    part of the identity (a `partial`) joins the single full cell it is
    compatible with on that carrier; where it is compatible with none it is
    its own track, shown on its PCI/PSC (or as carrier-only); where it is
    compatible with several it stays its own track and is flagged ambiguous
    (never guessed onto one of them -- rule 8)."""
    full: dict[tuple, dict[str, list[str]]] = {}
    loose: dict[tuple, dict[str, list[str]]] = {}
    for sweep, rows in findings_by_sweep.items():
        for row in rows:
            if row.outcome not in OUTCOME_RANK:
                continue
            carrier = round(row.centre_hz)
            cid = norm_cell_id(row.cell_id)
            key = (row.technology, carrier, row.pci, cid)
            target = full if cid is not None else loose
            target.setdefault(key, {}).setdefault(sweep, []).append(row.outcome)

    tracks: dict[tuple, dict[str, list[str]]] = {k: {s: list(v) for s, v in d.items()} for k, d in full.items()}
    ambiguous: set[tuple] = set()
    for key, per_sweep in loose.items():
        tech, carrier, pci, _ = key
        compatible = [
            fk for fk in full
            if fk[0] == tech and fk[1] == carrier and (pci is None or fk[2] == pci)
        ]
        if len(compatible) == 1:
            dest = tracks[compatible[0]]
        else:
            dest = tracks.setdefault(key, {})
            if len(compatible) > 1:
                ambiguous.add(key)
        for sweep, outs in per_sweep.items():
            dest.setdefault(sweep, []).extend(outs)

    out: list[CellTrack] = []
    for key, per_sweep in sorted(tracks.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] is None, kv[0][2] or 0, str(kv[0][3]))):
        tech, carrier, pci, cid = key
        outcomes = {s: best_outcome(per_sweep.get(s, [])) for s in sweep_ids}
        decoded_n = sum(1 for o in outcomes.values() if o == "decoded")
        track = CellTrack(
            technology=tech, centre_hz=float(carrier), pci=pci, cell_id=cid,
            outcomes=outcomes, decoded_n=decoded_n,
            stability_class=classify_stability(decoded_n, len(sweep_ids)),
        )
        if key in ambiguous:
            track.notes.append("partial identity compatible with several cells on this carrier; kept separate")
        out.append(track)
    # identity variants: one PCI/PSC reported with different cell identities
    seen: dict[tuple, list[CellTrack]] = {}
    for t in out:
        if t.pci is not None and t.cell_id is not None:
            seen.setdefault((t.technology, t.centre_hz, t.pci), []).append(t)
    for variants in seen.values():
        if len(variants) > 1:
            names = ", ".join(v.label() for v in variants)
            for v in variants:
                v.notes.append(f"same PCI/PSC reported with different cell identities across sweeps: {names}")
    return out


def mark_truth(
    tracks: list[CellTrack], truth_rows: list[stc.TruthRow], identity_truth: list[stc.IdentityTruth]
) -> None:
    """`truth cell` = exact identity match to a NetMonster identity row (the
    same `identity_matches` rule `survey_truth_compare` scores with);
    `truth carrier` = a NetMonster row (decoded or observed) on the carrier;
    otherwise `not in truth`."""
    for track in tracks:
        tol = tolerance_hz(track.technology)
        probe = stc.IdentityFinding(
            technology=track.technology, centre_hz=track.centre_hz, outcome="decoded",
            pci=track.pci, cell_id=track.cell_id,
        )
        exact = any(
            t.technology == track.technology and abs(t.centre_hz - track.centre_hz) <= tol
            and stc.identity_matches(t, probe)
            for t in identity_truth
        )
        if exact:
            track.truth = "truth cell"
            continue
        on_carrier = any(
            t.technology == track.technology and abs(t.centre_hz - track.centre_hz) <= tol
            for t in truth_rows
        )
        track.truth = "truth carrier" if on_carrier else "not in truth"


def per_sweep_recall(
    sd: SweepData, truth_rows: list[stc.TruthRow], identity_truth: list[stc.IdentityTruth]
) -> dict[str, Any]:
    """Carrier recall and exact identity for one sweep, computed with
    `survey_truth_compare`'s own `compare_technology` / `compare_identity`."""
    out: dict[str, Any] = {}
    for tech in stc.TECHNOLOGIES:
        hist = stc.compare_technology(truth_rows, sd.truth_findings, tech)
        ident = stc.compare_identity(identity_truth, sd.identity_findings, tech)
        out[tech] = {
            "carrier_recall": len(hist.recall_matched),
            "carrier_denominator": hist.truth_with_identity,
            "exact_identity": len(ident.exact),
            "exact_denominator": ident.truth_n,
        }
    return out


def core_sets(tracks: list[CellTrack], n_sweeps: int) -> dict[str, dict[str, list[CellTrack]]]:
    out: dict[str, dict[str, list[CellTrack]]] = {}
    for tech in TECHNOLOGIES:
        out[tech] = {
            CLASS_STABLE: [t for t in tracks if t.technology == tech and t.stability_class == CLASS_STABLE],
            CLASS_NEAR: [t for t in tracks if t.technology == tech and t.stability_class == CLASS_NEAR],
        }
    return out


def core_to_json(tracks: list[CellTrack], sweep_ids: list[str]) -> dict[str, Any]:
    """Reference core set: the cells decoded in N of N sweeps."""
    return {
        "schema_version": CORE_SCHEMA_VERSION,
        "basis": "cells decoded in N of N sweeps",
        "sweep_ids": sweep_ids,
        "cells": [
            {"technology": t.technology, "centre_hz": t.centre_hz, "pci": t.pci,
             "cell_id": t.cell_id if isinstance(t.cell_id, (int, str)) or t.cell_id is None else str(t.cell_id)}
            for t in tracks if t.stability_class == CLASS_STABLE
        ],
    }


def core_check(
    tracks: list[CellTrack], reference: dict[str, Any], n_sweeps: int, minus: int
) -> dict[str, Any]:
    """Which reference-core cells are decoded in >= N-`minus` of N sweeps."""
    threshold = n_sweeps - minus
    present = [t for t in tracks if t.decoded_n >= threshold]
    missing = []
    for ref in reference.get("cells", []):
        ref_cid = norm_cell_id(ref.get("cell_id"))
        hit = any(
            t.technology == ref["technology"] and t.centre_hz == float(ref["centre_hz"])
            and t.pci == ref.get("pci") and (ref_cid is None or t.cell_id == ref_cid)
            for t in present
        )
        if not hit:
            missing.append(ref)
    return {"threshold_sweeps": threshold, "reference_cells": len(reference.get("cells", [])),
            "missing": missing}


# --------------------------------------------------------------------------
# Part 2: stage of loss
# --------------------------------------------------------------------------


def _near_score_rows(sd: SweepData, technology: str, centre_hz: float) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(row, that row's score entry for `technology`) pairs near the carrier."""
    tol = tolerance_hz(technology)
    out = []
    for row in sd.scores or []:
        if abs(row.get("centre_hz", 0.0) - centre_hz) > tol:
            continue
        for score in row.get("scores", []):
            if score.get("technology") == technology:
                out.append((row, score))
    return out


def stage_c_evidence(sd: SweepData, track: CellTrack) -> dict[str, Any]:
    """The Stage C evidence the stored rows carry for this carrier (and for
    this cell where the technology records per-cell evidence). Fields a
    technology's rows do not carry are simply absent; an absent
    `scores.jsonl` is reported as not recorded."""
    if sd.scores is None:
        return {"recorded": False, "note": "scores.jsonl not found"}
    pairs = _near_score_rows(sd, track.technology, track.centre_hz)
    if not pairs:
        return {"recorded": True, "rows": 0, "note": "no Stage C score row on this carrier"}
    classified = [(r, s) for r, s in pairs if r.get("outcome") == "classified" and r.get("technology") == track.technology]
    row, score = max(classified or pairs, key=lambda p: p[1].get("surrogate_margin_db") or float("-inf"))
    ev: dict[str, Any] = {
        "recorded": True, "rows": len(pairs), "row_outcome": row.get("outcome"),
        "surrogate_margin_db": score.get("surrogate_margin_db"), "score_db": score.get("score_db"),
        "detected": score.get("detected"),
    }
    detail = score.get("detail") or {}
    if track.technology == "lte":
        cs = detail.get("cellsearch") or {}
        ev["gate"] = cs.get("gate")
        ev["crc_verified"] = detail.get("crc_verified")
        ev["stage_c_pcis"] = cs.get("pcis")
        cells = (cs.get("cells") or []) + (cs.get("screen_candidates") or [])
        mine = next((c for c in cells if track.pci is not None and c.get("pci") == track.pci), None)
        if mine is not None:
            ev["cell"] = {k: mine.get(k) for k in ("pci", "psr", "crc_passes", "mib_found")}
    elif track.technology == "wcdma":
        conf = detail.get("confirmation") or {}
        ev["psc_confirmed"] = detail.get("psc_confirmed")
        ev["stage_c_pscs"] = conf.get("primary_scrambling_codes")
        ev["margin_over_gate_db"] = (detail.get("correlator_threshold") or {}).get("margin_over_gate_db")
        mine = next((c for c in conf.get("cells") or [] if track.pci is not None
                     and c.get("primary_scrambling_code") == track.pci), None)
        if mine is not None:
            ev["cell"] = {"psc": mine.get("primary_scrambling_code"), "cpich_margin_db": mine.get("cpich_margin_db")}
    elif track.technology == "gsm":
        ev["n_bursts"] = detail.get("n_bursts")
        ev["median_burst_spacing_ms"] = detail.get("median_burst_spacing_ms")
    elif track.technology == "nr":
        conf = detail.get("confirmation") or {}
        ev["crc_verified"] = detail.get("crc_verified")
        ev["pss_margin_over_gate_db"] = (detail.get("pss_threshold") or {}).get("margin_over_gate_db")
        ev["confirmation"] = {k: conf.get(k) for k in ("attempted", "cell_found", "skip_reason")}
        reduced = conf.get("reduced_search")
        ev["reduced_search"] = reduced.get("summary") if isinstance(reduced, dict) else NOT_RECORDED
    return ev


def _stage_c_cell_list(evidence: dict[str, Any], technology: str) -> list[int] | None:
    key = {"lte": "stage_c_pcis", "wcdma": "stage_c_pscs"}.get(technology)
    return evidence.get(key) if key else None


def finding_digest(row: FindingRow) -> dict[str, Any]:
    """The Stage E outcome and reason as the finding itself records them."""
    d = row.detail or {}
    e = row.extra or {}
    out: dict[str, Any] = {"outcome": row.outcome, "confidence": row.confidence}
    for key in ("capture_error", "dispatch_error"):
        if d.get(key):
            out[key] = str(d[key])[:200]
    path = d.get("decode_path")
    if isinstance(path, dict):
        out["decode_path"] = {k: path.get(k) for k in ("path", "fallback_trigger", "candidate_pcis")}
    thin = e.get("thin_decoder") if isinstance(e, dict) else None
    if isinstance(thin, dict):
        mib = thin.get("mib") or {}
        sib1 = thin.get("sib1") or {}
        out["thin_decoder"] = {
            "mib_attempts": mib.get("attempts"), "mib_crc_pass": mib.get("crc_pass"),
            "sib1_attempts": sib1.get("attempts"), "sib1_dci_found": sib1.get("dci_found"),
            "sib1_crc_pass": sib1.get("crc_pass"), "exit_reason": thin.get("exit_reason"),
        }
    stages = e.get("identity_stages") if isinstance(e, dict) else None
    if isinstance(stages, dict):
        out["wcdma_identity"] = {k: stages.get(k) for k in (
            "last_stage", "failed_stage", "failure_reason", "n_mib_decoded", "cell_identity_read", "lac_read")}
    grgsm = e.get("grgsm_decode") if isinstance(e, dict) else None
    if isinstance(grgsm, dict):
        out["grgsm_decode"] = {k: grgsm.get(k) for k in ("returncode", "n_message_frames", "n_output_lines")}
    return out


def _rows_for_track(sd: SweepData, track: CellTrack) -> list[FindingRow]:
    tol = tolerance_hz(track.technology)
    rows = [f for f in sd.findings if f.technology == track.technology and abs(f.centre_hz - track.centre_hz) <= tol]
    mine = [f for f in rows if track.pci is None or f.pci in (None, track.pci)]
    return [f for f in mine if track.cell_id is None or norm_cell_id(f.cell_id) in (None, track.cell_id)]


def attribute_loss(track: CellTrack, sd: SweepData) -> LossAttribution:
    """Stage at which `track` was absent (decoded) in this sweep."""
    outcome = track.outcomes.get(sd.sweep_id)
    evidence = stage_c_evidence(sd, track)
    carrier_rows = [f for f in sd.findings if f.technology == track.technology
                    and abs(f.centre_hz - track.centre_hz) <= tolerance_hz(track.technology)]
    if outcome is not None:
        mine = sorted(_rows_for_track(sd, track), key=lambda f: -OUTCOME_RANK.get(f.outcome, 0))
        digest = finding_digest(mine[0]) if mine else {"outcome": outcome}
        return LossAttribution(sd.sweep_id, outcome, "c",
                               f"dispatched; Stage E outcome {outcome}", evidence, digest)
    if sd.scores is None:
        return LossAttribution(sd.sweep_id, None, "undeterminable",
                               "no finding for this cell; scores.jsonl not recorded", evidence, {})
    near = _near_score_rows(sd, track.technology, track.centre_hz)
    classified = [r for r, _ in near if r.get("outcome") == "classified" and r.get("technology") == track.technology]
    if not classified:
        return LossAttribution(sd.sweep_id, None, "a", "carrier unclassified in Stage C", evidence, {})
    cell_list = _stage_c_cell_list(evidence, track.technology)
    candidate_pcis: set[int] = set()
    for f in carrier_rows:
        path = (f.detail or {}).get("decode_path") or {}
        candidate_pcis.update(p for p in path.get("candidate_pcis") or [] if isinstance(p, int))
    if track.pci is not None and track.pci in candidate_pcis:
        return LossAttribution(sd.sweep_id, None, "c",
                               f"dispatched as a Stage E candidate PCI/PSC but no finding row for it",
                               evidence, {"carrier_outcomes": [f.outcome for f in carrier_rows],
                                          "candidate_pcis": sorted(candidate_pcis)})
    if track.pci is not None and cell_list and track.pci not in cell_list:
        return LossAttribution(sd.sweep_id, None, "a",
                               f"carrier classified without this cell (Stage C list {cell_list})", evidence, {})
    if not carrier_rows:
        done = None
        if sd.checkpoint_done is not None:
            done = any(str(int(track.centre_hz)) in entry for entry in sd.checkpoint_done)
        return LossAttribution(sd.sweep_id, None, "b",
                               "classified in Stage C, no Stage E finding on the carrier"
                               + ("" if done is None else f" (in dispatch checkpoint: {done})"),
                               evidence, {})
    return LossAttribution(
        sd.sweep_id, None, "c", "dispatched; no finding row for this cell on the carrier",
        evidence, {"carrier_outcomes": [f.outcome for f in carrier_rows]},
    )


def loss_table(tracks: list[CellTrack], sweeps: dict[str, SweepData]) -> dict[tuple, dict[str, LossAttribution]]:
    out: dict[tuple, dict[str, LossAttribution]] = {}
    for track in tracks:
        if track.stability_class == CLASS_STABLE:
            continue
        out[track.key()] = {
            sid: attribute_loss(track, sd) for sid, sd in sweeps.items()
            if track.outcomes.get(sid) != "decoded"
        }
    return out


def evidence_text(ev: dict[str, Any]) -> str:
    if not ev.get("recorded", False):
        return NOT_RECORDED + (f" ({ev['note']})" if ev.get("note") else "")
    if ev.get("rows") == 0:
        return "no Stage C row on the carrier"
    parts = []
    for key in ("surrogate_margin_db", "score_db", "detected", "gate", "crc_verified", "psc_confirmed",
                "stage_c_pcis", "stage_c_pscs", "n_bursts", "pss_margin_over_gate_db"):
        if key in ev and ev[key] is not None:
            parts.append(f"{key}={ev[key]}")
    if "cell" in ev:
        parts.append("cell(" + ", ".join(f"{k}={v}" for k, v in ev["cell"].items() if v is not None) + ")")
    if "confirmation" in ev:
        parts.append("nr_confirm=" + json.dumps(ev["confirmation"], separators=(",", ":")))
    if "reduced_search" in ev:
        parts.append("reduced_search=" + json.dumps(ev["reduced_search"], separators=(",", ":")))
    return "; ".join(parts) or "no evidence fields"


# --------------------------------------------------------------------------
# Part 3: timing
# --------------------------------------------------------------------------


def _stage_wall(sd: SweepData, name: str) -> float | None:
    rec = sd.stages.get(name)
    return rec.get("wall_clock_s") if rec else None


def wall_clock(sd: SweepData) -> tuple[float | None, str]:
    run = sd.run
    if run and run.get("started_utc") and run.get("finished_utc"):
        return parse_utc(run["finished_utc"]) - parse_utc(run["started_utc"]), "run.json"
    starts = [parse_utc(r["started_utc"]) for r in sd.stages.values() if r and r.get("started_utc")]
    ends = [parse_utc(r["finished_utc"]) for r in sd.stages.values() if r and r.get("finished_utc")]
    if starts and ends:
        return max(ends) - min(starts), "stage-record span (run.json absent)"
    return None, NOT_RECORDED


def dedup_stage_e_timings(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, float]], bool]:
    """Deduplicated per-technology Stage E capture/decode totals, via the M26
    reader in tools/survey_dispatch_capture.py. The second value is False when
    any row lacks a `capture_job_id` (a sweep from before M26): that sweep's
    totals are then per-finding sums, not per-capture-job."""
    from tools.survey_dispatch_capture import _summarize_row_timings
    complete = all(r.get("capture_job_id") is not None for r in rows)
    return _summarize_row_timings(rows), complete


def guard_figures(sd: SweepData) -> dict[str, Any]:
    out: dict[str, Any] = {"throttled_s": None, "min_free_disk_gb": None, "peak_free_disk_drop_gb": None}
    rows = sd.guard_system
    if rows:
        throttled_s = 0.0
        times = [parse_utc(r["utc"]) for r in rows]
        for i, row in enumerate(rows):
            if (row.get("throttled") or "0").strip() not in ("0", ""):
                step = times[i + 1] - times[i] if i + 1 < len(rows) else 0.0
                throttled_s += step
        out["throttled_s"] = throttled_s
        disks = [float(r["free_disk_gb"]) for r in rows if r.get("free_disk_gb") not in (None, "")]
        if disks:
            out["min_free_disk_gb"] = min(disks)
            out["peak_free_disk_drop_gb"] = disks[0] - min(disks)
    if out["min_free_disk_gb"] is None and sd.run and sd.run.get("min_free_disk_gb") is not None:
        out["min_free_disk_gb"] = sd.run["min_free_disk_gb"]
    out["guard_log_throttle_events"] = (
        sd.guard_log.count(" throttled ") if sd.guard_log is not None else None
    )
    return out


def timeline_figures(sd: SweepData) -> dict[str, Any]:
    if not sd.timeline_events:
        return {"head_of_line_max_s": None, "head_of_line_p90_s": None, "stage_e_idle_s": None,
                "note": "no block timeline recorded"}
    from tools import survey_block_timeline as sbt
    summary = sbt.analyse(sd.timeline_events)["summary"]
    return {"head_of_line_max_s": summary["head_of_line_delay_max_s"],
            "head_of_line_p90_s": summary["head_of_line_delay_p90_s"],
            "stage_e_idle_s": summary["stage_e_idle_on_empty_queue_s"], "note": None}


def timing_for_sweep(sd: SweepData) -> dict[str, Any]:
    wall, wall_src = wall_clock(sd)
    stage_walls = {name: _stage_wall(sd, name) for name in STAGE_KEYS}
    dedup, dedup_ok = ({}, False)
    if sd.timing_rows:
        dedup, dedup_ok = dedup_stage_e_timings(sd.timing_rows)
    e_capture = {t: b["capture_s_total"] for t, b in dedup.items()}
    e_decode = {t: b["decode_s_total"] for t, b in dedup.items()}
    radio = None
    if stage_walls["stage0"] is not None and stage_walls["stageC_capture"] is not None and sd.timing_rows:
        radio = stage_walls["stage0"] + stage_walls["stageC_capture"] + sum(e_capture.values())
    classify_detail = ((sd.stages.get("stageC_classify") or {}).get("detail")) or {}
    capture_rec = sd.stages.get("stageC_capture") or {}
    classified: dict[str, set[float]] = {}
    for row in sd.scores or []:
        if row.get("outcome") == "classified" and row.get("technology"):
            classified.setdefault(row["technology"], set()).add(row["centre_hz"])
    return {
        "wall_clock_s": wall, "wall_clock_source": wall_src,
        "stage_wall_s": stage_walls,
        "serial_radio_s": radio,
        "stage_e_dedup_complete": dedup_ok if sd.timing_rows else None,
        "stage_e_capture_s_by_tech": e_capture,
        "stage_e_decode_s_by_tech": e_decode,
        "classify_worker_s_by_tech": classify_detail.get("total_classify_cost_s"),
        "stage_c_blocks": capture_rec.get("item_count"),
        "carriers_dispatched_by_tech": ({t: len(v) for t, v in classified.items()}
                                        if sd.scores is not None else None),
        **timeline_figures(sd),
        **guard_figures(sd),
    }


def timing_across(per_sweep: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    def scalar(key: str) -> dict[str, Any]:
        return value_stats(t.get(key) for t in per_sweep.values())

    def nested(key: str, sub: str) -> dict[str, Any]:
        return value_stats((t.get(key) or {}).get(sub) for t in per_sweep.values())

    out: dict[str, dict[str, Any]] = {}
    for key in ("wall_clock_s", "serial_radio_s", "stage_c_blocks", "head_of_line_max_s",
                "head_of_line_p90_s", "stage_e_idle_s", "min_free_disk_gb",
                "peak_free_disk_drop_gb", "throttled_s"):
        out[key] = scalar(key)
    for name in STAGE_KEYS:
        out[f"stage_wall_s.{name}"] = nested("stage_wall_s", name)
    for tech in TECHNOLOGIES:
        out[f"classify_worker_s.{tech}"] = nested("classify_worker_s_by_tech", tech)
        out[f"stage_e_decode_s.{tech}"] = nested("stage_e_decode_s_by_tech", tech)
        out[f"carriers_dispatched.{tech}"] = nested("carriers_dispatched_by_tech", tech)
    return out


# --------------------------------------------------------------------------
# Part 4: settings and completeness
# --------------------------------------------------------------------------

_GUARD_RE = re.compile(r"thermal_guard mode=(\S+).*?temp_limit=([\d.]+)C release_temp=([\d.]+)C "
                       r"release_s=(\d+) max_throttle_s=(\d+)")
_VALUE_FLAGS = {"--sweep-id", "--output-dir"}   # per-sweep by construction; never compared
_DROP_FLAGS = {"-v", "--verbose"}


def normalise_survey_flags(cmd: str) -> list[str]:
    """Survey command line -> sorted list of comparable flag groups: the
    program prefix, `--sweep-id`/`--output-dir` (unique per sweep) and
    verbosity are removed."""
    tokens = cmd.split()
    try:
        tokens = tokens[tokens.index("survey") + 1:]
    except ValueError:
        return []
    groups: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _VALUE_FLAGS:
            i += 2
            continue
        if tok in _DROP_FLAGS:
            i += 1
            continue
        if tok.startswith("-") and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
            groups.append(f"{tok} {tokens[i + 1]}")
            i += 2
            continue
        groups.append(tok)
        i += 1
    return sorted(groups)


def extract_settings(sd: SweepData) -> tuple[dict[str, Any], dict[str, Any]]:
    """(compared settings, informational facts). A value of None means the
    records do not say."""
    survey_cmds = [c for c in sd.guard_cmds if "cellscan.cli survey" in c]
    flags: list[str] | None = None
    flags_note = None
    if survey_cmds:
        cmd = max(set(survey_cmds), key=survey_cmds.count)
        flags = normalise_survey_flags(cmd)
        if len(cmd) >= GUARD_CMD_TRUNCATION:
            flags_note = "command line may be truncated in guard_tasks.csv"
    guard: dict[str, Any] | None = None
    if sd.guard_log:
        m = _GUARD_RE.search(sd.guard_log)
        if m:
            guard = {"mode": m[1], "temp_limit_c": float(m[2]), "release_temp_c": float(m[3]),
                     "release_s": int(m[4]), "max_throttle_s": int(m[5])}
    readings = (sd.preflight or {}).get("readings", {}) if sd.preflight else {}
    first = (sd.guard_system or [{}])[0] if sd.guard_system else {}
    pl1 = readings.get("pl1_w", _num(first.get("rapl_pl1_w")))
    pl2 = readings.get("pl2_w", _num(first.get("rapl_pl2_w")))
    nr_reduced = nr_native = None
    for row in sd.scores or []:
        for score in row.get("scores", []):
            conf = (score.get("detail") or {}).get("confirmation") if score.get("technology") == "nr" else None
            if conf and conf.get("attempted"):
                if isinstance(conf.get("reduced_search"), dict):
                    nr_reduced = bool(conf["reduced_search"].get("requested"))
                elif nr_reduced is None:
                    nr_reduced = False
                if isinstance(conf.get("native_windows"), dict):
                    nr_native = bool(conf["native_windows"].get("requested"))
    paths = sorted({((f.detail or {}).get("decode_path") or {}).get("path")
                    for f in sd.findings if f.technology == "lte"} - {None})
    e_dwell: dict[str, list[float]] = {}
    for row in sd.timing_rows:
        if row.get("ota_requested_dwell_s") is not None:
            e_dwell.setdefault(row["technology"], [])
            if row["ota_requested_dwell_s"] not in e_dwell[row["technology"]]:
                e_dwell[row["technology"]].append(row["ota_requested_dwell_s"])
    settings = {
        "survey_flags": flags,
        "thermal_guard": guard,
        "rapl_pl1_w": pl1, "rapl_pl2_w": pl2,
        "stage_c_dwell_s": (sd.manifest or {}).get("dwell_s"),
        "stage_c_gain_ladder_db": (sd.manifest or {}).get("gain_backoff_ladder_db"),
        "stage_e_requested_dwell_s": {t: sorted(v) for t, v in sorted(e_dwell.items())} or None,
        "nr_reduced_search_requested": nr_reduced,
        "nr_native_windows_requested": nr_native,
        # tile_plan_fingerprint is deliberately not used: it hashes the sweep's own
        # output path, so it differs between every two sweeps.
        "stage0_tile_count": (sd.stages.get("stage0") or {}).get("item_count"),
    }
    info = {
        # an outcome of the data (a fallback fires or not), so informational, not a setting
        "lte_decode_paths_observed": paths or None,
        "flags_note": flags_note,
    }
    return settings, info


def _num(text: Any) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def compare_settings(settings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """differences: keys with >1 distinct recorded value; undetermined: keys
    not recorded for some or all sweeps."""
    keys = sorted({k for s in settings.values() for k in s})
    differences: dict[str, dict[str, Any]] = {}
    undetermined: dict[str, list[str]] = {}
    for key in keys:
        values = {sid: s.get(key) for sid, s in settings.items()}
        known = {json.dumps(v, sort_keys=True) for v in values.values() if v is not None}
        if len(known) > 1:
            differences[key] = values
        missing = [sid for sid, v in values.items() if v is None]
        if missing:
            undetermined[key] = missing
    return {"differences": differences, "undetermined": undetermined}


# Facts no sweep's records carry; stated in every report rather than guessed.
UNRECOVERABLE_SETTINGS = (
    "code commit (not recorded per sweep; do not infer it from dates)",
    "srsRAN / gr-gsm / helper binary versions and build flags",
    "defaults in force at that commit for flags absent from the command line "
    "(an absent --nr-reduced-search flag does not prove it was off at that commit)",
    "whether thermald was running and whether the RAPL cap was set by the operator or the BIOS "
    "(only the PL1/PL2 values read at start are recorded)",
    "antenna, cabling, receiver position beyond the store's location label",
)


def completeness(sd: SweepData) -> dict[str, Any]:
    """state: run.json's, or inferred from the stage records when run.json is
    absent (stated as such)."""
    run_state = (sd.run or {}).get("state")
    statuses = {name: (rec or {}).get("status") for name, rec in sd.stages.items()}
    all_complete = all(s == "complete" for s in statuses.values())
    coverage = ((sd.stages.get("stageC_capture") or {}).get("detail") or {}).get("coverage_complete")
    if run_state is not None:
        state, state_source = run_state, "run.json"
    else:
        state = "complete" if all_complete else "incomplete"
        state_source = "inferred from stage records (run.json absent)"
    reasons = []
    if state != "complete":
        reasons.append(f"state {state}")
    if not all_complete:
        reasons.append("stage records not all complete: " + ", ".join(
            f"{n}={s}" for n, s in statuses.items() if s != "complete"))
    if coverage is False:
        reasons.append("Stage C coverage incomplete")
    return {"state": state, "state_source": state_source, "stage_c_coverage_complete": coverage,
            "incomplete": bool(reasons), "reasons": reasons, "stage_statuses": statuses}


# --------------------------------------------------------------------------
# Part 5: gates
# --------------------------------------------------------------------------


@dataclass
class GateResult:
    name: str
    status: str      # pass | fail | not evaluated
    detail: str


def load_gates(path: Path | None) -> dict[str, Any]:
    gates = json.loads(json.dumps(DEFAULT_GATES))
    if path is not None:
        override = json.loads(path.read_text())
        unknown = set(override) - set(DEFAULT_GATES)
        if unknown:
            raise ValueError(f"unknown gate keys in {path}: {sorted(unknown)}")
        for key, value in override.items():
            if isinstance(gates[key], dict) and isinstance(value, dict):
                gates[key].update(value)
            else:
                gates[key] = value
    return gates


def evaluate_gates(
    gates: dict[str, Any], *, timing: dict[str, dict[str, Any]], completeness_by_sweep: dict[str, dict[str, Any]],
    recall: dict[str, dict[str, Any]] | None, core: dict[str, Any] | None, n_sweeps: int,
) -> list[GateResult]:
    results: list[GateResult] = []

    limit = gates.get("max_wall_clock_s")
    walls = timing["wall_clock_s"]
    if limit is None:
        results.append(GateResult("max_wall_clock_s", "not evaluated", "gate disabled"))
    elif walls["n"] < n_sweeps:
        results.append(GateResult("max_wall_clock_s", "not evaluated", f"wall clock known for {walls['n']} of {n_sweeps} sweeps"))
    else:
        ok = walls["max"] <= limit
        results.append(GateResult("max_wall_clock_s", "pass" if ok else "fail",
                                  f"max {walls['max']:.1f} s vs limit {limit:g} s"))

    limit = gates.get("max_wall_clock_cv")
    if limit is None:
        results.append(GateResult("max_wall_clock_cv", "not evaluated", "gate disabled"))
    elif walls["cv"] is None:
        results.append(GateResult("max_wall_clock_cv", "not evaluated", "needs wall clock for at least two sweeps"))
    else:
        ok = walls["cv"] <= limit
        results.append(GateResult("max_wall_clock_cv", "pass" if ok else "fail",
                                  f"CV {walls['cv']:.3f} vs limit {limit:g}"))

    if not gates.get("require_stage_c_coverage_complete"):
        results.append(GateResult("stage_c_coverage_complete", "not evaluated", "gate disabled"))
    else:
        cov = {sid: c["stage_c_coverage_complete"] for sid, c in completeness_by_sweep.items()}
        bad = [sid for sid, v in cov.items() if v is False]
        unknown = [sid for sid, v in cov.items() if v is None]
        if bad:
            results.append(GateResult("stage_c_coverage_complete", "fail", f"incomplete in {', '.join(bad)}"))
        elif unknown:
            results.append(GateResult("stage_c_coverage_complete", "not evaluated",
                                      f"coverage not recorded for {', '.join(unknown)}"))
        else:
            results.append(GateResult("stage_c_coverage_complete", "pass", f"complete in all {n_sweeps} sweeps"))

    for tech, minimum in sorted((gates.get("min_carrier_recall") or {}).items()):
        name = f"min_carrier_recall.{tech}"
        if minimum is None or recall is None:
            results.append(GateResult(name, "not evaluated", "gate disabled" if minimum is None else "no truth CSV"))
            continue
        counts = {sid: r[tech]["carrier_recall"] for sid, r in recall.items()}
        denom = next(iter(recall.values()))[tech]["carrier_denominator"]
        worst = min(counts.values())
        results.append(GateResult(name, "pass" if worst >= minimum else "fail",
                                  f"worst sweep {worst}/{denom} vs minimum {minimum}; per sweep "
                                  + ", ".join(f"{c}" for c in counts.values())))

    name = "identity_core_set"
    if core is None:
        results.append(GateResult(name, "not evaluated", "no --reference-core given"))
    elif core["missing"]:
        names = ", ".join(f"{m['technology']} {m['centre_hz'] / 1e6:g} MHz pci={m.get('pci')}" for m in core["missing"])
        results.append(GateResult(name, "fail", f"{len(core['missing'])} of {core['reference_cells']} reference "
                                                f"cells not decoded in >= {core['threshold_sweeps']} of {n_sweeps} sweeps: {names}"))
    else:
        results.append(GateResult(name, "pass", f"all {core['reference_cells']} reference cells decoded in "
                                                f">= {core['threshold_sweeps']} of {n_sweeps} sweeps"))
    return results


# --------------------------------------------------------------------------
# Loading (the only I/O)
# --------------------------------------------------------------------------


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _json_or_empty(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def load_sweep(conn: sqlite3.Connection | None, survey_out: Path, sweep_id: str) -> SweepData:
    sd = SweepData(sweep_id=sweep_id)
    root = survey_out / sweep_id
    if not root.is_dir():
        sd.missing.append(f"{root} (sweep directory)")
        return sd
    sd.run = _read_json(root / "run.json")
    if sd.run is None:
        sd.missing.append("run.json")
    for name, (sub, fname) in STAGE_KEYS.items():
        sd.stages[name] = _read_json(root / sub / fname)
        if sd.stages[name] is None:
            sd.missing.append(f"{sub}/{fname}")
    classify = root / "classify"
    if (classify / "scores.jsonl").exists():
        sd.scores = stc.load_scores(classify / "scores.jsonl")
    else:
        sd.missing.append("classify/scores.jsonl")
    timings = _read_json(classify / "dispatch_timings.json")
    sd.timing_rows = (timings or {}).get("rows", []) if timings else []
    checkpoint = _read_json(classify / "dispatch_checkpoint.json")
    sd.checkpoint_done = checkpoint.get("done") if checkpoint else None
    manifest = _read_json(classify / "manifest.json")
    if manifest:
        sd.manifest = {k: manifest.get(k) for k in ("dwell_s", "gain_backoff_ladder_db", "completion_status")}
    thermal = root / "thermal"
    if (thermal / "guard.log").exists():
        sd.guard_log = (thermal / "guard.log").read_text(errors="replace")
    if (thermal / "guard_system.csv").exists():
        with (thermal / "guard_system.csv").open(newline="") as handle:
            sd.guard_system = list(csv.DictReader(handle))
    if (thermal / "guard_tasks.csv").exists():
        with (thermal / "guard_tasks.csv").open(newline="") as handle:
            sd.guard_cmds = [r["cmd"] for r in csv.DictReader(handle) if r.get("cmd")]
    sd.preflight = _read_json(thermal / "preflight.json")
    if (classify / "block_timeline.jsonl").exists():
        from cellscan.survey import block_timeline as bt
        sd.timeline_events = bt.load_events(classify / bt.TIMELINE_FILENAME)
    if conn is not None:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM sweeps WHERE sweep_id = ?", (sweep_id,)).fetchone()
        if row is None:
            sd.missing.append("store sweeps row")
        else:
            sd.sweep_row = dict(row)
        sd.truth_findings = stc.load_findings(conn, sweep_id)
        sd.identity_findings = stc.load_identity_findings(conn, sweep_id)
        rows = conn.execute(
            """
            SELECT f.technology, f.centre_freq_hz, f.outcome, f.source, f.surrogate_margin_db, f.detail,
                   o.pci, o.cell_id, o.confidence, o.extra
            FROM survey_findings f JOIN sweeps s ON s.id = f.sweep_ref
            LEFT JOIN observations o ON o.id = f.observation_ref
            WHERE s.sweep_id = ? AND f.technology IS NOT NULL AND f.outcome != 'energy_no_match'
            """, (sweep_id,)).fetchall()
        sd.findings = [
            FindingRow(technology=r["technology"], centre_hz=r["centre_freq_hz"], outcome=r["outcome"],
                       pci=r["pci"], cell_id=norm_cell_id(r["cell_id"]), confidence=r["confidence"],
                       source=r["source"], surrogate_margin_db=r["surrogate_margin_db"],
                       detail=_json_or_empty(r["detail"]), extra=_json_or_empty(r["extra"]))
            for r in rows
        ]
    else:
        sd.missing.append("results store")
    return sd


def open_store_readonly(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


# --------------------------------------------------------------------------
# Analysis driver
# --------------------------------------------------------------------------


def analyse(
    sweeps: dict[str, SweepData], *, truth_rows: list[stc.TruthRow] | None,
    identity_truth: list[stc.IdentityTruth] | None, gates: dict[str, Any],
    reference_core: dict[str, Any] | None,
) -> dict[str, Any]:
    sweep_ids = list(sweeps)
    n = len(sweep_ids)
    tracks = build_tracks({sid: sd.findings for sid, sd in sweeps.items()}, sweep_ids)
    if truth_rows is not None and identity_truth is not None:
        mark_truth(tracks, truth_rows, identity_truth)
    else:
        for t in tracks:
            t.truth = NOT_RECORDED
    recall = ({sid: per_sweep_recall(sd, truth_rows, identity_truth) for sid, sd in sweeps.items()}
              if truth_rows is not None and identity_truth is not None else None)
    losses = loss_table(tracks, sweeps)
    timing_per = {sid: timing_for_sweep(sd) for sid, sd in sweeps.items()}
    timing_stats = timing_across(timing_per)
    comp = {sid: completeness(sd) for sid, sd in sweeps.items()}
    settings, info = {}, {}
    for sid, sd in sweeps.items():
        settings[sid], info[sid] = extract_settings(sd)
    core = None
    if reference_core is not None:
        core = core_check(tracks, reference_core, n, int(gates.get("identity_core_min_sweeps_n_minus", 1)))
    verdict = evaluate_gates(gates, timing=timing_stats, completeness_by_sweep=comp,
                             recall=recall, core=core, n_sweeps=n)
    return {
        "sweep_ids": sweep_ids, "tracks": tracks, "recall": recall, "losses": losses,
        "timing": timing_per, "timing_stats": timing_stats, "completeness": comp,
        "settings": settings, "settings_info": info, "settings_comparison": compare_settings(settings),
        "core_check": core, "gates": gates, "verdict": verdict,
    }


def recall_stats(recall: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not recall:
        return out
    for tech in stc.TECHNOLOGIES:
        out[tech] = {
            "carrier_recall": value_stats(r[tech]["carrier_recall"] for r in recall.values()),
            "exact_identity": value_stats(r[tech]["exact_identity"] for r in recall.values()),
        }
    return out


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _fmt(value: Any, spec: str = ".1f") -> str:
    if value is None:
        return NOT_RECORDED
    if isinstance(value, float):
        return format(value, spec)
    return str(value)


def _short(sid: str) -> str:
    return sid.replace("SWEEP_", "")


def _stats_cell(st: dict[str, Any], spec: str = ".1f") -> str:
    if not st["n"]:
        return NOT_RECORDED
    cv = "-" if st["cv"] is None else f"{st['cv']:.3f}"
    return f"{st['min']:{spec}} / {st['max']:{spec}} / {st['mean']:{spec}} / {cv} (n={st['n']})"


def render(result: dict[str, Any], *, mixed_allowed: bool, incomplete_allowed: bool) -> str:
    sweep_ids = result["sweep_ids"]
    n = len(sweep_ids)
    L: list[str] = [f"# Survey stability report ({n} sweeps)", ""]
    L += ["Sweeps: " + ", ".join(sweep_ids), ""]

    L += ["## 0. Sweeps, completeness and settings", ""]
    L += ["| sweep | state | state source | stage C coverage | wall clock (s) | wall clock source |", "|---|---|---|---|---|---|"]
    for sid in sweep_ids:
        c, t = result["completeness"][sid], result["timing"][sid]
        L.append(f"| {_short(sid)} | {c['state']} | {c['state_source']} | {_fmt(c['stage_c_coverage_complete'])} | "
                 f"{_fmt(t['wall_clock_s'])} | {t['wall_clock_source']} |")
    incomplete = {sid: c for sid, c in result["completeness"].items() if c["incomplete"]}
    if incomplete:
        L += ["", ("INCOMPLETE sweeps (included because --allow-incomplete):" if incomplete_allowed else "INCOMPLETE sweeps:")]
        L += [f"- {sid}: {'; '.join(c['reasons'])}" for sid, c in incomplete.items()]
    L += ["", "Recorded settings per sweep (None = not recorded):", ""]
    keys = sorted({k for s in result["settings"].values() for k in s})
    L += ["| setting | " + " | ".join(_short(s) for s in sweep_ids) + " |", "|---|" + "---|" * n]
    for key in keys:
        L.append(f"| {key} | " + " | ".join(
            f"`{json.dumps(result['settings'][sid].get(key), separators=(',', ':'))}`" for sid in sweep_ids) + " |")
    comparison = result["settings_comparison"]
    L.append("")
    if comparison["differences"]:
        head = "SETTINGS DIFFER between sweeps" + (" (allowed by --allow-mixed-settings; compare with care)"
                                                     if mixed_allowed else "")
        L.append(f"**{head}:**")
        for key, values in comparison["differences"].items():
            L.append(f"- {key}: " + "; ".join(f"{_short(s)}={json.dumps(v, separators=(',', ':'))}" for s, v in values.items()))
    else:
        L.append("No difference in the recorded settings.")
    if comparison["undetermined"]:
        L += ["", "Settings NOT recorded for some sweeps (could not be compared):"]
        L += [f"- {key}: {', '.join(_short(s) for s in missing)}" for key, missing in comparison["undetermined"].items()]
    L += ["", "Never recoverable from any sweep's records:"] + [f"- {item}" for item in UNRECOVERABLE_SETTINGS]
    boots = {info.get("boot_id") for info in result["settings_info"].values() if info.get("boot_id")}
    if boots:
        L.append(f"- boot_id recorded for some sweeps; {len(boots)} distinct boot(s) among those "
                 "(per-boot operator state such as thermald or a sysfs RAPL cap may differ across boots)")
    for sid, info in result["settings_info"].items():
        if info.get("flags_note"):
            L.append(f"- {sid}: {info['flags_note']}")
    L += ["", "Informational (outcomes of the data, not compared): LTE decode paths observed per sweep: "
          + "; ".join(f"{_short(s)}={json.dumps(i.get('lte_decode_paths_observed'))}"
                      for s, i in result["settings_info"].items())]
    L.append("")

    L += ["## 1. Repeatability per cell", "",
          "Outcomes per sweep: D decoded, P partial, U unverified, F decode_failed, - no finding. "
          "A partial/unverified row joins the one compatible full cell on its carrier, else is its own row.", ""]
    for tech in TECHNOLOGIES:
        tracks = [t for t in result["tracks"] if t.technology == tech]
        if not tracks:
            continue
        L += [f"### {tech.upper()}", "",
              "| carrier MHz | cell | basis | " + " | ".join(_short(s) for s in sweep_ids) + " | decoded | class | truth |",
              "|---|---|---|" + "---|" * n + "---|---|---|"]
        for t in tracks:
            cells = " | ".join(OUTCOME_ABBREV[t.outcomes[s]] for s in sweep_ids)
            L.append(f"| {t.centre_hz / 1e6:g} | {t.label()} | {t.basis} | {cells} | {t.decoded_n}/{n} | "
                     f"{t.stability_class} | {t.truth} |")
        notes = sorted({f"{t.centre_hz / 1e6:g} MHz {t.label()}: {note}" for t in tracks for note in t.notes})
        if notes:
            L += [""] + [f"- note: {x}" for x in notes]
        L.append("")
    L += ["### Core sets", ""]
    core = core_sets(result["tracks"], n)
    for tech in TECHNOLOGIES:
        stable, near = core[tech][CLASS_STABLE], core[tech][CLASS_NEAR]
        if not (stable or near):
            continue
        fmt = lambda ts: ", ".join(f"{t.centre_hz / 1e6:g}:{t.label()}" for t in ts) or "(none)"
        L += [f"- {tech.upper()} stable (decoded {n}/{n}): {fmt(stable)}",
              f"- {tech.upper()} near-stable ({n - 1}/{n}): {fmt(near)}"]
    L += ["", "### Recall per sweep (survey_truth_compare definitions)", ""]
    if result["recall"] is None:
        L += ["Truth CSV not available: " + NOT_RECORDED, ""]
    else:
        stats = recall_stats(result["recall"])
        L += ["| sweep | " + " | ".join(f"{t.upper()} carrier | {t.upper()} exact" for t in stc.TECHNOLOGIES) + " |",
              "|---|" + "---|---|" * len(stc.TECHNOLOGIES)]
        for sid, r in result["recall"].items():
            L.append(f"| {_short(sid)} | " + " | ".join(
                f"{r[t]['carrier_recall']}/{r[t]['carrier_denominator']} | {r[t]['exact_identity']}/{r[t]['exact_denominator']}"
                for t in stc.TECHNOLOGIES) + " |")
        L += ["", "min / max / mean (carrier recall; exact identity count):", ""]
        for t in stc.TECHNOLOGIES:
            cr, ei = stats[t]["carrier_recall"], stats[t]["exact_identity"]
            L.append(f"- {t.upper()}: carrier {cr['min']:g} / {cr['max']:g} / {cr['mean']:.2f}; "
                     f"exact {ei['min']:g} / {ei['max']:g} / {ei['mean']:.2f}")
        L += ["", "The exact-identity count is reported but is not a default gate: it moves by one or two on "
                  "marginal cells independent of code.", ""]

    L += ["## 2. Where cells were lost", "",
          "Stage: a = no Stage C evidence for the cell (carrier unclassified, or classified without this cell); "
          "b = classified in Stage C but never dispatched; c = dispatched, Stage E did not decode it "
          "(outcome shown). ? = cannot be determined from the records.", ""]
    lost = [t for t in result["tracks"] if t.key() in result["losses"] and result["losses"][t.key()]]
    L += ["| tech | carrier MHz | cell | class | " + " | ".join(_short(s) for s in sweep_ids) + " |",
          "|---|---|---|---|" + "---|" * n]
    for t in lost:
        per = result["losses"][t.key()]
        cells = []
        for sid in sweep_ids:
            la = per.get(sid)
            cells.append("D" if la is None else (la.stage if la.stage != "undeterminable" else "?")
                         + (f"/{OUTCOME_ABBREV[la.outcome]}" if la.outcome else ""))
        L.append(f"| {t.technology} | {t.centre_hz / 1e6:g} | {t.label()} | {t.stability_class} | " + " | ".join(cells) + " |")
    L += ["", "Per-sweep Stage C evidence and Stage E outcome for intermittent and near-stable cells "
              "(never-decoded-seen cells are in the table above and in --json):", ""]
    for t in lost:
        if t.stability_class not in (CLASS_INTERMITTENT, CLASS_NEAR):
            continue
        L.append(f"#### {t.technology.upper()} {t.centre_hz / 1e6:g} MHz {t.label()} "
                 f"({t.decoded_n}/{n}, {t.truth})")
        for sid, la in result["losses"][t.key()].items():
            L.append(f"- {_short(sid)}: stage {la.stage} -- {la.reason}")
            L.append(f"    - Stage C evidence: {evidence_text(la.stage_c_evidence)}")
            if la.stage_e:
                L.append(f"    - Stage E: {json.dumps(la.stage_e, separators=(',', ':'))}")
        L.append("")

    L += ["## 3. Timing stability", "",
          "Cells: min / max / mean / CV (sample standard deviation over mean), n = sweeps with the figure.", ""]
    L += ["| figure | " + " | ".join(_short(s) for s in sweep_ids) + " | min / max / mean / CV |",
          "|---|" + "---|" * n + "---|"]

    def row(label: str, getter, key: str) -> None:
        values = [getter(result["timing"][sid]) for sid in sweep_ids]
        L.append(f"| {label} | " + " | ".join(_fmt(v) for v in values) + f" | {_stats_cell(result['timing_stats'][key])} |")

    row("wall clock (s)", lambda t: t["wall_clock_s"], "wall_clock_s")
    for name in STAGE_KEYS:
        row(f"stage {name} wall (s)", lambda t, name=name: t["stage_wall_s"][name], f"stage_wall_s.{name}")
    row("serial radio time (s)", lambda t: t["serial_radio_s"], "serial_radio_s")
    row("Stage C blocks", lambda t: t["stage_c_blocks"], "stage_c_blocks")
    for tech in TECHNOLOGIES:
        row(f"classify worker-s {tech}", lambda t, tech=tech: (t["classify_worker_s_by_tech"] or {}).get(tech),
            f"classify_worker_s.{tech}")
    for tech in TECHNOLOGIES:
        row(f"Stage E decode s {tech}", lambda t, tech=tech: t["stage_e_decode_s_by_tech"].get(tech),
            f"stage_e_decode_s.{tech}")
    for tech in TECHNOLOGIES:
        row(f"carriers dispatched {tech}", lambda t, tech=tech: (t["carriers_dispatched_by_tech"] or {}).get(tech),
            f"carriers_dispatched.{tech}")
    row("head-of-line max (s)", lambda t: t["head_of_line_max_s"], "head_of_line_max_s")
    row("head-of-line p90 (s)", lambda t: t["head_of_line_p90_s"], "head_of_line_p90_s")
    row("Stage E idle on empty queue (s)", lambda t: t["stage_e_idle_s"], "stage_e_idle_s")
    row("min free disk (GB)", lambda t: t["min_free_disk_gb"], "min_free_disk_gb")
    row("peak free-disk drop (GB)", lambda t: t["peak_free_disk_drop_gb"], "peak_free_disk_drop_gb")
    row("thermal-guard throttle time (s)", lambda t: t["throttled_s"], "throttled_s")
    undedup = [sid for sid in sweep_ids if result["timing"][sid]["stage_e_dedup_complete"] is False]
    if undedup:
        L += ["", "Serial radio time and Stage E decode totals for these sweeps are per-finding sums, not "
                  "per capture job (rows carry no capture_job_id; pre-M26): " + ", ".join(_short(s) for s in undedup)]
    L.append("")

    L += ["## 4. Verdict against gates (PROVISIONAL defaults; operator-settable)", "",
          "| gate | status | figures |", "|---|---|---|"]
    for g in result["verdict"]:
        L.append(f"| {g.name} | **{g.status}** | {g.detail} |")
    ok = all(g.status == "pass" for g in result["verdict"])
    L += ["", f"Overall: {'PASS' if ok else 'NOT PASSED'} (a gate that could not be evaluated is not a pass).", ""]
    return "\n".join(L)


def to_json(result: dict[str, Any]) -> dict[str, Any]:
    def track(t: CellTrack) -> dict[str, Any]:
        d = asdict(t)
        d["basis"], d["label"] = t.basis, t.label()
        return d

    return {
        "sweep_ids": result["sweep_ids"],
        "tracks": [track(t) for t in result["tracks"]],
        "recall": result["recall"], "recall_stats": recall_stats(result["recall"]),
        "losses": [
            {"cell": next(track(t) for t in result["tracks"] if t.key() == key),
             "per_sweep": {sid: asdict(la) for sid, la in per.items()}}
            for key, per in result["losses"].items()
        ],
        "timing": result["timing"], "timing_stats": result["timing_stats"],
        "completeness": result["completeness"],
        "settings": result["settings"], "settings_comparison": result["settings_comparison"],
        "settings_info": result["settings_info"], "unrecoverable_settings": list(UNRECOVERABLE_SETTINGS),
        "core_check": result["core_check"], "gates": result["gates"],
        "verdict": [asdict(g) for g in result["verdict"]],
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def refusals(
    comp: dict[str, dict[str, Any]], comparison: dict[str, Any], *,
    allow_mixed: bool, allow_incomplete: bool, missing: dict[str, list[str]],
) -> list[str]:
    out: list[str] = []
    for sid, items in missing.items():
        fatal = [m for m in items if "sweep directory" in m]
        if fatal:
            out.append(f"{sid}: {fatal[0]} not found")
    if not allow_incomplete:
        for sid, c in comp.items():
            if c["incomplete"]:
                out.append(f"{sid}: INCOMPLETE ({'; '.join(c['reasons'])}); use --allow-incomplete to include it")
    if not allow_mixed and comparison["differences"]:
        lines = [f"  {key}: " + "; ".join(f"{_short(s)}={json.dumps(v, separators=(',', ':'))}"
                                         for s, v in values.items())
                 for key, values in comparison["differences"].items()]
        out.append("recorded settings differ between sweeps (use --allow-mixed-settings to compare anyway):\n"
                   + "\n".join(lines))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-ids", nargs="+", required=True, help="sweeps to compare (two or more for CV)")
    parser.add_argument("--gates", type=Path, default=None,
                        help="JSON overriding DEFAULT_GATES (PROVISIONAL starting values; null disables a gate)")
    parser.add_argument("--json", type=Path, default=None, help="write the full structured result here")
    parser.add_argument("--allow-mixed-settings", action="store_true",
                        help="compare sweeps whose recorded settings differ (the differences are still listed)")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="include sweeps that are not complete or whose Stage C coverage is incomplete")
    parser.add_argument("--reference-core", type=Path, default=None,
                        help="core-set JSON from an earlier campaign (written by --write-core); the identity gate "
                             "requires every cell in it to be decoded in >= N-1 of N sweeps here")
    parser.add_argument("--write-core", type=Path, default=None,
                        help="write this campaign's core set (cells decoded in N of N sweeps) to this JSON file")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--survey-out", type=Path, default=DEFAULT_SURVEY_OUT)
    parser.add_argument("--truth-csv", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if len(set(args.sweep_ids)) != len(args.sweep_ids):
        parser.error("--sweep-ids contains a duplicate")
    gates = load_gates(args.gates)
    reference = json.loads(args.reference_core.read_text()) if args.reference_core else None

    conn = open_store_readonly(args.db)
    try:
        sweeps = {sid: load_sweep(conn, args.survey_out, sid) for sid in args.sweep_ids}
    finally:
        conn.close()

    truth_rows = identity_truth = None
    if args.truth_csv is None:
        logger.warning("no truth CSV was given; recall and truth marking not evaluated")
    elif args.truth_csv.exists():
        truth_rows = stc.load_truth_csv(args.truth_csv)
        identity_truth = stc.load_identity_truth(args.truth_csv)
    else:
        logger.warning("truth CSV %s not found; recall and truth marking not evaluated", args.truth_csv)

    result = analyse(sweeps, truth_rows=truth_rows, identity_truth=identity_truth, gates=gates,
                     reference_core=reference)
    problems = refusals(result["completeness"], result["settings_comparison"],
                        allow_mixed=args.allow_mixed_settings, allow_incomplete=args.allow_incomplete,
                        missing={sid: sd.missing for sid, sd in sweeps.items()})
    if problems:
        sys.stderr.write("REFUSED to compare these sweeps:\n" + "\n".join(f"- {p}" for p in problems) + "\n")
        return EXIT_REFUSED

    sys.stdout.write(render(result, mixed_allowed=args.allow_mixed_settings,
                            incomplete_allowed=args.allow_incomplete) + "\n")
    if args.json:
        args.json.write_text(json.dumps(to_json(result), indent=2, default=str))
    if args.write_core:
        args.write_core.write_text(json.dumps(core_to_json(result["tracks"], result["sweep_ids"]), indent=2))
    return EXIT_OK if all(g.status == "pass" for g in result["verdict"]) else EXIT_GATES


if __name__ == "__main__":
    raise SystemExit(main())
