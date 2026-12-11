#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare a survey's stored findings against a truth CSV of observed cells.

Ground truth is a CSV with `schema_version`, `finding_id`, `report_technology`,
`centre_frequency_hz`, `pci`, `bandwidth`, `plmn`, `decode_status`, and optional
`cell_id` columns -- rows with `decode_status == "decoded"` carry a decoded
identity, rows with `decode_status == "netmonster_observed"` are
presence-only (a channel was observed but no decoded identity was confirmed).

Two views, both offline and read-only (no hardware, no store writes):

1. **Store-level recall.** For each technology, how many truth carriers this
   project's own pipeline reached `decoded`/`partial`/`unverified`/
   `decode_failed` on, and how many have no finding at all within tolerance
   (LTE/WCDMA ±100 kHz, GSM ±1 kHz -- allowing small centre-frequency
   offsets while keeping GSM channels distinct). LTE additionally
   prefers a PCI match when the truth row and the observation both have one.
   `recall = decoded-with-identity / truth-with-identity` per CLAUDE.md rule
   8's spirit: a number that could hide a gap is not reported alone.

2. **Stage C leak view.** For each truth carrier with a decoded identity,
   whether Stage C's `classify/scores.jsonl` has any candidate row within
   ±600 kHz, and if so its best `surrogate_margin_db`/`score_db`/tier -- the
   per-stage view of where recall was lost (never classified, classified but
   below threshold, or classified but never dispatched/decoded).
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_DB = Path("cellscan_output.sqlite3")
DEFAULT_SURVEY_OUT = Path("survey_out")

TECHNOLOGIES = ("lte", "wcdma", "gsm")

# CLAUDE.md rule 1: not a decode-path constant (no spec value here), just the
# raster/measurement tolerance this comparison tool itself chose.
# GSM's 1 kHz tolerance allows sub-hertz centre offsets and is far below the
# 200 kHz channel raster, so distinct GSM channels cannot both match.
TOLERANCE_HZ = {"lte": 100_000.0, "wcdma": 100_000.0, "gsm": 1_000.0}
LEAK_TOLERANCE_HZ = 600_000.0

_TECH_NORMALIZE = {"LTE": "lte", "WCDMA/HSPA": "wcdma", "GSM": "gsm"}

_OUTCOME_RANK = {"decoded": 4, "partial": 3, "unverified": 2, "decode_failed": 1}


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TruthRow:
    finding_id: str
    technology: str  # normalized: lte / wcdma / gsm
    centre_hz: float
    decode_status: str  # "decoded" or "netmonster_observed"
    pci: int | None
    plmn: str | None
    bandwidth: str | None


@dataclass(frozen=True)
class Finding:
    """One survey_findings row, flattened with its observation's identity
    fields (pci, plmn) when it has one -- pure data, no sqlite.Row leaks past
    the loader so every comparison function below is independently testable.
    """

    technology: str
    centre_hz: float
    outcome: str
    pci: int | None
    plmn_mcc: str | None
    plmn_mnc: str | None


@dataclass(frozen=True)
class TechComparison:
    technology: str
    truth_total: int
    truth_with_identity: int
    reached: dict[str, list[TruthRow]]
    no_finding: list[TruthRow]
    recall_matched: list[TruthRow]

    @property
    def recall(self) -> float:
        if self.truth_with_identity == 0:
            return 0.0
        return len(self.recall_matched) / self.truth_with_identity


@dataclass(frozen=True)
class LeakRow:
    truth: TruthRow
    present: bool
    best_surrogate_margin_db: float | None
    best_score_db: float | None
    tier: str | None


# --------------------------------------------------------------------------
# Ground truth CSV
# --------------------------------------------------------------------------


def load_truth_csv(path: Path) -> list[TruthRow]:
    """Parse a truth CSV of observed cells.

    Read schema_version, finding_id, report_technology, centre_frequency_hz,
    decode_status, pci, plmn, and bandwidth; ignore any other columns.
    """
    rows: list[TruthRow] = []
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            if not raw.get("schema_version"):
                continue
            technology = _TECH_NORMALIZE.get((raw.get("report_technology") or "").strip())
            if technology is None:
                continue
            pci_raw = (raw.get("pci") or "").strip()
            pci = int(pci_raw) if pci_raw.lstrip("-").isdigit() else None
            plmn = (raw.get("plmn") or "").strip() or None
            if plmn in ("—", "-"):
                plmn = None
            bandwidth = (raw.get("bandwidth") or "").strip() or None
            if bandwidth in ("—", "-"):
                bandwidth = None
            rows.append(
                TruthRow(
                    finding_id=raw["finding_id"],
                    technology=technology,
                    centre_hz=float(raw["centre_frequency_hz"]),
                    decode_status=raw["decode_status"],
                    pci=pci,
                    plmn=plmn,
                    bandwidth=bandwidth,
                )
            )
    return rows


def truth_carriers(
    rows: list[TruthRow], technology: str, *, decoded_only: bool
) -> list[TruthRow]:
    """Unique truth carriers for one technology, deduped by centre frequency.

    When both a `decoded` and a `netmonster_observed` row exist at the same
    frequency, the `decoded` one wins the dedup (it is strictly more
    informative), regardless of `decoded_only`.
    """
    by_freq: dict[float, TruthRow] = {}
    for row in rows:
        if row.technology != technology:
            continue
        if decoded_only and row.decode_status != "decoded":
            continue
        existing = by_freq.get(row.centre_hz)
        if existing is None or (
            existing.decode_status != "decoded" and row.decode_status == "decoded"
        ):
            by_freq[row.centre_hz] = row
    return sorted(by_freq.values(), key=lambda r: r.centre_hz)


# --------------------------------------------------------------------------
# Store-level comparison
# --------------------------------------------------------------------------


def load_findings(conn: sqlite3.Connection, sweep_id: str) -> list[Finding]:
    rows = conn.execute(
        """
        SELECT f.technology, f.centre_freq_hz, f.outcome, o.pci, o.plmn_mcc, o.plmn_mnc
        FROM survey_findings f
        JOIN sweeps s ON s.id = f.sweep_ref
        LEFT JOIN observations o ON o.id = f.observation_ref
        WHERE s.sweep_id = ?
        """,
        (sweep_id,),
    ).fetchall()
    out: list[Finding] = []
    for row in rows:
        if row["technology"] is None:
            continue
        out.append(
            Finding(
                technology=row["technology"],
                centre_hz=row["centre_freq_hz"],
                outcome=row["outcome"],
                pci=row["pci"],
                plmn_mcc=row["plmn_mcc"],
                plmn_mnc=row["plmn_mnc"],
            )
        )
    return out


def match_truth_to_finding(
    truth: TruthRow, findings: list[Finding], tolerance_hz: float
) -> Finding | None:
    """The best finding within tolerance of `truth`, or None.

    "Best" means: prefer a PCI match when `truth` and a candidate both carry
    a PCI (LTE only, per the task spec -- GSM/WCDMA truth rows here never
    carry one), then prefer the strongest outcome (decoded > partial >
    unverified > decode_failed).
    """
    candidates = [
        f
        for f in findings
        if f.technology == truth.technology
        and abs(f.centre_hz - truth.centre_hz) <= tolerance_hz
        and f.outcome in _OUTCOME_RANK
    ]
    if not candidates:
        return None
    if truth.pci is not None:
        pci_matches = [f for f in candidates if f.pci == truth.pci]
        if pci_matches:
            candidates = pci_matches
    candidates.sort(key=lambda f: _OUTCOME_RANK[f.outcome], reverse=True)
    return candidates[0]


def compare_technology(
    truth_rows: list[TruthRow], findings: list[Finding], technology: str
) -> TechComparison:
    tolerance = TOLERANCE_HZ[technology]
    full = truth_carriers(truth_rows, technology, decoded_only=False)
    identity = truth_carriers(truth_rows, technology, decoded_only=True)

    reached: dict[str, list[TruthRow]] = {}
    no_finding: list[TruthRow] = []
    for truth in full:
        match = match_truth_to_finding(truth, findings, tolerance)
        if match is None:
            no_finding.append(truth)
        else:
            reached.setdefault(match.outcome, []).append(truth)

    recall_matched: list[TruthRow] = []
    for truth in identity:
        match = match_truth_to_finding(truth, findings, tolerance)
        if match is not None and match.outcome == "decoded":
            recall_matched.append(truth)

    return TechComparison(
        technology=technology,
        truth_total=len(full),
        truth_with_identity=len(identity),
        reached=reached,
        no_finding=no_finding,
        recall_matched=recall_matched,
    )


# --------------------------------------------------------------------------
# Stage C leak view
# --------------------------------------------------------------------------


def load_scores(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def best_score_for_tech(row: dict[str, Any], technology: str) -> dict[str, Any] | None:
    candidates = [s for s in row.get("scores", []) if s.get("technology") == technology]
    if not candidates:
        return None
    return max(candidates, key=lambda s: s["surrogate_margin_db"])


def classify_leak(
    truth: TruthRow, scores_rows: list[dict[str, Any]], tolerance_hz: float = LEAK_TOLERANCE_HZ
) -> LeakRow:
    near = [r for r in scores_rows if abs(r["centre_hz"] - truth.centre_hz) <= tolerance_hz]
    best: dict[str, Any] | None = None
    for row in near:
        candidate = best_score_for_tech(row, truth.technology)
        if candidate is None:
            continue
        if best is None or candidate["surrogate_margin_db"] > best["surrogate_margin_db"]:
            best = candidate
    if best is None:
        return LeakRow(
            truth=truth, present=bool(near),
            best_surrogate_margin_db=None, best_score_db=None, tier=None,
        )
    return LeakRow(
        truth=truth,
        present=True,
        best_surrogate_margin_db=best["surrogate_margin_db"],
        best_score_db=best["score_db"],
        tier=(best.get("detail") or {}).get("tier"),
    )


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _freq_list(rows: list[TruthRow]) -> str:
    return ", ".join(f"{r.centre_hz / 1e6:g}" for r in rows)


def render_compare_markdown(comparisons: dict[str, TechComparison]) -> str:
    lines = ["## Store-level recall vs. NetMonster ground truth", ""]
    lines.append(
        "| technology | truth carriers | truth w/ identity | decoded | partial | "
        "unverified | decode_failed | no finding | recall |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for tech in TECHNOLOGIES:
        c = comparisons.get(tech)
        if c is None:
            continue
        decoded = c.reached.get("decoded", [])
        partial = c.reached.get("partial", [])
        unverified = c.reached.get("unverified", [])
        decode_failed = c.reached.get("decode_failed", [])
        lines.append(
            f"| {tech.upper()} | {c.truth_total} | {c.truth_with_identity} | "
            f"{len(decoded)}/{c.truth_with_identity} | {len(partial)} | {len(unverified)} | "
            f"{len(decode_failed)} | {len(c.no_finding)} | "
            f"{len(c.recall_matched)}/{c.truth_with_identity} ({c.recall:.0%}) |"
        )
    lines.append("")
    for tech in TECHNOLOGIES:
        c = comparisons.get(tech)
        if c is None:
            continue
        decoded = c.reached.get("decoded", [])
        lines.append(f"**{tech.upper()}**")
        lines.append(f"- decoded: {_freq_list(decoded) or '(none)'}")
        if c.reached.get("partial"):
            lines.append(f"- partial: {_freq_list(c.reached['partial'])}")
        if c.reached.get("unverified"):
            lines.append(f"- unverified: {_freq_list(c.reached['unverified'])}")
        if c.reached.get("decode_failed"):
            lines.append(f"- decode_failed: {_freq_list(c.reached['decode_failed'])}")
        if c.no_finding:
            lines.append(f"- no finding within tolerance: {_freq_list(c.no_finding)}")
        lines.append("")
    return "\n".join(lines)


def render_leak_markdown(leak_rows: dict[str, list[LeakRow]]) -> str:
    lines = ["## Stage C leak view (classify/scores.jsonl, ±600 kHz)", ""]
    lines.append(
        "| technology | truth freq (MHz) | present in scores | best surrogate_margin_db | "
        "best score_db | tier |"
    )
    lines.append("|---|---|---|---|---|---|")
    for tech in TECHNOLOGIES:
        rows = leak_rows.get(tech)
        if not rows:
            continue
        for leak in rows:
            margin = "—" if leak.best_surrogate_margin_db is None else f"{leak.best_surrogate_margin_db:.2f}"
            score = "—" if leak.best_score_db is None else f"{leak.best_score_db:.2f}"
            tier = leak.tier or "—"
            lines.append(
                f"| {tech.upper()} | {leak.truth.centre_hz / 1e6:g} | "
                f"{'yes' if leak.present else 'NO'} | {margin} | {score} | {tier} |"
            )
    lines.append("")
    return "\n".join(lines)


def _truth_row_to_json(row: TruthRow) -> dict[str, Any]:
    return asdict(row)


def to_json_payload(
    comparisons: dict[str, TechComparison], leak_rows: dict[str, list[LeakRow]]
) -> dict[str, Any]:
    payload: dict[str, Any] = {"comparisons": {}, "leaks": {}}
    for tech, c in comparisons.items():
        payload["comparisons"][tech] = {
            "truth_total": c.truth_total,
            "truth_with_identity": c.truth_with_identity,
            "reached": {
                outcome: [_truth_row_to_json(r) for r in rows]
                for outcome, rows in c.reached.items()
            },
            "no_finding": [_truth_row_to_json(r) for r in c.no_finding],
            "recall_matched": [_truth_row_to_json(r) for r in c.recall_matched],
            "recall": c.recall,
        }
    for tech, rows in leak_rows.items():
        payload["leaks"][tech] = [
            {
                "truth": _truth_row_to_json(leak.truth),
                "present": leak.present,
                "best_surrogate_margin_db": leak.best_surrogate_margin_db,
                "best_score_db": leak.best_score_db,
                "tier": leak.tier,
            }
            for leak in rows
        ]
    return payload


# --------------------------------------------------------------------------
# Exact identity agreement (M26) -- added beside the historical metric, which
# is untouched. Promoted from
# artifacts/principal_review_20261003/baseline/exact_identity_check.py.
# --------------------------------------------------------------------------
#
# The historical metric above asks "is there a decoded finding on this
# carrier"; `match_truth_to_finding` prefers a PCI match but falls back to any
# cell on the carrier and never compares cell identity, so a carrier can score
# as recalled while every reported cell is a different one. This asks the
# stricter question: is there a *decoded* finding within tolerance whose PCI
# and cell identity equal the truth row's, for whichever of the two the truth row carries. Several cells
# on one carrier are all considered (CLAUDE.md rule 11, no argmax); a match is
# any one of them. A truth row carrying neither a PCI nor a cell identity (a
# PLMN-only row) cannot be matched exactly and is listed as such, not dropped.


@dataclass(frozen=True)
class IdentityTruth:
    finding_id: str
    technology: str
    centre_hz: float
    pci: int | None
    cell_id: int | str | None
    plmn: str | None

    @property
    def basis(self) -> str:
        if self.cell_id is not None:
            return "pci_and_cell_id" if self.pci is not None else "cell_id_only"
        return "pci_only" if self.pci is not None else "plmn_only"


@dataclass(frozen=True)
class IdentityFinding:
    technology: str
    centre_hz: float
    outcome: str
    pci: int | None
    cell_id: int | str | None


def _norm_cell_id(value: Any) -> int | str | None:
    if value is None:
        return None
    text = str(value).strip()
    try:
        return int(text, 0)
    except ValueError:
        return text.upper()


def load_identity_truth(path: Path) -> list[IdentityTruth]:
    """Decoded truth rows that carry any identity field, one per
    (technology, centre) -- the first in file order wins, as in the review's
    `exact_identity_check.py`."""
    rows: list[IdentityTruth] = []
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            technology = _TECH_NORMALIZE.get((raw.get("report_technology") or "").strip())
            if technology is None or raw.get("decode_status") != "decoded":
                continue
            cell_id = (raw.get("cell_id") or "").strip()
            if cell_id in ("", "—", "-"):
                cell_id = ""
            pci_raw = (raw.get("pci") or "").strip()
            pci = int(pci_raw) if pci_raw.isdigit() else None
            plmn = (raw.get("plmn") or "").strip().replace("-", "") or None
            if not cell_id and pci is None and plmn is None:
                continue
            rows.append(IdentityTruth(
                finding_id=raw["finding_id"], technology=technology,
                centre_hz=float(raw["centre_frequency_hz"]), pci=pci,
                cell_id=_norm_cell_id(cell_id) if cell_id else None, plmn=plmn,
            ))
    out: list[IdentityTruth] = []
    seen: set[tuple[str, float]] = set()
    for row in rows:
        key = (row.technology, row.centre_hz)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def load_identity_findings(conn: sqlite3.Connection, sweep_id: str) -> list[IdentityFinding]:
    rows = conn.execute(
        """
        SELECT f.technology, f.centre_freq_hz, f.outcome, o.pci, o.cell_id
        FROM survey_findings f
        JOIN sweeps s ON s.id = f.sweep_ref
        LEFT JOIN observations o ON o.id = f.observation_ref
        WHERE s.sweep_id = ?
        """,
        (sweep_id,),
    ).fetchall()
    return [
        IdentityFinding(
            technology=r["technology"], centre_hz=r["centre_freq_hz"],
            outcome=r["outcome"], pci=r["pci"], cell_id=r["cell_id"],
        )
        for r in rows if r["technology"] is not None
    ]


def identity_matches(truth: IdentityTruth, finding: IdentityFinding) -> bool:
    """One decoded finding agrees with `truth` on every identity field the
    truth row carries. A PLMN-only truth row never matches."""
    if finding.outcome != "decoded":
        return False
    if truth.cell_id is None and truth.pci is None:
        return False
    if truth.pci is not None and finding.pci != truth.pci:
        return False
    if truth.cell_id is not None and _norm_cell_id(finding.cell_id) != truth.cell_id:
        return False
    return True


@dataclass(frozen=True)
class IdentityComparison:
    technology: str
    truth_n: int
    exact: list[tuple[IdentityTruth, list[IdentityFinding]]]
    misses: list[tuple[IdentityTruth, list[IdentityFinding]]]
    """Each miss carries the findings that were on the carrier, so a reader
    sees what was reported there instead of the truth identity."""


def compare_identity(
    truth_rows: list[IdentityTruth], findings: list[IdentityFinding], technology: str
) -> IdentityComparison:
    tolerance = TOLERANCE_HZ[technology]
    exact: list[tuple[IdentityTruth, list[IdentityFinding]]] = []
    misses: list[tuple[IdentityTruth, list[IdentityFinding]]] = []
    mine = [t for t in truth_rows if t.technology == technology]
    for truth in mine:
        on_carrier = [
            f for f in findings
            if f.technology == technology and abs(f.centre_hz - truth.centre_hz) <= tolerance
        ]
        agreeing = [f for f in on_carrier if identity_matches(truth, f)]
        (exact if agreeing else misses).append((truth, agreeing or on_carrier))
    return IdentityComparison(technology, len(mine), exact, misses)


def audit_tags_for_truth(
    truth: IdentityTruth, scores_rows: list[dict[str, Any]]
) -> list[str]:
    """Audit-list tags for the candidate at a truth carrier (M26). Taken from
    the sweep's `audit_tag` row key when its rows carry one; otherwise (a
    sweep from before M26) derived from the same lists the classifier merged,
    imported lazily so this tool stays light."""
    tolerance = TOLERANCE_HZ[truth.technology]
    near = [r for r in scores_rows if abs(r["centre_hz"] - truth.centre_hz) <= tolerance]
    tagged = [r for r in near if "audit_tag" in r]
    if tagged:
        return sorted({t for r in tagged for t in r["audit_tag"]})
    try:
        from tools.survey_classify import audit_tags_for
    except ModuleNotFoundError:      # run as `python tools/survey_truth_compare.py`
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from tools.survey_classify import audit_tags_for

    return audit_tags_for(truth.centre_hz)


def render_identity_markdown(
    sweep_id: str,
    comparisons: dict[str, IdentityComparison],
    historical: dict[str, TechComparison],
    audit: dict[tuple[str, float], list[str]],
) -> str:
    lines = [f"## Exact identity agreement vs. NetMonster ground truth ({sweep_id})", ""]
    lines.append(
        "Carrier recall is the historical metric above (a decoded finding on the "
        "carrier). Exact identity requires a decoded finding whose PCI and cell "
        "identity equal the truth row's. The two use different denominators."
    )
    lines.append("")
    lines.append(
        "| technology | carrier recall (historical) | identity truth rows | exact identity |"
    )
    lines.append("|---|---|---|---|")
    for tech in TECHNOLOGIES:
        c = comparisons.get(tech)
        h = historical.get(tech)
        if c is None or h is None:
            continue
        lines.append(
            f"| {tech.upper()} | {len(h.recall_matched)}/{h.truth_with_identity} | "
            f"{c.truth_n} | {len(c.exact)}/{c.truth_n} |"
        )
    lines.append("")
    for tech in TECHNOLOGIES:
        c = comparisons.get(tech)
        if c is None or not c.truth_n:
            continue
        lines.append(f"**{tech.upper()}**")
        for truth, found in c.exact:
            lines.append(
                f"- exact: {truth.centre_hz / 1e6:g} MHz ({truth.basis})"
                + _audit_note(audit, truth)
            )
        for truth, on_carrier in c.misses:
            reported = ", ".join(
                f"{f.outcome} pci={f.pci} cell_id={f.cell_id}" for f in on_carrier
            ) or "nothing reported"
            expected = f"pci={truth.pci} cell_id={truth.cell_id}"
            lines.append(
                f"- miss: {truth.centre_hz / 1e6:g} MHz ({truth.basis}) expected {expected}; "
                f"on carrier: {reported}" + _audit_note(audit, truth)
            )
        lines.append("")
    return "\n".join(lines)


def _audit_note(audit: dict[tuple[str, float], list[str]], truth: IdentityTruth) -> str:
    tags = audit.get((truth.technology, truth.centre_hz)) or []
    return f" [audit frequency: {', '.join(tags)}]" if tags else ""


def identity_to_json(
    sweep_id: str,
    comparisons: dict[str, IdentityComparison],
    audit: dict[tuple[str, float], list[str]],
) -> dict[str, Any]:
    def one(truth: IdentityTruth, found: list[IdentityFinding]) -> dict[str, Any]:
        return {
            "mhz": truth.centre_hz / 1e6, "truth_pci": truth.pci,
            "truth_cell_id": truth.cell_id, "identity_basis": truth.basis,
            "audit_tag": audit.get((truth.technology, truth.centre_hz)) or [],
            "on_carrier": [
                {"outcome": f.outcome, "pci": f.pci, "cell_id": f.cell_id} for f in found
            ],
        }

    return {
        "sweep_id": sweep_id,
        "by_technology": {
            tech: {
                "identity_truth_n": c.truth_n,
                "exact_identity_n": len(c.exact),
                "matches": [one(t, f) for t, f in c.exact],
                "misses": [one(t, f) for t, f in c.misses],
            }
            for tech, c in comparisons.items()
        },
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--truth-csv", type=Path, required=True,
                        help="CSV of observed cells with the columns described above")
    parser.add_argument("--sweep-id", default=None,
                        help="omit to compare against every sweep in the store")
    parser.add_argument("--survey-out", type=Path, default=DEFAULT_SURVEY_OUT)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--no-identity", action="store_true",
                        help="print only the historical carrier-level output (M26 appends "
                             "an exact identity section after it by default)")
    parser.add_argument("--identity-json", type=Path, default=None,
                        help="write the exact identity comparison for every sweep here; "
                             "kept apart from --json so that file is unchanged")
    args = parser.parse_args(argv)

    truth_rows = load_truth_csv(args.truth_csv)

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    try:
        if args.sweep_id:
            sweep_ids = [args.sweep_id]
        else:
            sweep_ids = [r["sweep_id"] for r in conn.execute("SELECT sweep_id FROM sweeps")]

        findings: list[Finding] = []
        findings_by_sweep: dict[str, list[Finding]] = {}
        identity_findings: dict[str, list[IdentityFinding]] = {}
        for sweep_id in sweep_ids:
            findings_by_sweep[sweep_id] = load_findings(conn, sweep_id)
            findings.extend(findings_by_sweep[sweep_id])
            if not args.no_identity or args.identity_json:
                identity_findings[sweep_id] = load_identity_findings(conn, sweep_id)
    finally:
        conn.close()

    comparisons = {
        tech: compare_technology(truth_rows, findings, tech) for tech in TECHNOLOGIES
    }
    print(f"Sweep(s): {', '.join(sweep_ids)}\n")
    print(render_compare_markdown(comparisons))

    leak_rows: dict[str, list[LeakRow]] = {}
    for sweep_id in sweep_ids:
        scores_path = args.survey_out / sweep_id / "classify" / "scores.jsonl"
        scores = load_scores(scores_path)
        if not scores:
            continue
        for tech in TECHNOLOGIES:
            identity_truth = truth_carriers(truth_rows, tech, decoded_only=True)
            leaks = [classify_leak(t, scores) for t in identity_truth]
            leak_rows.setdefault(tech, [])
            # keep the strongest reading per frequency across sweeps
            by_freq = {r.truth.centre_hz: r for r in leak_rows[tech]}
            for leak in leaks:
                existing = by_freq.get(leak.truth.centre_hz)
                if existing is None or (
                    (existing.best_surrogate_margin_db or float("-inf"))
                    < (leak.best_surrogate_margin_db or float("-inf"))
                ):
                    by_freq[leak.truth.centre_hz] = leak
            leak_rows[tech] = sorted(by_freq.values(), key=lambda r: r.truth.centre_hz)

    if leak_rows:
        print(render_leak_markdown(leak_rows))
    else:
        print("## Stage C leak view\n\n(no classify/scores.jsonl found for the given sweep(s))\n")

    if identity_findings:
        identity_truth = load_identity_truth(args.truth_csv)
        identity_payload: list[dict[str, Any]] = []
        for sweep_id in sweep_ids:
            sweep_findings = [f for f in findings_by_sweep.get(sweep_id, [])]
            scores = load_scores(args.survey_out / sweep_id / "classify" / "scores.jsonl")
            audit = {
                (t.technology, t.centre_hz): tags
                for t in identity_truth
                if (tags := audit_tags_for_truth(t, scores))
            }
            per_tech = {
                tech: compare_identity(identity_truth, identity_findings[sweep_id], tech)
                for tech in TECHNOLOGIES
            }
            historical = {
                tech: compare_technology(truth_rows, sweep_findings, tech)
                for tech in TECHNOLOGIES
            }
            if not args.no_identity:
                print(render_identity_markdown(sweep_id, per_tech, historical, audit))
            identity_payload.append(identity_to_json(sweep_id, per_tech, audit))
        if args.identity_json:
            args.identity_json.write_text(json.dumps(identity_payload, indent=2))

    if args.json:
        args.json.write_text(json.dumps(to_json_payload(comparisons, leak_rows), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
