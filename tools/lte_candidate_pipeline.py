#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cluster LTE candidates, localise, and dispatch decodes.

Offline: reads a session's evidence and retained IQ without changing source
captures or manifests. Candidates are tiered, grouped by frequency, and
cluster members are tried in score order until a decode succeeds. Run dispatch
serially to avoid resource contention between decoder processes.

Subcommands:
    dispatch  tier and cluster evidence, decode candidates, and write records
    report    summarize recall, decode outcomes, and processing cost

Example:
    python tools/lte_candidate_pipeline.py dispatch --session-dir survey_out/SESSION
    python tools/lte_candidate_pipeline.py report --input PATH [PATH ...]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

from cellscan.survey.lte_localize import MEMBER_TIMEOUT_S
from cellscan.survey.lte_pss import candidate_tier

logger = logging.getLogger("cellscan.survey.lte_candidate_pipeline")

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Candidate grouping radius. Adjust for the input raster and capture set.
CLUSTER_GAP_HZ = 500_000.0

# Timeout comes from the shared localization policy.

COUNTED_POSITIVES_HZ: dict[float, str] = {}
UNCERTAIN_POSITIVE_HZ: float | None = None
FROZEN_NEGATIVE_CONTROLS_HZ: dict[float, str] = {}
DISPROOF_TOLERANCE_HZ = 200_000.0
"""Cluster LTE candidates, localise, and dispatch decodes.

Offline: reads a session's evidence and retained IQ without changing source
captures or manifests. Candidates are tiered, grouped by frequency, and
cluster members are tried in score order until a decode succeeds. Run dispatch
serially to avoid resource contention between decoder processes.

Subcommands:
    dispatch  tier and cluster evidence, decode candidates, and write records
    report    summarize recall, decode outcomes, and processing cost

Example:
    python tools/lte_candidate_pipeline.py dispatch --session-dir survey_out/SESSION
    python tools/lte_candidate_pipeline.py report --input PATH [PATH ...]
"""


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, _REPO_ROOT / "tools" / filename
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_evidence(path: Path) -> list[dict]:
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tier_evidence(rows: list[dict]) -> list[dict]:
    """Add margin and candidate tier to each evidence row."""
    out = []
    for r in rows:
        margin_db = r["best_ptf_db"] - r["surrogate_best_db"]
        tier = candidate_tier(r["best_ptf_db"], margin_db, r["fold_period_ms"])
        out.append({**r, "margin_db": round(margin_db, 2), "tier": tier})
    return out


def cluster_candidates(rows: list[dict], gap_hz: float = CLUSTER_GAP_HZ) -> list[dict]:
    """Group adjacent candidate centres whose gaps do not exceed `gap_hz`."""
    ordered = sorted(rows, key=lambda r: r["centre_hz"])
    groups: list[list[dict]] = []
    for r in ordered:
        if groups and (r["centre_hz"] - groups[-1][-1]["centre_hz"]) <= gap_hz:
            groups[-1].append(r)
        else:
            groups.append([r])

    clusters = []
    for members in groups:
        freqs = [m["centre_hz"] for m in members]
        low, high = min(freqs), max(freqs)
        clusters.append({
            "centre_hz": (low + high) / 2.0,
            "span_low_hz": low,
            "span_high_hz": high,
            "span_width_hz": round(high - low, 1),
            "tier": "normal" if any(m["tier"] == "normal" for m in members) else "weak",
            "n_members": len(members),
            "member_centres_hz": freqs,
            "best_margin_db": round(max(m["margin_db"] for m in members), 2),
            "fold_periods_ms": sorted({m["fold_period_ms"] for m in members}),
        })
    return clusters


def _member_margins(candidates: list[dict], cluster: dict) -> list[float]:
    """Return each member centre's recorded margin in cluster order."""
    by_freq = {c["centre_hz"]: c["margin_db"] for c in candidates}
    return [by_freq[f] for f in cluster["member_centres_hz"]]


def scan_cluster(cluster: dict, candidates: list[dict], decode_fn) -> dict:
    """Try member centres from highest margin down until one decodes."""
    margin_by_member = dict(zip(cluster["member_centres_hz"],
                                _member_margins(candidates, cluster)))
    ordered = sorted(cluster["member_centres_hz"],
                     key=lambda f: -margin_by_member.get(f, -999))

    attempts = []
    decode = None
    for centre_hz in ordered:
        d = decode_fn(centre_hz)
        attempts.append(d)
        if d.get("outcome") == "cell_found":
            decode = d
            break
    if decode is None:
        decode = attempts[-1]

    resolution = resolve_outcome(cluster["centre_hz"], decode.get("outcome", ""))
    return {
        **cluster, **decode, "resolution": resolution,
        "n_attempts": len(attempts),
        "attempted_centres_hz": [a["centre_hz"] for a in attempts],
        "attempts_elapsed_s": round(sum(a.get("elapsed_s") or 0.0 for a in attempts), 1),
    }


def resolve_outcome(centre_hz: float, decode_outcome: str) -> str:
    """Return confirmed, disproved, or unresolved based on decode and truth."""
    if decode_outcome == "cell_found":
        return "confirmed"
    nearest = min(
        FROZEN_NEGATIVE_CONTROLS_HZ, key=lambda f: abs(f - centre_hz), default=None
    )
    if nearest is not None and abs(nearest - centre_hz) <= DISPROOF_TOLERANCE_HZ:
        return "disproved"
    return "unresolved"


def run_dispatch(args: argparse.Namespace) -> int:
    lcd = _load_module("_lte_candidate_decode", "lte_candidate_decode.py")
    sc = lcd._load_survey_classify()

    base, manifest = lcd.load_manifest(args.session_dir)
    captures = manifest["captures"]
    dwell_s = manifest.get("dwell_s", 0.25)
    window_s = args.window_s or dwell_s

    evidence_path = args.evidence or (base / "lte_evidence.jsonl")
    rows = tier_evidence(load_evidence(evidence_path))
    candidates = [r for r in rows if r["tier"] != "none"]
    logger.info(
        "%s: %d evidence rows, %d candidates (%d normal, %d weak) -> clustering",
        evidence_path, len(rows), len(candidates),
        sum(1 for r in candidates if r["tier"] == "normal"),
        sum(1 for r in candidates if r["tier"] == "weak"),
    )

    from cellscan.survey.detection_thresholds import threshold_for
    from cellscan.survey.hypotheses import Technology
    provenance = threshold_for(Technology.LTE).as_record()

    clusters = cluster_candidates(candidates, args.cluster_gap_hz)
    logger.info(
        "%d raw candidates -> %d clusters (%d normal, %d weak)",
        len(candidates), len(clusters),
        sum(1 for c in clusters if c["tier"] == "normal"),
        sum(1 for c in clusters if c["tier"] == "weak"),
    )

    def decode_fn(centre_hz: float) -> dict:
        return lcd.decode_candidate(
            centre_hz, captures, sc, window_s,
            timeout_s=args.member_timeout_s, provenance=provenance,
        )

    output_rows = []
    for cluster in clusters:
        row = scan_cluster(cluster, candidates, decode_fn)
        output_rows.append(row)
        logger.info(
            "cluster %.3f MHz [%s, %d members, span %.0f kHz]: %d attempt(s), "
            "found at %.3f MHz -> %s -> %s",
            cluster["centre_hz"] / 1e6, cluster["tier"], cluster["n_members"],
            cluster["span_width_hz"] / 1e3, row["n_attempts"],
            row.get("centre_hz", float("nan")) / 1e6,
            row.get("outcome"), row["resolution"],
        )

    output = args.output or (base / "lte_candidate_pipeline.jsonl")
    with output.open("w") as fh:
        for row in output_rows:
            fh.write(json.dumps(row) + "\n")

    confirmed = sum(1 for r in output_rows if r["resolution"] == "confirmed")
    total_attempts = sum(r["n_attempts"] for r in output_rows)
    total_elapsed = sum(r["attempts_elapsed_s"] for r in output_rows)
    logger.info(
        "%d/%d clusters confirmed; %d decode attempts over %d candidates "
        "(%d clusters resolved without scanning every member) in %.0f s -> %s",
        confirmed, len(output_rows), total_attempts, len(candidates),
        sum(1 for r in output_rows if r["n_attempts"] < r["n_members"]),
        total_elapsed, output,
    )
    return 0


def _covers(cluster: dict, target_hz: float) -> bool:
    return cluster["span_low_hz"] - CLUSTER_GAP_HZ / 2 <= target_hz <= (
        cluster["span_high_hz"] + CLUSTER_GAP_HZ / 2
    )


def run_report(args: argparse.Namespace) -> int:
    sessions: dict[str, list[dict]] = {}
    for path in args.input:
        sessions[str(path)] = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

    print(f"=== candidate recall (of {len(COUNTED_POSITIVES_HZ)} counted positives) ===")
    for path, rows in sessions.items():
        found = []
        for target, label in COUNTED_POSITIVES_HZ.items():
            hit = [r for r in rows if _covers(r, target)]
            tiers = sorted({r["tier"] for r in hit})
            found.append((target, label, tiers))
        n_any = sum(1 for _, _, t in found if t)
        n_normal = sum(1 for _, _, t in found if "normal" in t)
        print(f"  {path}: {n_any}/{len(COUNTED_POSITIVES_HZ)} surfaced as a "
              f"candidate ({n_normal} normal, {n_any - n_normal} weak-only)")
        for target, label, tiers in found:
            status = "/".join(tiers) if tiers else "MISSED"
            print(f"    {target/1e6:9.3f} MHz [{label}]: {status}")
        if UNCERTAIN_POSITIVE_HZ is not None:
            uncertain = [r for r in rows if _covers(r, UNCERTAIN_POSITIVE_HZ)]
            u_tiers = sorted({r["tier"] for r in uncertain})
            print(f"    optional control: {'/'.join(u_tiers) if u_tiers else 'MISSED'}")

    print()
    print("=== decoder-confirmed precision, unresolved rate, processing cost ===")
    for tier in ("normal", "weak"):
        all_rows = [r for rows in sessions.values() for r in rows if r["tier"] == tier]
        if not all_rows:
            print(f"  {tier}: no clusters")
            continue
        confirmed = sum(1 for r in all_rows if r["resolution"] == "confirmed")
        disproved = sum(1 for r in all_rows if r["resolution"] == "disproved")
        unresolved = sum(1 for r in all_rows if r["resolution"] == "unresolved")
        decided = confirmed + disproved  # denominator that excludes "unresolved"
        precision = confirmed / decided if decided else float("nan")
        elapsed = sum(r.get("attempts_elapsed_s", 0.0) or 0.0 for r in all_rows)
        n_decode_attempts = sum(r.get("n_attempts", 1) for r in all_rows)
        print(f"  {tier}: {len(all_rows)} clusters, {n_decode_attempts} decode "
              f"attempts | {confirmed} confirmed, {disproved} disproved, "
              f"{unresolved} unresolved | "
              f"precision (of decided) {precision:.2f} | "
              f"unresolved rate {unresolved/len(all_rows):.2f} | "
              f"{elapsed:.0f} s decode time")

    print()
    print("=== processing cost: decode attempts vs. raw candidates avoided ===")
    for path, rows in sessions.items():
        n_clusters = len(rows)
        n_members = sum(r["n_members"] for r in rows)
        n_attempts = sum(r.get("n_attempts", 1) for r in rows)
        elapsed = sum(r.get("attempts_elapsed_s", 0.0) or 0.0 for r in rows)
        print(f"  {path}: {n_members} raw candidates ({n_clusters} clusters) -> "
              f"{n_attempts} decode attempts ({n_members - n_attempts} avoided), "
              f"{elapsed:.0f} s decode time")

    if args.json_out:
        summary = {
            "sessions": {p: len(r) for p, r in sessions.items()},
            "by_tier": {
                tier: {
                    "n_clusters": len(rows),
                    "confirmed": sum(1 for r in rows if r["resolution"] == "confirmed"),
                    "disproved": sum(1 for r in rows if r["resolution"] == "disproved"),
                    "unresolved": sum(1 for r in rows if r["resolution"] == "unresolved"),
                }
                for tier in ("normal", "weak")
                for rows in [[r for rr in sessions.values() for r in rr if r["tier"] == tier]]
            },
        }
        args.json_out.write_text(json.dumps(summary, indent=2))
        logger.info("summary -> %s", args.json_out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dispatch", "report"))
    parser.add_argument("--session-dir", type=Path,
                        help="dispatch: the Stage C / Stage F session to read "
                             "lte_evidence.jsonl and the capture manifest from")
    parser.add_argument("--evidence", type=Path, default=None,
                        help="dispatch: override the evidence file path")
    parser.add_argument("--input", type=Path, nargs="+",
                        help="report: one or more dispatch outputs")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None,
                        help="report: also write the summary as JSON")
    parser.add_argument("--window-s", type=float, default=None)
    parser.add_argument("--cluster-gap-hz", type=float, default=CLUSTER_GAP_HZ)
    parser.add_argument("--member-timeout-s", type=float, default=MEMBER_TIMEOUT_S,
                        help="dispatch: per-member srsue timeout while scanning "
                             "a cluster; see MEMBER_TIMEOUT_S's justification")
    parser.add_argument("--truth-config", type=Path, default=None,
                        help="optional local JSON with positives_hz, "
                             "uncertain_positive_hz, and negative_controls_hz")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    global COUNTED_POSITIVES_HZ, UNCERTAIN_POSITIVE_HZ, FROZEN_NEGATIVE_CONTROLS_HZ
    if args.truth_config is not None:
        try:
            truth = json.loads(args.truth_config.read_text(encoding="utf-8"))
            COUNTED_POSITIVES_HZ = {
                float(k): str(v) for k, v in truth.get("positives_hz", {}).items()
            }
            value = truth.get("uncertain_positive_hz")
            UNCERTAIN_POSITIVE_HZ = float(value) if value is not None else None
            FROZEN_NEGATIVE_CONTROLS_HZ = {
                float(k): str(v) for k, v in truth.get("negative_controls_hz", {}).items()
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            parser.error(f"invalid --truth-config: {exc}")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "dispatch" and args.session_dir is None:
        parser.error("dispatch needs --session-dir")
    if args.command == "report" and not args.input:
        parser.error("report needs --input")
    return {"dispatch": run_dispatch, "report": run_report}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
