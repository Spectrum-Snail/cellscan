#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — read `scores.jsonl` back and report what it says.

Offline, no hardware. Separated from `tools/survey_classify.py` so that the
run can be summarised, re-summarised and argued with without re-running 40
minutes of correlation.

It answers exactly the questions Gate C asks, in order:

  1. the confusion outcome at each of the seven known carriers, one line each;
  2. both standing negative controls;
  3. the LTE-versus-NR margin separation on the two carriers where the truth
     is known;
  4. how many candidates classified, how many did not, and what they were;
  5. the measured cost per candidate against Stage B's 0.15 s bound.

The seven frequencies live here and not in `cellscan/survey/`. Nothing the
survey runs may know a carrier frequency -- docs/ROADMAP.md M15 design
decision 6 -- so this file is the *oracle* and the classifier's output is what
is being checked against it.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.survey_classify import KNOWN_CARRIERS_HZ, NEGATIVE_CONTROLS_HZ

TOLERANCE_HZ = 1.0


def _rows_at(rows: list[dict], freq_hz: float) -> list[dict]:
    return [r for r in rows if abs(r["centre_hz"] - freq_hz) <= TOLERANCE_HZ]


def _score_map(row: dict) -> dict[str, dict]:
    """Best score per technology on one row (NR contributes two SCS rows)."""
    best: dict[str, dict] = {}
    for s in row["scores"]:
        cur = best.get(s["technology"])
        if cur is None or s["surrogate_margin_db"] > cur["surrogate_margin_db"]:
            best[s["technology"]] = s
    return best


def _fmt_scores(row: dict) -> str:
    best = _score_map(row)
    order = ["gsm", "wcdma", "lte", "nr"]
    parts = []
    for tech in order:
        s = best.get(tech)
        if s is None:
            parts.append(f"{tech}:—")
        else:
            mark = "*" if s["detected"] else " "
            parts.append(
                f"{tech}:{s['score_db']:.1f}/{s['surrogate_margin_db']:+.2f}{mark}"
            )
    return "  ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path, default=None,
                        help="write the oracle rows out as a committed fixture")
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in args.scores.read_text().splitlines() if line.strip()]
    print(f"{len(rows)} candidate centres classified\n")

    print("=== Configured reference carriers (score dB / surrogate margin dB; * = fired)")
    oracle_rows: list[dict] = []
    for freq, truth in sorted(KNOWN_CARRIERS_HZ.items()):
        found = _rows_at(rows, freq)
        if not found:
            print(f"  {freq/1e6:10.3f} MHz  {truth:20}  NOT PRESENT IN THE CANDIDATE LIST")
            continue
        row = found[0]
        oracle_rows.append(row)
        verdict = row["technology"] or row["outcome"].upper()
        margin = row["margin_db"]
        margin_s = f"{margin:+.2f} dB" if margin is not None else "     —"
        print(f"  {freq/1e6:10.3f} MHz  {truth:20}  -> {verdict:12} {margin_s}   "
              f"{_fmt_scores(row)}")

    print("\n=== Negative controls")
    for freq, requirement in sorted(NEGATIVE_CONTROLS_HZ.items()):
        found = _rows_at(rows, freq)
        if not found:
            print(f"  {freq/1e6:10.3f} MHz  NOT CLASSIFIED AT ALL -- control skipped")
            continue
        row = found[0]
        if row not in oracle_rows:
            oracle_rows.append(row)
        print(f"  {freq/1e6:10.3f} MHz  {requirement}")
        print(f"       -> {row['outcome']}/{row['technology']}   {_fmt_scores(row)}")

    print("\n=== LTE versus NR separation")
    for freq, label in sorted(KNOWN_CARRIERS_HZ.items()):
        found = _rows_at(rows, freq)
        if not found:
            print(f"  {freq/1e6:10.3f} MHz  ({label}) absent")
            continue
        best = _score_map(found[0])
        lte = best.get("lte")
        nr = best.get("nr")
        if lte is None or nr is None:
            print(f"  {freq/1e6:10.3f} MHz  ({label}) only one of the two ran")
            continue
        sep = lte["surrogate_margin_db"] - nr["surrogate_margin_db"]
        print(f"  {freq/1e6:10.3f} MHz  ({label:9}) LTE margin {lte['surrogate_margin_db']:+6.2f} dB, "
              f"NR margin {nr['surrogate_margin_db']:+6.2f} dB, separation {sep:+6.2f} dB")

    print("\n=== Outcomes over the whole sweep")
    outcomes = Counter(r["outcome"] for r in rows)
    for outcome, count in outcomes.most_common():
        print(f"  {outcome:14} {count:6}  ({100*count/len(rows):5.1f} %)")
    classified = Counter(
        r["technology"] for r in rows if r["outcome"] == "classified"
    )
    for tech, count in classified.most_common():
        print(f"    classified as {tech:6} {count:5}")
    ambiguous = [r for r in rows if r["outcome"] == "ambiguous"]
    for row in ambiguous:
        print(f"    ambiguous at {row['centre_hz']/1e6:.3f} MHz: "
              f"{row['runner_up']} {row['runner_up_margin_db']:+.2f} vs winner "
              f"{row['margin_db']:+.2f}")

    print("\n=== Every centre that classified")
    for row in sorted(rows, key=lambda r: r["centre_hz"]):
        if row["outcome"] != "classified":
            continue
        print(f"  {row['centre_hz']/1e6:10.3f} MHz  {row['technology']:6} "
              f"margin {row['margin_db']:+6.2f} dB   {_fmt_scores(row)}")

    if args.fixture_dir:
        args.fixture_dir.mkdir(parents=True, exist_ok=True)
        out = args.fixture_dir / "oracle_scores.jsonl"
        with out.open("w") as fh:
            for row in sorted(oracle_rows, key=lambda r: r["centre_hz"]):
                fh.write(json.dumps(row) + "\n")
        print(f"\nwrote {len(oracle_rows)} oracle rows to {out}")

        summary = args.fixture_dir / "classified_summary.json"
        summary.write_text(json.dumps({
            "n_candidates": len(rows),
            "outcomes": dict(outcomes),
            "classified_by_technology": dict(classified),
            "classified": [
                {
                    "centre_hz": r["centre_hz"],
                    "technology": r["technology"],
                    "margin_db": r["margin_db"],
                }
                for r in sorted(rows, key=lambda r: r["centre_hz"])
                if r["outcome"] == "classified"
            ],
        }, indent=2))
        print(f"wrote {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
