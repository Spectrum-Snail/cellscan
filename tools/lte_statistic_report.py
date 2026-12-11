#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score LTE candidate statistics from evidence and control files.

Thresholds are derived from the supplied control population. Optional truth
sets can be provided with --truth-config using a local JSON file.

Example:
    python tools/lte_statistic_report.py --session-dir survey_out/SESSION
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from cellscan.survey.lte_statistics import (
    STATISTICS,
    LtePssEvidence,
    StructuralTolerances,
    score_all,
    structural_predicates,
)

# docs/SURVEY.md §9.0, frozen. Three counted positives; 763.000 MHz is scored
# and reported but counts neither for nor against any statistic.
POSITIVES_HZ: dict[float, str] = {}
UNCOUNTED_HZ: dict[float, str] = {}
NEGATIVE_CARRIERS_HZ: dict[float, str] = {}

_EV_FIELDS = set(LtePssEvidence.__dataclass_fields__)


def load(path: Path) -> list[tuple[LtePssEvidence, dict]]:
    """(evidence, provenance) per row. Provenance is everything not on the record."""
    out = []
    with path.open() as fh:
        for line in fh:
            raw = json.loads(line)
            kw = {k: raw[k] for k in _EV_FIELDS}
            for key in ("ptf_db",):
                kw[key] = tuple(tuple(r) for r in kw[key])
            for key in ("occasion_n_id_2", "occasion_cfo_hz", "occasion_peak_offset"):
                kw[key] = tuple(kw[key])
            out.append((LtePssEvidence(**kw),
                        {k: v for k, v in raw.items() if k not in _EV_FIELDS}))
    return out


def tolerances_for(rows: list[tuple[LtePssEvidence, dict]]) -> StructuralTolerances:
    """§9's frozen rule 2: a simple majority of the window's occasions."""
    n_occ = max((ev.n_occasions for ev, _ in rows), default=0)
    n = max(1, math.ceil(n_occ / 2))
    return StructuralTolerances(min_agreeing_occasions=n,
                                min_cfo_agreeing_occasions=n)


def derive_gates(
    negatives: list[tuple[LtePssEvidence, dict]], tol: StructuralTolerances
) -> dict[str, tuple[float, str]]:
    """§9's frozen rule 3. Returns {statistic: (gate_db, how it was constrained)}."""
    gates: dict[str, tuple[float, str]] = {}
    for name in STATISTICS:
        structural = [
            score_all(ev, tol)[name] for ev, _ in negatives
        ]
        passing = [s.value_db for s in structural if s.structural_ok]
        if passing:
            worst, how = max(passing), f"{len(passing)}/{len(structural)} structurally pass"
        else:
            worst = max(s.value_db for s in structural)
            how = "0 structurally pass; gate from the whole negative set"
        # "the next 0.5 dB", strictly: a gate equal to the largest negative
        # would fire on that very negative, since detection is `>=`. Taking
        # the next half-decibel *above* it only ever raises a gate, so it can
        # never be the thing that lets a positive through (§9.0 protection 4).
        gates[name] = (math.floor(worst * 2.0) / 2.0 + 0.5, how)
    return gates


def detects(name: str, ev: LtePssEvidence, tol: StructuralTolerances,
            gate: float) -> bool:
    s = score_all(ev, tol)[name]
    return bool(s.structural_ok and s.value_db >= gate)


def _find(rows, freq):
    for ev, prov in rows:
        if abs(ev.centre_hz - freq) < 1.0:
            return ev, prov
    return None, None


def report(session: str, rows, control, tol, gates, args) -> dict:
    print(f"\n{'=' * 78}\n{session}\n{'=' * 78}")
    print(f"population: {len(rows)} LTE tests, {len(control)} control-grid tests; "
          f"N (majority of occasions) = {tol.min_agreeing_occasions} "
          f"of {max((e.n_occasions for e, _ in rows), default=0)}")

    print(f"\n-- GATES, derived from the {len(control)} negative controls only --")
    print(f"{'stat':<5} {'gate dB':>9}  constrained by")
    for name in STATISTICS:
        g, how = gates[name]
        print(f"{name:<5} {g:>9.2f}  {how}")

    print("\n-- configured positive and uncertainty controls --")
    hdr = f"{'centre MHz':>11} {'stat':>5} {'score':>8} {'gate':>7} {'headroom':>9} {'struct':>7} {'detect':>7}"
    print(hdr)
    counted = {}
    for freq in list(POSITIVES_HZ) + list(UNCOUNTED_HZ):
        ev, _ = _find(rows, freq)
        if ev is None:
            print(f"{freq/1e6:11.3f}  -- not in this session's LTE tests --")
            continue
        for name in STATISTICS:
            s = score_all(ev, tol)[name]
            g = gates[name][0]
            d = s.structural_ok and s.value_db >= g
            if freq in POSITIVES_HZ:
                counted.setdefault(name, []).append(d)
            print(f"{freq/1e6:11.3f} {name:>5} {s.value_db:>8.2f} {g:>7.2f} "
                  f"{s.value_db - g:>+9.2f} {'ok' if s.structural_ok else 'FAIL':>7} "
                  f"{'YES' if d else 'no':>7}")

    print(f"\n-- FALSE ALARMS on the negative controls and the large sample --")
    print(f"{'stat':<5} {'ctrl fires':>11} {'ctrl rate':>11} "
          f"{'2268 fires':>11} {'rate/test':>11} {'non-LTE carriers':>18}")
    summary = {}
    for name in STATISTICS:
        g = gates[name][0]
        cf = sum(detects(name, ev, tol, g) for ev, _ in control)
        pf = [(ev, prov) for ev, prov in rows if detects(name, ev, tol, g)]
        nc = sum(
            1 for f in NEGATIVE_CARRIERS_HZ
            if (_find(rows, f)[0] is not None
                and detects(name, _find(rows, f)[0], tol, g))
        )
        summary[name] = {
            "gate_db": g, "control_fires": cf, "population_fires": len(pf),
            "negative_carrier_fires": nc,
            "positives_detected": sum(counted.get(name, [])),
        }
        print(f"{name:<5} {cf:>7}/{len(control):<3} {cf/max(len(control),1):>11.4f} "
              f"{len(pf):>7}/{len(rows):<4} {len(pf)/max(len(rows),1):>11.4f} "
              f"{nc:>13}/{len(NEGATIVE_CARRIERS_HZ)}")

    print(f"\n-- THE FROZEN METRIC --")
    print(f"{'stat':<5} {'positives (of 3)':>17} {'zero on negatives?':>20} {'verdict':>10}")
    for name in STATISTICS:
        s = summary[name]
        clean = s["control_fires"] == 0 and s["negative_carrier_fires"] == 0
        print(f"{name:<5} {s['positives_detected']:>17} "
              f"{('YES' if clean else 'NO'):>20} "
              f"{('pass' if clean else 'DISQUALIFIED'):>10}")

    print(f"\n-- S3's FOUR STRUCTURAL CLAUSES, DECOMPOSED --")
    print("   Which clause carries information and which does not, measured on")
    print("   both sides. A clause that rejects the positives and passes the")
    print("   negatives is worse than no clause at all.")
    clauses = ("fold_5ms", "n_id_2_stable", "cfo_bounded", "cfo_consistent")
    print(f"\n   {'site':>13} " + "".join(f"{c:>16}" for c in clauses))
    for freq, label in list(POSITIVES_HZ.items()) + list(UNCOUNTED_HZ.items()):
        ev, _ = _find(rows, freq)
        if ev is None:
            continue
        pr = structural_predicates(ev, tol)
        tag = "POS" if freq in POSITIVES_HZ else "unc"
        print(f"   {ev.centre_hz/1e6:9.3f}{tag:>4} "
              + "".join(f"{('pass' if pr[c] else 'FAIL'):>16}" for c in clauses))
    for freq in NEGATIVE_CARRIERS_HZ:
        ev, _ = _find(rows, freq)
        if ev is None:
            continue
        pr = structural_predicates(ev, tol)
        print(f"   {ev.centre_hz/1e6:9.3f} neg "
              + "".join(f"{('pass' if pr[c] else 'FAIL'):>16}" for c in clauses))
    print(f"\n   {'population':>13} " + "".join(f"{c:>16}" for c in clauses))
    for label, pop in (("control(%d)" % len(control), control),
                       ("all(%d)" % len(rows), rows)):
        counts = {c: 0 for c in clauses}
        for ev, _ in pop:
            pr = structural_predicates(ev, tol)
            for c in clauses:
                counts[c] += pr[c]
        print(f"   {label:>13} " + "".join(
            f"{counts[c]}/{len(pop)} ({counts[c]/len(pop):.1%})".rjust(16)
            for c in clauses))

    print(f"\n-- ACCUMULATION ACROSS OCCASIONS (S5's F4), measured --")
    print(f"   {'population/site':>20} {'single ptf':>11} {'non-coh':>9} "
          f"{'coherent':>9} {'nc gain':>9} {'coh gain':>9}")
    def _acc(label, evs):
        if not evs:
            return
        a = np.array([[e.best_ptf_db, e.noncoherent_ptf_db, e.coherent_ptf_db]
                      for e in evs])
        m = a.max(axis=0)
        print(f"   {label:>20} {m[0]:>11.2f} {m[1]:>9.2f} {m[2]:>9.2f} "
              f"{m[1]-m[0]:>+9.2f} {m[2]-m[0]:>+9.2f}")
    _acc(f"control max ({len(control)})", [e for e, _ in control])
    for freq in list(POSITIVES_HZ) + list(UNCOUNTED_HZ):
        ev, _ = _find(rows, freq)
        if ev is not None:
            _acc(f"{freq/1e6:.3f} MHz", [ev])
    cmax = max((e.best_ptf_db for e, _ in control), default=0.0)
    nmax = max((e.noncoherent_ptf_db for e, _ in control), default=0.0)
    komax = max((e.coherent_ptf_db for e, _ in control), default=0.0)
    print("\n   DETECTABILITY gain -- headroom over each statistic's own")
    print("   noise-only control maximum, which is the only comparison that")
    print("   is not confounded by the statistics having different scales:")
    print(f"   {'site':>20} {'single':>9} {'non-coh':>9} {'coherent':>9}")
    for freq in list(POSITIVES_HZ) + list(UNCOUNTED_HZ):
        ev, _ = _find(rows, freq)
        if ev is None:
            continue
        print(f"   {freq/1e6:>16.3f} MHz {ev.best_ptf_db-cmax:>+9.2f} "
              f"{ev.noncoherent_ptf_db-nmax:>+9.2f} {ev.coherent_ptf_db-komax:>+9.2f}")

    print(f"\n-- TIMING STABILITY, measured but NOT adopted (see §9.6) --")
    print(f"   {'site':>20} {'occasions within +-8 samples of the median peak':>50}")
    for label, freq in ([("POS", f) for f in POSITIVES_HZ]
                        + [("unc", f) for f in UNCOUNTED_HZ]
                        + [("neg", f) for f in NEGATIVE_CARRIERS_HZ]):
        ev, _ = _find(rows, freq)
        if ev is None:
            continue
        o = np.asarray(ev.occasion_peak_offset)
        n = int(np.sum(np.abs(o - np.median(o)) <= 8))
        print(f"   {freq/1e6:>13.3f} MHz {label} {n:>25}/{ev.n_occasions}")
    stable = [
        int(np.sum(np.abs(np.asarray(e.occasion_peak_offset)
                          - np.median(e.occasion_peak_offset)) <= 8))
        >= tol.min_agreeing_occasions
        for e, _ in control
    ]
    print(f"   control grid: {sum(stable)}/{len(control)} reach a majority")

    if args.enumerate_fires:
        print(f"\n-- EVERY DETECTION IN THE {len(rows)}-TEST POPULATION, BY HAND --")
        for name in STATISTICS:
            g = gates[name][0]
            fires = [(ev, prov) for ev, prov in rows if detects(name, ev, tol, g)]
            print(f"\n  {name} (gate {g:.2f} dB): {len(fires)} detections")
            for ev, prov in sorted(fires, key=lambda x: x[0].centre_hz):
                s = score_all(ev, tol)[name]
                print(f"    {ev.centre_hz/1e6:11.3f} MHz  {s.value_db:7.2f} dB "
                      f"(+{s.value_db-g:.2f})  N_ID2={ev.best_n_id_2} "
                      f"fold={ev.fold_period_ms:.1f}ms cfo={ev.best_cfo_hz:+.0f}Hz "
                      f"ptf={ev.best_ptf_db:.2f} occ={ev.n_id_2_agreeing_occasions}"
                      f"/{ev.n_occasions} {prov.get('capture_id','')}")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session-dir", type=Path, required=True)
    p.add_argument("--gate-session-dir", type=Path, default=None,
                   help="derive gates from this session's control grid instead "
                        "(§9.0 protection 2: M15SF_* is scored with M15SC's "
                        "frozen gates and no further adjustment)")
    p.add_argument("--terminated-grid", type=Path, nargs="*", default=None,
                   help="the terminated control's evidence files. When given, "
                        "these join the gate-derivation negative population -- "
                        "which is what docs/SURVEY.md §9.0 froze it to be. The "
                        "74-test control grid was only ever a substitute for "
                        "them (§9.0's substitution note).")
    p.add_argument("--enumerate-fires", action="store_true")
    p.add_argument("--truth-config", type=Path, default=None,
                   help="optional local JSON with positives_hz, uncounted_hz, "
                        "and negative_controls_hz")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)
    global POSITIVES_HZ, UNCOUNTED_HZ, NEGATIVE_CARRIERS_HZ
    if args.truth_config is not None:
        try:
            truth = json.loads(args.truth_config.read_text(encoding="utf-8"))
            POSITIVES_HZ = {float(k): str(v) for k, v in truth.get("positives_hz", {}).items()}
            UNCOUNTED_HZ = {float(k): str(v) for k, v in truth.get("uncounted_hz", {}).items()}
            NEGATIVE_CARRIERS_HZ = {
                float(k): str(v) for k, v in truth.get("negative_controls_hz", {}).items()
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            p.error(f"invalid --truth-config: {exc}")

    def base(d: Path) -> Path:
        return d / "classify" if (d / "classify" / "lte_evidence.jsonl").is_file() else d

    rows = load(base(args.session_dir) / "lte_evidence.jsonl")
    gate_base = base(args.gate_session_dir or args.session_dir)
    control = load(gate_base / "lte_control_grid.jsonl")
    gate_rows = load(gate_base / "lte_evidence.jsonl") if args.gate_session_dir else rows

    terminated = []
    for path in (args.terminated_grid or []):
        terminated.extend(load(path))
    tol = tolerances_for(rows)
    negatives = list(control) + list(terminated)
    for f in NEGATIVE_CARRIERS_HZ:
        if any(abs(ev.centre_hz - f) < 1 for ev, _ in control):
            continue
        ev, prov = _find(gate_rows, f)
        if ev is not None:
            negatives.append((ev, prov))
    gates = derive_gates(negatives, tolerances_for(gate_rows))
    if terminated:
        print(f"\n-- TERMINATED CONTROL: {len(terminated)} LTE tests over "
              f"{len({p.get('capture_id') for _, p in terminated})} tiles --")
        print("   Every detection here is a false alarm by construction.")
        tt = tolerances_for(terminated)
        print(f"   {'stat':<5} {'gate':>8} {'fires':>8} {'per test':>11} "
              f"{'max score':>11} {'struct pass':>12}")
        for name in STATISTICS:
            g = gates[name][0]
            fires = sum(detects(name, ev, tt, g) for ev, _ in terminated)
            sc = [score_all(ev, tt)[name] for ev, _ in terminated]
            npass = sum(1 for x in sc if x.structural_ok)
            print(f"   {name:<5} {g:>8.2f} {fires:>8} "
                  f"{fires/len(terminated):>11.2e} "
                  f"{max(x.value_db for x in sc):>11.2f} "
                  f"{npass:>7}/{len(terminated)}")
    summary = report(args.session_dir.name, rows, control, tol, gates, args)
    if args.json_out:
        args.json_out.write_text(json.dumps(
            {"session": args.session_dir.name,
             "n_tests": len(rows), "n_control": len(control),
             "min_agreeing_occasions": tol.min_agreeing_occasions,
             "gates": {k: v[0] for k, v in gates.items()},
             "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
