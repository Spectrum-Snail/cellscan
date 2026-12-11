# SPDX-License-Identifier: AGPL-3.0-or-later
"""tools/survey_stability.py -- pure aggregation logic plus small synthetic
sweeps built in tmp paths (a results store, stage records, timings, score
rows). No hardware, no dependence on the real `survey_out/` or store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tools import survey_stability as ss
from tools import survey_truth_compare as stc

LTE_800 = 1_840_000_000.0
LTE_1815 = 1_870_100_000.0
GSM_9296 = 929_600_000.0
WCDMA_9448 = 944_800_000.0

_CSV_HEADER = (
    "schema_version,finding_id,decode_status,report_technology,netmonster_technology,"
    "centre_frequency_mhz,centre_frequency_hz,reported_band,normalized_band,plmn,mcc,mnc,"
    "cell_id,pci,bandwidth,first_seen_utc,channel_type,channel_number,frequency_calculation,"
    "source_filename,source_sha256,source_record_index,evidence_flags,notes\n"
)


def _truth_csv(path: Path) -> None:
    rows = [
        "1.0.0,F1,decoded,LTE,LTE,1840,1840000000,—,B3,001-10,001,10,0x0000301,6,10 MHz,t,EARFCN,1,f,s,h,1,fl,n\n",
        "1.0.0,F2,decoded,LTE,LTE,1870.1,1870100000,—,B3,001-10,001,10,0x0000201,101,10 MHz,t,EARFCN,2,f,s,h,2,fl,n\n",
        "1.0.0,F3,decoded,GSM,GSM,929.6,929600000,—,G900,001-03,001,3,101-102,—,—,t,ARFCN,3,f,s,h,3,fl,n\n",
    ]
    path.write_text(_CSV_HEADER + "".join(rows))


# --------------------------------------------------------------------------
# Synthetic sweep on disk
# --------------------------------------------------------------------------


def _finding(tech: str, freq: float, outcome: str, pci: int | None = None, cid: str | None = None,
             detail: dict | None = None, extra: dict | None = None) -> dict:
    return {"tech": tech, "freq": freq, "outcome": outcome, "pci": pci, "cid": cid,
            "detail": detail or {}, "extra": extra or {}}


def _score_row(tech: str, freq: float, outcome: str, margin: float, detail: dict | None = None) -> dict:
    return {
        "capture_index": 0, "centre_hz": freq, "outcome": outcome,
        "technology": tech if outcome == "classified" else None, "margin_db": margin,
        "scores": [{"technology": tech, "score_db": 20.0, "surrogate_margin_db": margin,
                    "detected": outcome == "classified", "detail": detail or {}}],
    }


def _lte_detail(pcis: list[int]) -> dict:
    return {"crc_verified": True, "cellsearch": {
        "gate": "pbch_crc", "pcis": pcis,
        "cells": [{"pci": p, "psr": 3.0, "crc_passes": 2, "mib_found": True} for p in pcis]}}


def _stage(name_wall: float, status: str = "complete", started: str = "2026-10-05T10:00:00+00:00",
           finished: str = "2026-10-05T10:10:00+00:00", detail: dict | None = None, items: int = 4) -> dict:
    return {"status": status, "wall_clock_s": name_wall, "started_utc": started, "finished_utc": finished,
            "item_count": items, "detail": detail or {}}


def write_sweep(root: Path, sid: str, *, flags: str = "", state: str = "complete", coverage: bool | None = True,
                scores: list[dict] | None = None, timeline: bool = False, wall_s: float = 600.0,
                timing_rows: list[dict] | None = None, classify_cost: dict | None = None) -> None:
    d = root / sid
    for sub in ("psd", "masks", "classify", "thermal"):
        (d / sub).mkdir(parents=True)
    started, finished = "2026-10-05T10:00:00Z", "2026-10-05T10:10:00Z"
    (d / "run.json").write_text(json.dumps({
        "sweep_id": sid, "state": state, "started_utc": started,
        "finished_utc": finished if wall_s == 600.0 else f"2026-10-05T10:{int(wall_s // 60):02d}:00Z",
        "boot_id": "boot-1", "min_free_disk_gb": 50.0}))
    (d / "psd" / "stage_status.json").write_text(json.dumps(_stage(100.0)))
    (d / "masks" / "stage_status.json").write_text(json.dumps(_stage(1.0)))
    cov = {} if coverage is None else {"coverage_complete": coverage}
    (d / "classify" / "stage_status.json").write_text(json.dumps(_stage(200.0, detail=cov, items=80)))
    (d / "classify" / "classify_stage_status.json").write_text(json.dumps(
        _stage(500.0, detail={"total_classify_cost_s": classify_cost or {"lte": 10.0, "gsm": 5.0}})))
    (d / "classify" / "dispatch_stage_status.json").write_text(json.dumps(_stage(300.0)))
    rows = timing_rows if timing_rows is not None else [
        {"centre_hz": LTE_800, "technology": "lte", "outcome": "decoded", "capture_job_id": "job1",
         "capture_s": 20.0, "ota_requested_dwell_s": 10.0, "decode_s": 10.0},
        {"centre_hz": LTE_800, "technology": "lte", "outcome": "decoded", "capture_job_id": "job1",
         "capture_s": 20.0, "ota_requested_dwell_s": 10.0, "decode_s": 10.0},
    ]
    (d / "classify" / "dispatch_timings.json").write_text(json.dumps({"rows": rows}))
    (d / "classify" / "dispatch_checkpoint.json").write_text(json.dumps({"done": [f"lte_localized:{int(LTE_800)}"]}))
    (d / "classify" / "manifest.json").write_text(json.dumps({"dwell_s": 0.5, "gain_backoff_ladder_db": [55, 45]}))
    if scores is not None:
        (d / "classify" / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scores))
    if timeline:
        events = []
        for i, (fin, pub) in enumerate([(10, 15), (12, 20)]):
            events += [
                {"capture_index": i, "event": "classify_finished", "utc": f"2026-10-05T10:00:{fin:02d}Z"},
                {"capture_index": i, "event": "published", "utc": f"2026-10-05T10:00:{pub:02d}Z"},
            ]
        (d / "classify" / "block_timeline.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (d / "thermal" / "guard.log").write_text(
        "2026-10-05 10:00:00,000 INFO thermal_guard: thermal_guard mode=hysteresis survey_pid=1 interval=10s "
        "temp_limit=95.0C release_temp=85.0C release_s=60 max_throttle_s=180 control_file=/x\n")
    (d / "thermal" / "guard_system.csv").write_text(
        "utc,pkg_temp_c,throttled,rapl_pl1_w,rapl_pl2_w,free_disk_gb\n"
        "2026-10-05T10:00:00Z,50,0,90.0,125.0,80.0\n"
        "2026-10-05T10:00:10Z,95,1,90.0,125.0,70.0\n"
        "2026-10-05T10:00:20Z,80,0,90.0,125.0,60.0\n")
    (d / "thermal" / "guard_tasks.csv").write_text(
        "utc,pid,ppid,role,cpu_pct,rss_mib,nice,cmd,throttled\n"
        f"2026-10-05T10:00:00Z,1,0,other,0,1,0,.venv/bin/python -m cellscan.cli survey --sweep-id {sid} {flags} -v,0\n")
    (d / "thermal" / "preflight.json").write_text(json.dumps({"readings": {"pl1_w": 90.0, "pl2_w": 125.0}}))


_SCHEMA = """
CREATE TABLE sweeps (id INTEGER PRIMARY KEY, sweep_id TEXT, started_utc TEXT, finished_utc TEXT,
  location_label TEXT, tile_plan_fingerprint TEXT);
CREATE TABLE observations (id INTEGER PRIMARY KEY, technology TEXT, centre_freq_hz REAL, cell_id TEXT,
  pci INTEGER, plmn_mcc TEXT, plmn_mnc TEXT, confidence TEXT, extra TEXT);
CREATE TABLE survey_findings (id INTEGER PRIMARY KEY, sweep_ref INTEGER, outcome TEXT, centre_freq_hz REAL,
  technology TEXT, surrogate_margin_db REAL, source TEXT, detail TEXT, observation_ref INTEGER);
"""


def write_store(path: Path, findings_by_sweep: dict[str, list[dict]]) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA)
    for i, (sid, findings) in enumerate(findings_by_sweep.items(), start=1):
        conn.execute("INSERT INTO sweeps (id, sweep_id, tile_plan_fingerprint) VALUES (?, ?, ?)",
                     (i, sid, f"fp-{sid}"))
        for f in findings:
            obs = None
            if f["outcome"] != "energy_no_match":
                cur = conn.execute(
                    "INSERT INTO observations (technology, centre_freq_hz, cell_id, pci, confidence, extra) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (f["tech"], f["freq"], f["cid"], f["pci"], f["outcome"], json.dumps(f["extra"])))
                obs = cur.lastrowid
            conn.execute(
                "INSERT INTO survey_findings (sweep_ref, outcome, centre_freq_hz, technology, detail, observation_ref) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (i, f["outcome"], f["freq"], f["tech"], json.dumps(f["detail"]), obs))
    conn.commit()
    conn.close()


def _campaign(tmp_path: Path, per_sweep: dict[str, dict], findings: dict[str, list[dict]]) -> tuple[Path, Path, Path]:
    out = tmp_path / "survey_out"
    for sid, kwargs in per_sweep.items():
        write_sweep(out, sid, **kwargs)
    db = tmp_path / "store.sqlite3"
    write_store(db, findings)
    csv_path = tmp_path / "truth.csv"
    _truth_csv(csv_path)
    return out, db, csv_path


def _argv(out: Path, db: Path, csv_path: Path, sweeps: list[str], *extra: str) -> list[str]:
    return ["--sweep-ids", *sweeps, "--survey-out", str(out), "--db", str(db), "--truth-csv", str(csv_path), *extra]


# A three-sweep campaign: 6/0x0000301 decoded in all, 7/0x0000302 in one only (same carrier),
# 101 decoded 2 of 3, GSM cell partial only.
def _findings_n3() -> dict[str, list[dict]]:
    base = lambda: [_finding("lte", LTE_800, "decoded", 6, "0x0000301"),
                    _finding("gsm", GSM_9296, "decoded", None, "101-102")]
    return {
        "S1": base() + [_finding("lte", LTE_800, "decoded", 7, "0x0000302"),
                        _finding("lte", LTE_1815, "decoded", 101, "0x0000201")],
        "S2": base() + [_finding("lte", LTE_1815, "decoded", 101, "0x0000201")],
        "S3": base() + [_finding("lte", LTE_1815, "partial", 101, None)],
    }


# --------------------------------------------------------------------------
# Part 1: classes and tracks
# --------------------------------------------------------------------------


@pytest.mark.parametrize("decoded,n,expected", [
    (3, 3, "stable"), (2, 3, "near-stable"), (1, 3, "intermittent"), (0, 3, "never-decoded-seen"),
    (5, 5, "stable"), (4, 5, "near-stable"), (3, 5, "intermittent"), (1, 5, "intermittent"),
    (0, 5, "never-decoded-seen"), (1, 2, "near-stable"), (1, 1, "stable"),
])
def test_class_assignment(decoded: int, n: int, expected: str) -> None:
    assert ss.classify_stability(decoded, n) == expected


def _rows(*items: tuple[str, str, float, str, int | None, str | None]) -> list[ss.FindingRow]:
    return [ss.FindingRow(technology=t, centre_hz=f, outcome=o, pci=p, cell_id=c) for t, f, o, p, c in
            [(i[0], i[2], i[3], i[4], i[5]) for i in items]]


def test_multicell_carrier_lists_both_cells() -> None:
    sweeps = ["S1", "S2", "S3"]
    by = {
        "S1": _rows(("lte", "", LTE_800, "decoded", 6, "0x0000301"), ("lte", "", LTE_800, "decoded", 7, "0x0000302")),
        "S2": _rows(("lte", "", LTE_800, "decoded", 6, "0x0000301")),
        "S3": _rows(("lte", "", LTE_800, "decoded", 6, "0x0000301")),
    }
    tracks = ss.build_tracks(by, sweeps)
    assert [(t.pci, t.stability_class) for t in tracks] == [(6, "stable"), (7, "intermittent")]


def test_partial_only_cell_tracked_on_pci_and_never_decoded() -> None:
    by = {"S1": _rows(("lte", "", LTE_800, "partial", 7, None)), "S2": _rows(("lte", "", LTE_800, "partial", 7, None)),
          "S3": []}
    (track,) = ss.build_tracks(by, ["S1", "S2", "S3"])
    assert track.basis == "pci/psc only" and track.stability_class == "never-decoded-seen"
    assert track.outcomes == {"S1": "partial", "S2": "partial", "S3": None}


def test_partial_joins_unique_full_cell_but_stays_separate_when_ambiguous() -> None:
    by = {"S1": _rows(("lte", "", LTE_800, "decoded", 6, "0xa")), "S2": _rows(("lte", "", LTE_800, "partial", 6, None))}
    (merged,) = ss.build_tracks(by, ["S1", "S2"])
    assert merged.outcomes == {"S1": "decoded", "S2": "partial"}
    amb = {"S1": _rows(("lte", "", LTE_800, "decoded", 6, "0xa"), ("lte", "", LTE_800, "decoded", 6, "0xb")),
           "S2": _rows(("lte", "", LTE_800, "partial", 6, None))}
    tracks = ss.build_tracks(amb, ["S1", "S2"])
    assert len(tracks) == 3
    assert any("compatible with several" in n for t in tracks for n in t.notes)
    assert any("different cell identities" in n for t in tracks for n in t.notes)


def test_truth_marking() -> None:
    truth_rows = [stc.TruthRow("F1", "lte", LTE_800, "decoded", 6, None, None)]
    identity = [stc.IdentityTruth("F1", "lte", LTE_800, 6, 0x0000301, None)]
    by = {"S1": _rows(("lte", "", LTE_800, "decoded", 6, "0x0000301"), ("lte", "", LTE_800, "decoded", 7, "0x0000302"),
                      ("lte", "", LTE_1815, "decoded", 5, "0x1"))}
    tracks = ss.build_tracks(by, ["S1"])
    ss.mark_truth(tracks, truth_rows, identity)
    assert {t.pci: t.truth for t in tracks} == {6: "truth cell", 7: "truth carrier", 5: "not in truth"}


# --------------------------------------------------------------------------
# Part 2: stage of loss
# --------------------------------------------------------------------------


def _sd(findings: list[ss.FindingRow], scores: list[dict] | None, sid: str = "S1",
        checkpoint: list[str] | None = None) -> ss.SweepData:
    return ss.SweepData(sweep_id=sid, findings=findings, scores=scores, checkpoint_done=checkpoint)


def _track(tech: str, freq: float, pci: int | None, cid: int | str | None, sid: str = "S1") -> ss.CellTrack:
    return ss.CellTrack(technology=tech, centre_hz=freq, pci=pci, cell_id=cid, outcomes={sid: None})


def test_loss_a_carrier_unclassified_carries_evidence() -> None:
    scores = [_score_row("gsm", GSM_9296, "unclassified", 5.2, {"n_bursts": 5})]
    la = ss.attribute_loss(_track("gsm", GSM_9296, None, "101-1"), _sd([], scores))
    assert la.stage == "a" and "unclassified" in la.reason
    assert la.stage_c_evidence["surrogate_margin_db"] == 5.2 and la.stage_c_evidence["n_bursts"] == 5


def test_loss_a_classified_without_this_cell() -> None:
    scores = [_score_row("lte", LTE_800, "classified", 2.0, _lte_detail([6]))]
    findings = [ss.FindingRow("lte", LTE_800, "decoded", 6, 0x0000301)]
    la = ss.attribute_loss(_track("lte", LTE_800, 7, 0x0000302), _sd(findings, scores))
    assert la.stage == "a" and "without this cell" in la.reason


def test_loss_b_classified_not_dispatched() -> None:
    scores = [_score_row("lte", LTE_800, "classified", 2.0, _lte_detail([7]))]
    la = ss.attribute_loss(_track("lte", LTE_800, 7, 0x0000302), _sd([], scores, checkpoint=[]))
    assert la.stage == "b"
    assert "dispatch checkpoint: False" in la.reason


def test_loss_c_dispatched_with_stage_e_outcome_and_reason() -> None:
    scores = [_score_row("lte", LTE_800, "classified", 2.0, _lte_detail([6]))]
    row = ss.FindingRow(
        "lte", LTE_800, "partial", 6, None, confidence="partial",
        detail={"decode_path": {"path": "thin", "fallback_trigger": None, "candidate_pcis": [6]}},
        extra={"thin_decoder": {"mib": {"attempts": 1000, "crc_pass": 139}, "sib1": {"attempts": 491, "dci_found": 0},
                                "exit_reason": "eof"}})
    track = _track("lte", LTE_800, 6, 0x0000301)
    track.outcomes["S1"] = "partial"
    la = ss.attribute_loss(track, _sd([row], scores))
    assert la.stage == "c" and la.outcome == "partial"
    assert la.stage_e["thin_decoder"]["mib_crc_pass"] == 139 and la.stage_e["decode_path"]["path"] == "thin"
    assert la.stage_c_evidence["cell"]["pci"] == 6


def test_loss_c_candidate_pci_without_finding_row() -> None:
    scores = [_score_row("lte", LTE_800, "classified", 2.0, _lte_detail([6]))]
    other = ss.FindingRow("lte", LTE_800, "decoded", 6, 0x0000301,
                          detail={"decode_path": {"path": "thin", "candidate_pcis": [6, 7]}})
    la = ss.attribute_loss(_track("lte", LTE_800, 7, 0x0000302), _sd([other], scores))
    assert la.stage == "c" and "candidate" in la.reason


def test_loss_without_scores_is_undeterminable_not_guessed() -> None:
    la = ss.attribute_loss(_track("lte", LTE_800, 7, 0x0000302), _sd([], None))
    assert la.stage == "undeterminable" and la.stage_c_evidence["recorded"] is False
    assert ss.evidence_text(la.stage_c_evidence).startswith(ss.NOT_RECORDED)


def test_evidence_field_absent_for_technology_is_not_invented() -> None:
    scores = [_score_row("gsm", GSM_9296, "classified", 7.0)]
    ev = ss.stage_c_evidence(_sd([], scores), _track("gsm", GSM_9296, None, None))
    assert "psr" not in ev and "stage_c_pcis" not in ev and ev["surrogate_margin_db"] == 7.0


# --------------------------------------------------------------------------
# Part 3: timing
# --------------------------------------------------------------------------


def test_value_stats() -> None:
    st = ss.value_stats([10.0, 20.0, 30.0, None])
    assert (st["n"], st["min"], st["max"], st["mean"]) == (3, 10.0, 30.0, 20.0)
    assert st["cv"] == pytest.approx(10.0 / 20.0)
    assert ss.value_stats([5.0])["cv"] is None and ss.value_stats([])["n"] == 0


def test_timing_for_sweep_dedups_and_handles_missing_timeline(tmp_path: Path) -> None:
    write_sweep(tmp_path, "S1", timeline=False)
    sd = ss.load_sweep(None, tmp_path, "S1")
    t = ss.timing_for_sweep(sd)
    assert t["wall_clock_s"] == 600.0 and t["wall_clock_source"] == "run.json"
    # the two rows share capture_job_id job1: the capture counts once (20 s), not twice
    assert t["stage_e_capture_s_by_tech"] == {"lte": 20.0} and t["stage_e_dedup_complete"] is True
    assert t["serial_radio_s"] == pytest.approx(100.0 + 200.0 + 20.0)
    assert t["stage_c_blocks"] == 80 and t["classify_worker_s_by_tech"]["lte"] == 10.0
    assert t["head_of_line_max_s"] is None and t["note"] == "no block timeline recorded"
    assert t["throttled_s"] == 10.0 and t["peak_free_disk_drop_gb"] == 20.0 and t["min_free_disk_gb"] == 60.0


def test_timing_with_block_timeline(tmp_path: Path) -> None:
    write_sweep(tmp_path, "S1", timeline=True)
    t = ss.timing_for_sweep(ss.load_sweep(None, tmp_path, "S1"))
    assert t["head_of_line_max_s"] == 8.0   # block 1: finished 12, published 20


def test_rows_without_capture_job_id_flagged_not_deduplicated(tmp_path: Path) -> None:
    rows = [{"centre_hz": 1.0, "technology": "lte", "capture_s": 5.0, "decode_s": 1.0}] * 2
    write_sweep(tmp_path, "S1", timing_rows=rows)
    t = ss.timing_for_sweep(ss.load_sweep(None, tmp_path, "S1"))
    assert t["stage_e_dedup_complete"] is False


def test_wall_clock_falls_back_to_stage_span_when_run_json_absent(tmp_path: Path) -> None:
    write_sweep(tmp_path, "S1")
    (tmp_path / "S1" / "run.json").unlink()
    sd = ss.load_sweep(None, tmp_path, "S1")
    wall, source = ss.wall_clock(sd)
    assert wall == 600.0 and "stage-record span" in source
    assert ss.completeness(sd)["state_source"].startswith("inferred")


# --------------------------------------------------------------------------
# Part 4: settings and completeness (end to end through main)
# --------------------------------------------------------------------------


def test_normalise_survey_flags_drops_sweep_id_and_verbosity() -> None:
    cmd = ".venv/bin/python -m cellscan.cli survey --sweep-id SWEEP_X --keep-iq --nr-reduced-search -v"
    assert ss.normalise_survey_flags(cmd) == ["--keep-iq", "--nr-reduced-search"]


def test_mixed_settings_refused_then_allowed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, db, csv_path = _campaign(
        tmp_path, {"S1": {"flags": ""}, "S2": {"flags": "--nr-reduced-search"}},
        {k: v for k, v in _findings_n3().items() if k in ("S1", "S2")})
    assert ss.main(_argv(out, db, csv_path, ["S1", "S2"])) == ss.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "settings differ" in err and "survey_flags" in err and "--nr-reduced-search" in err
    code = ss.main(_argv(out, db, csv_path, ["S1", "S2"], "--allow-mixed-settings"))
    assert code in (ss.EXIT_OK, ss.EXIT_GATES)
    text = capsys.readouterr().out
    assert "SETTINGS DIFFER" in text and "code commit (not recorded per sweep" in text


def test_incomplete_sweep_refused_unless_allowed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, db, csv_path = _campaign(
        tmp_path, {"S1": {}, "S2": {"coverage": False}}, {k: v for k, v in _findings_n3().items() if k in ("S1", "S2")})
    assert ss.main(_argv(out, db, csv_path, ["S1", "S2"])) == ss.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "INCOMPLETE" in err and "Stage C coverage incomplete" in err
    assert ss.main(_argv(out, db, csv_path, ["S1", "S2"], "--allow-incomplete")) != ss.EXIT_REFUSED
    text = capsys.readouterr().out
    assert "S2: Stage C coverage incomplete" in text


def test_failed_state_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, db, csv_path = _campaign(tmp_path, {"S1": {}, "S2": {"state": "failed"}},
                                  {k: v for k, v in _findings_n3().items() if k in ("S1", "S2")})
    assert ss.main(_argv(out, db, csv_path, ["S1", "S2"])) == ss.EXIT_REFUSED
    assert "state failed" in capsys.readouterr().err


def test_unrecorded_settings_are_stated_not_guessed(tmp_path: Path) -> None:
    write_sweep(tmp_path, "S1")
    (tmp_path / "S1" / "thermal" / "guard_tasks.csv").unlink()
    settings, _ = ss.extract_settings(ss.load_sweep(None, tmp_path, "S1"))
    assert settings["survey_flags"] is None
    cmp = ss.compare_settings({"S1": settings})
    assert "survey_flags" in cmp["undetermined"] and not cmp["differences"]


# --------------------------------------------------------------------------
# Part 5: gates
# --------------------------------------------------------------------------


def _timing_stats(walls: list[float | None]) -> dict:
    return {"wall_clock_s": ss.value_stats(walls)}


def _recall(counts: dict[str, list[int]]) -> dict:
    n = len(next(iter(counts.values())))
    return {f"S{i}": {t: {"carrier_recall": counts[t][i], "carrier_denominator": 13, "exact_identity": 0,
                          "exact_denominator": 13} for t in counts} for i in range(n)}


def _gates(**override) -> dict:
    g = ss.load_gates(None)
    g.update(override)
    return g


def _eval(gates: dict, walls: list[float | None], cov: list[bool | None], recall: dict | None, core: dict | None):
    comp = {f"S{i}": {"stage_c_coverage_complete": c} for i, c in enumerate(cov)}
    return {g.name: g for g in ss.evaluate_gates(
        gates, timing=_timing_stats(walls), completeness_by_sweep=comp, recall=recall, core=core, n_sweeps=len(walls))}


def test_gates_pass_fail_and_not_evaluated() -> None:
    ok_recall = _recall({"lte": [13, 12, 12], "wcdma": [5, 4, 4], "gsm": [8, 7, 6]})
    res = _eval(_gates(), [1000.0, 1050.0, 1100.0], [True] * 3, ok_recall, {"threshold_sweeps": 2, "reference_cells": 1, "missing": []})
    assert {g.status for g in res.values()} == {"pass"}

    res = _eval(_gates(), [1000.0, 1900.0, 1000.0], [True, False, True],
                _recall({"lte": [13, 11, 12], "wcdma": [5, 4, 4], "gsm": [8, 7, 5]}),
                {"threshold_sweeps": 2, "reference_cells": 2,
                 "missing": [{"technology": "lte", "centre_hz": LTE_800, "pci": 6}]})
    assert res["max_wall_clock_s"].status == "fail"
    assert res["max_wall_clock_cv"].status == "fail"
    assert res["stage_c_coverage_complete"].status == "fail"
    assert res["min_carrier_recall.lte"].status == "fail" and "11/13" in res["min_carrier_recall.lte"].detail
    assert res["min_carrier_recall.gsm"].status == "fail"
    assert res["min_carrier_recall.wcdma"].status == "pass"
    assert res["identity_core_set"].status == "fail" and "1840 MHz" in res["identity_core_set"].detail

    res = _eval(_gates(), [1000.0], [None], None, None)
    assert res["max_wall_clock_cv"].status == "not evaluated"          # one sweep: no CV
    assert res["stage_c_coverage_complete"].status == "not evaluated"   # coverage not recorded
    assert res["min_carrier_recall.lte"].status == "not evaluated"      # no truth
    assert res["identity_core_set"].status == "not evaluated"           # no reference core
    assert res["max_wall_clock_s"].status == "pass"


def test_gate_overrides_and_unknown_key(tmp_path: Path) -> None:
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"max_wall_clock_s": 900, "min_carrier_recall": {"lte": 13}, "max_wall_clock_cv": None}))
    g = ss.load_gates(path)
    assert g["max_wall_clock_s"] == 900 and g["min_carrier_recall"] == {"lte": 13, "wcdma": 4, "gsm": 6}
    res = _eval(g, [1000.0, 1000.0], [True, True], None, None)
    assert res["max_wall_clock_s"].status == "fail" and res["max_wall_clock_cv"].detail == "gate disabled"
    path.write_text(json.dumps({"bogus": 1}))
    with pytest.raises(ValueError):
        ss.load_gates(path)


def test_main_exit_codes_and_core_write_and_reference(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, db, csv_path = _campaign(tmp_path, {"S1": {}, "S2": {}, "S3": {}}, _findings_n3())
    core_path, json_path = tmp_path / "core.json", tmp_path / "result.json"
    code = ss.main(_argv(out, db, csv_path, ["S1", "S2", "S3"], "--write-core", str(core_path), "--json", str(json_path)))
    assert code == ss.EXIT_GATES                      # recall gates fail on this tiny truth set
    text = capsys.readouterr().out
    assert "identity_core_set | **not evaluated**" in text
    core = json.loads(core_path.read_text())
    keys = {(c["technology"], c["centre_hz"], c["pci"]) for c in core["cells"]}
    assert keys == {("lte", LTE_800, 6), ("gsm", GSM_9296, None)}      # N of N only; 101 and 7 are not
    data = json.loads(json_path.read_text())
    classes = {(t["technology"], t["pci"]): t["stability_class"] for t in data["tracks"]}
    assert classes[("lte", 7)] == "intermittent" and classes[("lte", 101)] == "near-stable"
    # reference comparison: same campaign passes the identity gate, a campaign missing a core cell fails it
    ss.main(_argv(out, db, csv_path, ["S1", "S2", "S3"], "--reference-core", str(core_path)))
    assert "identity_core_set | **pass**" in capsys.readouterr().out
    core["cells"].append({"technology": "lte", "centre_hz": LTE_800, "pci": 7, "cell_id": 0x0000302})
    core_path.write_text(json.dumps(core))
    ss.main(_argv(out, db, csv_path, ["S1", "S2", "S3"], "--reference-core", str(core_path)))
    assert "identity_core_set | **fail**" in capsys.readouterr().out


def test_main_all_gates_pass_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, db, csv_path = _campaign(tmp_path, {"S1": {}, "S2": {}}, {k: v for k, v in _findings_n3().items() if k in ("S1", "S2")})
    gates = tmp_path / "g.json"
    gates.write_text(json.dumps({"min_carrier_recall": {"lte": 1, "wcdma": 0, "gsm": 1}, "max_wall_clock_cv": 0.5}))
    core_path = tmp_path / "core.json"
    ss.main(_argv(out, db, csv_path, ["S1", "S2"], "--gates", str(gates), "--write-core", str(core_path)))
    capsys.readouterr()
    code = ss.main(_argv(out, db, csv_path, ["S1", "S2"], "--gates", str(gates), "--reference-core", str(core_path)))
    assert code == ss.EXIT_OK


def test_recall_uses_truth_compare_definitions(tmp_path: Path) -> None:
    out, db, csv_path = _campaign(tmp_path, {"S1": {}}, {"S1": _findings_n3()["S1"]})
    conn = ss.open_store_readonly(db)
    try:
        sd = ss.load_sweep(conn, out, "S1")
    finally:
        conn.close()
    rec = ss.per_sweep_recall(sd, stc.load_truth_csv(csv_path), stc.load_identity_truth(csv_path))
    assert rec["lte"]["carrier_recall"] == 2 and rec["lte"]["exact_identity"] == 2
    assert rec["gsm"]["carrier_recall"] == 1 and rec["gsm"]["exact_identity"] == 1


def test_store_opened_read_only(tmp_path: Path) -> None:
    db = tmp_path / "s.sqlite3"
    write_store(db, {"S1": []})
    conn = ss.open_store_readonly(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM sweeps")
    conn.close()


def test_main_without_truth_csv_skips_truth_evaluation(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    out = tmp_path / "survey_out"
    write_sweep(out, "S1")
    db = tmp_path / "store.sqlite3"
    write_store(db, {"S1": []})
    result_path = tmp_path / "result.json"
    assert ss.main([
        "--sweep-ids", "S1", "--survey-out", str(out), "--db", str(db),
        "--json", str(result_path),
    ]) == ss.EXIT_GATES
    assert "no truth CSV was given; recall and truth marking not evaluated" in caplog.text
    assert json.loads(result_path.read_text())["recall"] is None
