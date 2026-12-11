# SPDX-License-Identifier: AGPL-3.0-or-later
"""tools/survey_truth_compare.py -- pure comparison logic plus a tiny
synthetic CSV + sqlite fixture end to end. No hardware, no live store."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tools.survey_truth_compare import (
    TOLERANCE_HZ,
    main,
    Finding,
    TruthRow,
    classify_leak,
    compare_technology,
    load_findings,
    load_scores,
    load_truth_csv,
    match_truth_to_finding,
    truth_carriers,
)


def test_main_requires_truth_csv(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
    assert "--truth-csv" in capsys.readouterr().err


@pytest.mark.parametrize("offset_hz,matched", [(0.0, True), (-0.4, True), (200_000.0, False)])
def test_gsm_centre_tolerance(offset_hz: float, matched: bool) -> None:
    truth = TruthRow("T1", "gsm", 935.2e6, "decoded", None, "001-01", None)
    finding = Finding("gsm", truth.centre_hz + offset_hz, "decoded", None, "001", "01")
    assert (match_truth_to_finding(truth, [finding], TOLERANCE_HZ["gsm"]) is finding) == matched
    comparison = compare_technology([truth], [finding], "gsm")
    assert comparison.recall == float(matched)


def test_recall_denominators_come_from_csv(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_truth.csv"
    path.write_text(
        "schema_version,finding_id,report_technology,centre_frequency_hz,decode_status,pci,plmn,bandwidth,cell_id\n"
        "1,T1,GSM,935200000,decoded,,001-01,,1\n"
        "1,T2,GSM,935400000,decoded,,001-01,,2\n"
        "1,T3,LTE,1840000000,decoded,3,001-01,10 MHz,3\n"
    )
    rows = load_truth_csv(path)
    identity_rows = load_identity_truth(path)
    for technology, expected in [("gsm", 2), ("lte", 1), ("wcdma", 0)]:
        comparison = compare_technology(rows, [], technology)
        assert comparison.truth_total == expected
        assert comparison.truth_with_identity == expected
        assert compare_identity(identity_rows, [], technology).truth_n == expected
    finding = Finding("gsm", 935.2e6, "decoded", None, "001", "01")
    assert compare_technology(rows, [finding], "gsm").recall == pytest.approx(0.5)


_CSV_HEADER = (
    "schema_version,finding_id,decode_status,report_technology,netmonster_technology,"
    "centre_frequency_mhz,centre_frequency_hz,reported_band,normalized_band,plmn,mcc,mnc,"
    "cell_id,pci,bandwidth,first_seen_utc,channel_type,channel_number,frequency_calculation,"
    "source_filename,source_sha256,source_record_index,evidence_flags,notes\n"
)


def _write_truth_csv(path: Path) -> None:
    rows = [
        # LTE: one decoded with PCI, one decoded without, one presence-only
        "1.0.0,F1,decoded,LTE,LTE,1840,1840000000,—,B3,001-09,001,9,0x01,6,10 MHz,"
        "2026-01-01T00:00:00Z,EARFCN,6240,f,src.md,sha,1,flags,notes\n",
        "1.0.0,F2,decoded,LTE,LTE,1850,1850000000,—,B3,001-09,001,9,0x02,7,10 MHz,"
        "2026-01-01T00:00:00Z,EARFCN,6340,f,src.md,sha,2,flags,notes\n",
        "1.0.0,F3,netmonster_observed,LTE,LTE,1860,1860000000,—,B3,001-04,001,4,90001,"
        "—,—,—,2026-01-01,EARFCN,9260,f,src.json,sha,3,flags,notes\n",
        # GSM: one decoded
        "1.0.0,F4,decoded,GSM,GSM,929.6,929600000,—,—,001-01,001,1,1,—,—,"
        "2026-01-01T00:00:00Z,ARFCN,100,f,src.md,sha,4,flags,notes\n",
        # WCDMA: one decoded
        "1.0.0,F5,decoded,WCDMA/HSPA,WCDMA,944.8,944800000,—,—,001-01,001,1,2,—,—,"
        "2026-01-01T00:00:00Z,UARFCN,200,f,src.md,sha,5,flags,notes\n",
    ]
    path.write_text(_CSV_HEADER + "".join(rows))


def _build_store(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE sweeps (id INTEGER PRIMARY KEY, sweep_id TEXT);
        CREATE TABLE observations (id INTEGER PRIMARY KEY, pci INTEGER,
                                    plmn_mcc TEXT, plmn_mnc TEXT);
        CREATE TABLE survey_findings (
            id INTEGER PRIMARY KEY, sweep_ref INTEGER, technology TEXT,
            centre_freq_hz REAL, outcome TEXT, observation_ref INTEGER
        );
        """
    )
    conn.execute("INSERT INTO sweeps (id, sweep_id) VALUES (1, 'SWEEP_TEST')")
    conn.execute("INSERT INTO observations (id, pci, plmn_mcc, plmn_mnc) VALUES (1, 6, '001', '02')")
    conn.execute("INSERT INTO observations (id, pci, plmn_mcc, plmn_mnc) VALUES (2, 99, '001', '02')")
    # LTE 1840 MHz: decoded, PCI matches truth (6)
    conn.execute(
        "INSERT INTO survey_findings (sweep_ref, technology, centre_freq_hz, outcome, observation_ref) "
        "VALUES (1, 'lte', 1840050000, 'decoded', 1)"
    )
    # LTE 1850 MHz: decoded but wrong PCI -- still the only candidate in tolerance
    conn.execute(
        "INSERT INTO survey_findings (sweep_ref, technology, centre_freq_hz, outcome, observation_ref) "
        "VALUES (1, 'lte', 1850000000, 'decode_failed', 2)"
    )
    # GSM 929.6 MHz: decoded, exact frequency
    conn.execute(
        "INSERT INTO survey_findings (sweep_ref, technology, centre_freq_hz, outcome) "
        "VALUES (1, 'gsm', 929600000, 'decoded')"
    )
    # WCDMA: no finding at all -> gap
    conn.commit()
    conn.close()


@pytest.fixture()
def truth_csv(tmp_path: Path) -> Path:
    path = tmp_path / "truth.csv"
    _write_truth_csv(path)
    return path


@pytest.fixture()
def store_path(tmp_path: Path) -> Path:
    path = tmp_path / "store.sqlite3"
    _build_store(path)
    return path


def test_load_truth_csv_normalizes_technology_and_types(truth_csv: Path) -> None:
    rows = load_truth_csv(truth_csv)
    lte = [r for r in rows if r.technology == "lte"]
    assert len(lte) == 3
    decoded_1840 = next(r for r in lte if r.centre_hz == 1840000000.0)
    assert decoded_1840.decode_status == "decoded"
    assert decoded_1840.pci == 6
    assert decoded_1840.plmn == "001-09"
    observed_1860 = next(r for r in lte if r.centre_hz == 1860000000.0)
    assert observed_1860.decode_status == "netmonster_observed"
    assert observed_1860.pci is None


def test_truth_carriers_dedup_prefers_decoded_over_observed() -> None:
    rows = [
        TruthRow("A", "lte", 1840e6, "netmonster_observed", None, None, None),
        TruthRow("B", "lte", 1840e6, "decoded", 5, "001-01", "10 MHz"),
    ]
    carriers = truth_carriers(rows, "lte", decoded_only=False)
    assert len(carriers) == 1
    assert carriers[0].decode_status == "decoded"
    assert carriers[0].finding_id == "B"


def test_match_truth_to_finding_prefers_pci_match_within_tolerance() -> None:
    truth = TruthRow("A", "lte", 1840e6, "decoded", 6, "001-09", "10 MHz")
    findings = [
        Finding(technology="lte", centre_hz=1_840_050_000.0, outcome="unverified",
                pci=99, plmn_mcc="001", plmn_mnc="09"),
        Finding(technology="lte", centre_hz=1_840_060_000.0, outcome="decoded",
                pci=6, plmn_mcc="001", plmn_mnc="09"),
    ]
    match = match_truth_to_finding(truth, findings, tolerance_hz=100_000.0)
    assert match is not None
    assert match.pci == 6
    assert match.outcome == "decoded"


def test_match_truth_to_finding_respects_tolerance() -> None:
    truth = TruthRow("A", "gsm", 929_600_000.0, "decoded", None, None, None)
    findings = [Finding(technology="gsm", centre_hz=929_800_000.0, outcome="decoded",
                        pci=None, plmn_mcc=None, plmn_mnc=None)]
    assert match_truth_to_finding(truth, findings, tolerance_hz=0.0) is None
    assert match_truth_to_finding(truth, findings, tolerance_hz=200_000.0) is not None


def test_compare_technology_end_to_end(truth_csv: Path, store_path: Path) -> None:
    truth_rows = load_truth_csv(truth_csv)
    conn = sqlite3.connect(store_path)
    conn.row_factory = sqlite3.Row
    findings = load_findings(conn, "SWEEP_TEST")
    conn.close()

    lte = compare_technology(truth_rows, findings, "lte")
    assert lte.truth_total == 3
    assert lte.truth_with_identity == 2
    assert len(lte.reached.get("decoded", [])) == 1
    assert lte.reached["decoded"][0].centre_hz == 1840000000.0
    assert len(lte.reached.get("decode_failed", [])) == 1
    assert len(lte.no_finding) == 1
    assert lte.recall == pytest.approx(0.5)

    gsm = compare_technology(truth_rows, findings, "gsm")
    assert gsm.truth_with_identity == 1
    assert gsm.recall == pytest.approx(1.0)

    wcdma = compare_technology(truth_rows, findings, "wcdma")
    assert wcdma.truth_with_identity == 1
    assert wcdma.recall == pytest.approx(0.0)
    assert len(wcdma.no_finding) == 1


def test_load_scores_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "scores.jsonl"
    path.write_text(
        '{"centre_hz": 1840000000.0, "scores": [{"technology": "lte", '
        '"surrogate_margin_db": 3.5, "score_db": 20.0, "detail": {"tier": "normal"}}]}\n'
        "\n"
    )
    rows = load_scores(path)
    assert len(rows) == 1
    assert rows[0]["centre_hz"] == 1840000000.0


def test_load_scores_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_scores(tmp_path / "missing.jsonl") == []


def test_classify_leak_finds_best_score_within_tolerance() -> None:
    truth = TruthRow("A", "lte", 1_840_000_000.0, "decoded", 6, "001-09", "10 MHz")
    rows = [
        {"centre_hz": 1_840_100_000.0, "scores": [
            {"technology": "lte", "surrogate_margin_db": 1.0, "score_db": 15.0,
             "detail": {"tier": "weak"}},
        ]},
        {"centre_hz": 1_840_300_000.0, "scores": [
            {"technology": "lte", "surrogate_margin_db": 3.5, "score_db": 20.0,
             "detail": {"tier": "normal"}},
        ]},
    ]
    leak = classify_leak(truth, rows, tolerance_hz=600_000.0)
    assert leak.present is True
    assert leak.best_surrogate_margin_db == 3.5
    assert leak.tier == "normal"


def test_classify_leak_absent_when_nothing_nearby() -> None:
    truth = TruthRow("A", "lte", 1_840_000_000.0, "decoded", None, None, None)
    rows = [{"centre_hz": 900_000_000.0, "scores": [
        {"technology": "lte", "surrogate_margin_db": 5.0, "score_db": 25.0, "detail": {}},
    ]}]
    leak = classify_leak(truth, rows, tolerance_hz=600_000.0)
    assert leak.present is False
    assert leak.best_surrogate_margin_db is None


# -- M26: exact identity agreement, beside the unchanged historical metric ------------

from tools.survey_truth_compare import (  # noqa: E402
    IdentityFinding,
    IdentityTruth,
    compare_identity,
    identity_matches,
    load_identity_findings,
    load_identity_truth,
)


def _id_truth(tech="wcdma", hz=944.8e6, pci=None, cell_id=None, plmn="00101"):
    return IdentityTruth("T", tech, hz, pci, cell_id, plmn)


def test_historical_metric_still_counts_a_carrier_whose_cell_is_wrong() -> None:
    """The reason the identity metric exists: the old matcher accepts any
    decoded cell on the carrier."""
    truth = TruthRow("T", "wcdma", 944.8e6, "decoded", None, "00101", None)
    wrong = Finding("wcdma", 944.8e6, "decoded", None, "999", "01")
    assert match_truth_to_finding(truth, [wrong], 100_000.0) is wrong
    assert not identity_matches(_id_truth(cell_id=1234), IdentityFinding("wcdma", 944.8e6, "decoded", None, "999"))


def test_identity_requires_decoded_and_every_truth_field() -> None:
    truth = _id_truth("lte", 1840e6, pci=6, cell_id=1)
    assert identity_matches(truth, IdentityFinding("lte", 1840e6, "decoded", 6, "0x01"))
    assert not identity_matches(truth, IdentityFinding("lte", 1840e6, "decoded", 7, "0x1"))
    assert not identity_matches(truth, IdentityFinding("lte", 1840e6, "decoded", 6, "0x2"))
    assert not identity_matches(truth, IdentityFinding("lte", 1840e6, "partial", 6, "0x1"))


def test_pci_only_truth_row_matches_on_pci_alone() -> None:
    truth = _id_truth("lte", 1841.5e6, pci=119, cell_id=None)
    assert truth.basis == "pci_only"
    assert identity_matches(truth, IdentityFinding("lte", 1841.5e6, "decoded", 119, "0xABC"))
    assert not identity_matches(truth, IdentityFinding("lte", 1841.5e6, "decoded", 120, "0xABC"))


def test_plmn_only_truth_row_cannot_match_exactly_but_is_listed() -> None:
    truth = _id_truth("gsm", 929.6e6, pci=None, cell_id=None)
    assert truth.basis == "plmn_only"
    cmp_ = compare_identity([truth], [IdentityFinding("gsm", 929.6e6, "decoded", None, "5")], "gsm")
    assert cmp_.truth_n == 1 and not cmp_.exact and len(cmp_.misses) == 1


def test_multi_cell_carrier_any_one_matching_cell_counts_and_none_is_picked() -> None:
    truth = _id_truth("wcdma", 944.8e6, cell_id=222)
    cells = [IdentityFinding("wcdma", 944.8e6, "decoded", None, cid) for cid in ("111", "222", "333")]
    cmp_ = compare_identity([truth], cells, "wcdma")
    assert len(cmp_.exact) == 1
    # a miss reports every cell found on the carrier, not one chosen cell
    miss = compare_identity([_id_truth("wcdma", 944.8e6, cell_id=444)], cells, "wcdma")
    assert len(miss.misses) == 1 and len(miss.misses[0][1]) == 3


def test_identity_tolerance_follows_the_historical_one() -> None:
    truth = _id_truth("gsm", 929.6e6, cell_id=5)
    near = IdentityFinding("gsm", 929.6e6 + 50e3, "decoded", None, "5")
    assert not compare_identity([truth], [near], "gsm").exact           # Outside GSM tolerance
    truth_l = _id_truth("lte", 1840e6, pci=1)
    assert compare_identity([truth_l], [IdentityFinding("lte", 1840e6 + 50e3, "decoded", 1, None)], "lte").exact


def test_load_identity_truth_and_findings_from_fixtures(tmp_path: Path) -> None:
    csv_path = tmp_path / "t.csv"
    _write_truth_csv(csv_path)
    truth = load_identity_truth(csv_path)
    by_key = {(t.technology, t.centre_hz): t for t in truth}
    assert by_key[("lte", 1840e6)].pci == 6 and by_key[("lte", 1840e6)].cell_id == 1
    assert ("lte", 1860e6) not in by_key                      # presence-only row

    db = tmp_path / "s.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE sweeps (id INTEGER PRIMARY KEY, sweep_id TEXT);
        CREATE TABLE observations (id INTEGER PRIMARY KEY, pci INTEGER, cell_id TEXT);
        CREATE TABLE survey_findings (id INTEGER PRIMARY KEY, sweep_ref INTEGER, technology TEXT,
            centre_freq_hz REAL, outcome TEXT, observation_ref INTEGER);
        INSERT INTO sweeps VALUES (1, 'S');
        INSERT INTO observations VALUES (1, 6, '0x1');
        INSERT INTO survey_findings VALUES (1, 1, 'lte', 1840000000, 'decoded', 1);
        INSERT INTO survey_findings VALUES (2, 1, NULL, 805000000, 'energy_no_match', NULL);
        """
    )
    conn.row_factory = sqlite3.Row
    found = load_identity_findings(conn, "S")
    conn.close()
    assert [(f.technology, f.pci, f.cell_id) for f in found] == [("lte", 6, "0x1")]
    assert compare_identity(truth, found, "lte").exact


def test_historical_stdout_is_an_exact_prefix_of_the_new_output(
    truth_csv: Path, store_path: Path, tmp_path: Path, capsys
) -> None:
    from tools.survey_truth_compare import main

    args = ["--db", str(store_path), "--truth-csv", str(truth_csv), "--sweep-id", "SWEEP_TEST",
            "--survey-out", str(tmp_path / "none")]
    # The fixture store has no observations.cell_id, so only the legacy path runs.
    assert main(args + ["--no-identity"]) == 0
    legacy = capsys.readouterr().out
    assert "Exact identity" not in legacy and "Store-level recall" in legacy
