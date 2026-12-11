# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/store.py -- docs/REPORTING.md §1-§2, docs/ROADMAP.md M7.

No hardware: everything here is pure SQLite plus CellReport fixtures.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.store import Location, _split_cell_id, import_jsonl, import_report, open_store


def _report(**overrides) -> CellReport:
    base = dict(
        schema_version=SCHEMA_VERSION,
        technology="lte",
        timestamp_utc="2026-08-18T10:00:00Z",
        centre_freq_hz=1840000000.0,
        bandwidth_hz=15000000.0,
        arfcn=1675,
        band=3,
        cell_id=None,
        pci=101,
        plmn=Plmn(mcc="001", mnc="07"),
        tac_lac=1,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="srsran_4g@test",
        source="sigmf:cap1",
        confidence="decoded",
        extra={},
    )
    base.update(overrides)
    return CellReport(**base)


def test_new_cell_and_observation_created(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    result = import_report(conn, _report())
    assert result.cell_created is True
    assert result.observation_created is True
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 1


def test_reimporting_identical_report_adds_nothing(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    report = _report()
    import_report(conn, report)
    result = import_report(conn, report)
    assert result.cell_created is False
    assert result.observation_created is False
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 1


def test_repeat_observation_of_known_cell_appends(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report(cell_id="0x0000101", source="sigmf:cap1"))
    result = import_report(
        conn, _report(cell_id="0x0000101", source="sigmf:cap2", timestamp_utc="2026-08-18T11:00:00Z")
    )
    assert result.cell_created is False
    assert result.observation_created is True
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 2


def test_weak_key_promoted_when_cell_id_later_decodes(tmp_path):
    """docs/REPORTING.md §2: a (freq, pci) row that later yields a cell_id is
    promoted, not duplicated -- one cell row throughout, key_kind flips."""
    conn = open_store(tmp_path / "store.sqlite3")
    weak = _report(cell_id=None, source="sigmf:cap1")
    import_report(conn, weak)
    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["key_kind"] == "freq_pci"
    assert row["first_seen"] == "2026-08-18T10:00:00Z"

    strong = _report(cell_id="0x0000101", source="sigmf:cap2", timestamp_utc="2026-08-18T12:00:00Z")
    result = import_report(conn, strong)
    assert result.cell_created is False
    assert result.cell_promoted is True
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1

    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["key_kind"] == "cell_id"
    assert row["cell_id"] == "0x0000101"
    assert row["first_seen"] == "2026-08-18T10:00:00Z"  # kept, not reset
    assert row["last_seen"] == "2026-08-18T12:00:00Z"
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 2


def test_wcdma_weak_key_promoted_when_cell_id_later_decodes(tmp_path):
    """M13 Stage F: the same weak-key promotion path M7 built for LTE fires
    for WCDMA now that a cell can reach SIB3 -- `_strong_key`/`_weak_key`
    already key on `report.technology`, so this needs no WCDMA-specific
    code, only a WCDMA-shaped fixture proving it (docs/ROADMAP.md M13 Stage
    F task 3)."""
    conn = open_store(tmp_path / "store.sqlite3")
    weak = _report(
        technology="wcdma", pci=77, cell_id=None, plmn=None, tac_lac=None,
        bandwidth_hz=5_000_000.0, arfcn=3100, band=8,
        confidence="partial", source="sigmf:cap1",
    )
    import_report(conn, weak)
    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["key_kind"] == "freq_pci"
    assert row["technology"] == "wcdma"

    strong = _report(
        technology="wcdma", pci=77, cell_id="0x0000C80", plmn=Plmn(mcc="001", mnc="08"),
        tac_lac=2, bandwidth_hz=5_000_000.0, arfcn=3100, band=8,
        confidence="decoded", source="sigmf:cap2", timestamp_utc="2026-08-18T12:00:00Z",
    )
    result = import_report(conn, strong)
    assert result.cell_created is False
    assert result.cell_promoted is True
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 1

    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["key_kind"] == "cell_id"
    assert row["cell_id"] == "0x0000C80"
    assert row["tac_lac"] == 2
    # WCDMA has no eNB concept -- the LTE-shaped decomposition must stay
    # null rather than a nonsense split of a Cell Identity that isn't LTE's.
    assert row["enb_id"] is None
    assert row["cell_sector_id"] is None
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 2


def test_different_pci_same_freq_are_different_cells(tmp_path):
    """docs/REPORTING.md §2 rule 3: never key on frequency alone -- two
    different cells were seen on 1840 MHz (PCI 101 and PCI 7)."""
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report(pci=101, cell_id=None, source="sigmf:a"))
    import_report(conn, _report(pci=7, cell_id=None, plmn=None, tac_lac=None, source="sigmf:b"))
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 2


def test_enb_id_and_cell_sector_id_derived_from_cell_id(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    import_report(conn, _report(cell_id="0x0020101", pci=103, source="sigmf:a"))
    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["enb_id"] == 0x00201
    assert row["cell_sector_id"] == 0x01


def test_gsm_cell_id_does_not_go_through_lte_hex_split(tmp_path):
    """docs/ROADMAP.md M10: a real GSM decode's cell_id ("<LAC>-<CI>",
    docs/PLUGIN_CONTRACT.md §3's GSM row) hit `_split_cell_id`'s
    `int(cell_id_hex, 16)` -- a ValueError, not the phrase "invalid literal
    for int()" one would expect from a bad *hex digit*, since "101-102"
    fails to parse as hex at the very first "-". `enb_id`/`cell_sector_id`
    are LTE-only; any other technology's cell_id must pass through
    untouched, leaving both columns NULL rather than raising.
    """
    conn = open_store(tmp_path / "store.sqlite3")
    result = import_report(
        conn,
        _report(
            technology="gsm", cell_id="101-102", pci=None,
            band=None, bandwidth_hz=200_000.0, arfcn=57, source="sigmf:gsm_a",
        ),
    )
    assert result.cell_created is True
    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["cell_id"] == "101-102"
    assert row["enb_id"] is None
    assert row["cell_sector_id"] is None


def test_split_cell_id_is_none_none_for_wcdma():
    """docs/WCDMA_DECODER.md §6/M12 Stage C2: WCDMA's `cell_id` is always
    null this milestone (no SIB3 decode -- M13 is not authorized), so
    `_split_cell_id` is never reached through `import_report`'s `if
    report.cell_id is not None` guard in practice. M10 made the function
    itself technology-aware regardless (`if technology != "lte": return
    None, None`) rather than assuming every RAT can be added to that guard
    safely later -- checked directly here rather than assumed, mirroring
    `test_gsm_cell_id_does_not_go_through_lte_hex_split` above."""
    assert _split_cell_id("wcdma", "anything") == (None, None)


def test_split_cell_id_is_none_none_for_nr(tmp_path):
    """M11 Stage E: an NR Cell Identity must not be split, and cannot be.

    NR's NCI is 36 bits, not LTE's 28, and TS 23.003 §19.6 divides it into a
    gNB Identifier of **22 to 32** bits plus a Cell Identifier -- a boundary
    whose `gNB-ID-Length` is carried over NGAP and in OAM and is never
    broadcast on the downlink. Eleven candidate splits and nothing in SIB1 to
    choose between them, so `_split_cell_id` returns (None, None) and the
    whole value stays in `cell_id`.

    Unlike the GSM row above, an NR `cell_id` is valid hex and would *not*
    raise -- `int("0x001234501", 16)` is 4886785, and the LTE rule would
    cheerfully report `enb_id = 0x00123` from it. That silent plausible answer
    is what this test exists to prevent, and it is why the technology check
    matters more here than it did for GSM.
    """
    assert _split_cell_id("nr5g", "0x001234501") == (None, None)

    conn = open_store(tmp_path / "store.sqlite3")
    result = import_report(
        conn,
        _report(
            technology="nr5g", cell_id="0x001234501", pci=401,
            plmn=Plmn(mcc="001", mnc="07"), tac_lac=0xABCDEF,
            band=7, bandwidth_hz=None, arfcn=531870, source="sigmf:nr_a",
        ),
    )
    assert result.cell_created is True
    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["cell_id"] == "0x001234501"
    assert row["enb_id"] is None
    assert row["cell_sector_id"] is None
    # NR's TAC is 24 bits; the shared column must carry a value LTE's 16-bit
    # field could never hold.
    assert row["tac_lac"] == 0xABCDEF > 0xFFFF


def test_wcdma_cells_are_weak_keyed_and_never_split_by_the_lte_hex_rule(tmp_path):
    """A WCDMA CellReport (pci = primary scrambling code, cell_id always
    null per docs/PLUGIN_CONTRACT.md §3) must key on (technology,
    centre_freq_hz, pci) like any other cell_id-less report, and must not
    exercise the LTE-specific enb_id/cell_sector_id split at all."""
    conn = open_store(tmp_path / "store.sqlite3")
    result = import_report(
        conn,
        _report(
            technology="wcdma", cell_id=None, pci=77, plmn=None, tac_lac=None,
            band=8, bandwidth_hz=5_000_000.0, arfcn=3100, source="sigmf:wcdma_a",
        ),
    )
    assert result.cell_created is True
    row = conn.execute("SELECT * FROM cells").fetchone()
    assert row["key_kind"] == "freq_pci"
    assert row["pci"] == 77
    assert row["enb_id"] is None
    assert row["cell_sector_id"] is None


def test_one_enb_three_cells_across_bands(tmp_path):
    """docs/ROADMAP.md M7 gate: PLMN 001-08 shows one eNB 0x00201 with three
    cells across bands 1, 3, and 41."""
    conn = open_store(tmp_path / "store.sqlite3")
    plmn = Plmn(mcc="001", mnc="08")
    import_report(conn, _report(
        centre_freq_hz=2160000000.0, band=1, pci=103, cell_id="0x0020101",
        plmn=plmn, source="sigmf:a",
    ))
    import_report(conn, _report(
        centre_freq_hz=1870000000.0, band=3, pci=103, cell_id="0x002011E",
        plmn=plmn, source="sigmf:b",
    ))
    import_report(conn, _report(
        centre_freq_hz=2550000000.0, band=41, pci=103, cell_id="0x002015A",
        plmn=plmn, source="sigmf:c",
    ))
    rows = conn.execute(
        "SELECT enb_id, band FROM cells WHERE plmn_mcc='001' AND plmn_mnc='08'"
    ).fetchall()
    assert len(rows) == 3
    assert {r["enb_id"] for r in rows} == {0x00201}
    assert {r["band"] for r in rows} == {1, 3, 41}


def test_no_pci_no_cell_id_produces_no_cell_row(tmp_path):
    """docs/REPORTING.md §2 rule 4: a record with no PCI and no cell ID is
    not a cell -- it must produce an observation with cell_ref NULL and
    mint no cell row at all, regardless of how many such records are seen."""
    conn = open_store(tmp_path / "store.sqlite3")
    r1 = _report(pci=None, cell_id=None, plmn=None, tac_lac=None, bandwidth_hz=None,
                  arfcn=None, band=None, confidence="unverified", source="sigmf:a")
    r2 = _report(pci=None, cell_id=None, plmn=None, tac_lac=None, bandwidth_hz=None,
                  arfcn=None, band=None, confidence="unverified", source="sigmf:b")
    result1 = import_report(conn, r1)
    result2 = import_report(conn, r2)
    assert result1.cell_row_id is None
    assert result2.cell_row_id is None
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 2
    assert conn.execute(
        "SELECT COUNT(*) FROM observations WHERE cell_ref IS NULL"
    ).fetchone()[0] == 2


def test_rescanning_empty_frequency_from_differently_named_captures_mints_no_cells(tmp_path):
    """The bug this fix targets: re-importing *differently named* captures of
    the same empty frequency previously each minted a new phantom cell keyed
    on the capture's own `source` string. A genuine rescan (not a re-import
    of the same file) must still add zero cells."""
    jsonl_a = tmp_path / "sweep_a.jsonl"
    jsonl_b = tmp_path / "sweep_b_rescan.jsonl"
    empty_freq_report = _report(
        pci=None, cell_id=None, plmn=None, tac_lac=None, bandwidth_hz=None,
        arfcn=None, band=None, confidence="unverified", centre_freq_hz=763000000.0,
    )
    import dataclasses as _dc
    import json as _json
    jsonl_a.write_text(_json.dumps(
        _dc.replace(empty_freq_report, source="sigmf:sweep1_763").to_dict()
    ) + "\n")
    jsonl_b.write_text(_json.dumps(
        _dc.replace(empty_freq_report, source="sigmf:sweep2_763_rescan").to_dict()
    ) + "\n")

    conn = open_store(tmp_path / "store.sqlite3")
    import_jsonl(conn, jsonl_a)
    import_jsonl(conn, jsonl_b)

    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 2


def test_location_stored_on_observation_not_cell(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    location = Location(lat=-0.25, lon=-120.5, label="test site", source="manual")
    import_report(conn, _report(), location)
    obs = conn.execute("SELECT * FROM observations").fetchone()
    assert (obs["lat"], obs["lon"]) == (-0.25, -120.5)
    assert obs["location_source"] == "manual"
    cols = [d[0] for d in conn.execute("SELECT * FROM cells").description]
    assert "lat" not in cols


@pytest.mark.parametrize(
    "interrupted", ["none", "one_rename", "replacement_schema", "conflicting_replacement"],
)
def test_open_store_migrates_pre_m9_schema(tmp_path, interrupted):
    """A database written by the old code (observations.cell_ref NOT NULL,
    cells.source_key present, phantom source-keyed cells) must migrate
    cleanly: phantom cells are dropped and their observations re-pointed at
    cell_ref = NULL, real cells and observations survive untouched."""
    from cellscan.store import _SCHEMA

    db_path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE cells (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            technology TEXT NOT NULL, key_kind TEXT NOT NULL,
            strong_key TEXT, weak_key TEXT, source_key TEXT,
            plmn_mcc TEXT, plmn_mnc TEXT, cell_id TEXT,
            enb_id INTEGER, cell_sector_id INTEGER,
            centre_freq_hz REAL, pci INTEGER, band INTEGER, bandwidth_hz REAL,
            arfcn INTEGER, tac_lac INTEGER, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
        );
        CREATE UNIQUE INDEX idx_cells_strong_key ON cells(strong_key) WHERE strong_key IS NOT NULL;
        CREATE UNIQUE INDEX idx_cells_weak_key ON cells(weak_key) WHERE weak_key IS NOT NULL;
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cell_ref INTEGER NOT NULL REFERENCES cells(id),
            observation_key TEXT NOT NULL UNIQUE, schema_version TEXT NOT NULL,
            technology TEXT NOT NULL, timestamp_utc TEXT NOT NULL,
            centre_freq_hz REAL NOT NULL, bandwidth_hz REAL, arfcn INTEGER, band INTEGER,
            cell_id TEXT, pci INTEGER, plmn_mcc TEXT, plmn_mnc TEXT, tac_lac INTEGER,
            rssi_dbm REAL, rsrp_dbm REAL, rsrq_db REAL, snr_db REAL,
            decoder TEXT NOT NULL, source TEXT NOT NULL, confidence TEXT NOT NULL,
            extra TEXT NOT NULL, lat REAL, lon REAL, location_label TEXT, location_source TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO cells (id, technology, key_kind, weak_key, centre_freq_hz, pci, "
        "first_seen, last_seen) VALUES (1, 'lte', 'freq_pci', 'lte|1840000000|101', "
        "1840000000.0, 101, 't1', 't1')"
    )
    conn.execute(
        "INSERT INTO cells (id, technology, key_kind, source_key, first_seen, last_seen) "
        "VALUES (2, 'lte', 'source', 'lte|source|sigmf:a|None|None', 't2', 't2')"
    )
    conn.execute(
        "INSERT INTO observations (id, cell_ref, observation_key, schema_version, technology, "
        "timestamp_utc, centre_freq_hz, decoder, source, confidence, extra) VALUES "
        "(1, 1, 'obs1', '1.0', 'lte', 't1', 1840000000.0, 'd', 's1', 'partial', '{}')"
    )
    conn.execute(
        "INSERT INTO observations (id, cell_ref, observation_key, schema_version, technology, "
        "timestamp_utc, centre_freq_hz, decoder, source, confidence, extra) VALUES "
        "(2, 2, 'obs2', '1.0', 'lte', 't2', 763000000.0, 'd', 's2', 'unverified', '{}')"
    )
    conn.commit()
    if interrupted != "none":
        conn.execute("ALTER TABLE cells RENAME TO cells_old_phantom_migration")
    if interrupted in {"replacement_schema", "conflicting_replacement"}:
        conn.execute("ALTER TABLE observations RENAME TO observations_old_phantom_migration")
        conn.executescript(_SCHEMA)
    if interrupted == "conflicting_replacement":
        conn.execute(
            "INSERT INTO cells (id, technology, key_kind, first_seen, last_seen) "
            "VALUES (1, 'nr', 'freq_pci', 'other', 'other')"
        )
        conn.commit()
    conn.close()

    if interrupted == "conflicting_replacement":
        with pytest.raises(sqlite3.DatabaseError, match="populated replacement"):
            open_store(db_path)
        conn = sqlite3.connect(db_path)
        assert conn.execute("SELECT COUNT(*) FROM observations_old_phantom_migration").fetchone()[0] == 2
        assert conn.execute("SELECT technology FROM cells WHERE id = 1").fetchone()[0] == "nr"
        conn.close()
        return

    migrated = open_store(db_path)
    cells = migrated.execute("SELECT id, key_kind FROM cells").fetchall()
    assert [(r["id"], r["key_kind"]) for r in cells] == [(1, "freq_pci")]

    obs = {r["id"]: r["cell_ref"] for r in migrated.execute("SELECT id, cell_ref FROM observations")}
    assert obs == {1: 1, 2: None}

    cols = [c[1] for c in migrated.execute("PRAGMA table_info(cells)").fetchall()]
    assert "source_key" not in cols
    indexes = {row["name"]: row["unique"] for row in migrated.execute("PRAGMA index_list(cells)")}
    assert indexes["idx_cells_strong_key"] == 1
    assert indexes["idx_cells_weak_key"] == 0
    assert migrated.execute("PRAGMA foreign_key_check").fetchall() == []


def test_import_jsonl_idempotent(tmp_path):
    """docs/ROADMAP.md M7 gate: importing the same file twice adds zero
    cells and zero observations the second time."""
    jsonl_path = tmp_path / "records.jsonl"
    reports = [
        _report(pci=101, cell_id=None, source="sigmf:a"),
        _report(pci=101, cell_id="0x0000101", source="sigmf:b", timestamp_utc="2026-08-18T11:00:00Z"),
    ]
    import json as _json
    jsonl_path.write_text("\n".join(_json.dumps(r.to_dict()) for r in reports) + "\n")

    conn = open_store(tmp_path / "store.sqlite3")
    first = import_jsonl(conn, jsonl_path)
    assert sum(r.cell_created for r in first) >= 1
    assert sum(r.observation_created for r in first) == 2

    cells_before = conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0]
    observations_before = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]

    second = import_jsonl(conn, jsonl_path)
    assert all(r.cell_created is False for r in second)
    assert all(r.observation_created is False for r in second)
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == cells_before
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == observations_before


# ---------------------------------------------------------------------------
# M11 Stage B — the NR PCI range, and the check that is not there
# ---------------------------------------------------------------------------
#
# docs/NR_DECODER.md §3.4. The stage was asked to widen a pci range check if
# one existed. None does: `CellReport` is a plain frozen dataclass with no
# `__post_init__`, `store.py` never inspects the value, and every SQL column
# holding it is a bare INTEGER. So there was nothing to widen, and these
# tests pin the *actual* behaviour at the NR boundary instead — which is what
# Stage C will depend on when it emits a report.


def test_nr_pci_1007_survives_the_whole_path(tmp_path):
    """504..1007 are legal NR PCIs and illegal LTE ones. Nothing rejects them.

    The boundary test the stage asked for. It passes today *because* no range
    check exists, not because one was widened — and if a future change adds
    an LTE-shaped 0..503 check, this fails loudly rather than silently
    dropping every NR cell above 503.
    """
    conn = open_store(tmp_path / "s.sqlite3")
    for pci in (0, 503, 504, 1007):
        import_report(
            conn,
            _report(
                technology="nr",
                pci=pci,
                centre_freq_hz=2659350000.0,
                cell_id=None,
                plmn=None,
                tac_lac=None,
                confidence="partial",
                source=f"sigmf:nr{pci}",
                extra={"n_id_1": pci // 3, "n_id_2": pci % 3},
            ),
        )
    rows = [
        r["pci"]
        for r in conn.execute(
            "SELECT pci FROM cells WHERE technology = 'nr' ORDER BY pci"
        )
    ]
    assert rows == [0, 503, 504, 1007]


def test_nr_and_lte_pci_of_the_same_number_are_different_cells(tmp_path):
    """The weak key is (technology, centre_freq_hz, pci), so a PCI collision
    across RATs cannot merge two cells. Worth pinning now that two RATs use
    overlapping pci ranges for genuinely different quantities."""
    conn = open_store(tmp_path / "s.sqlite3")
    import_report(conn, _report(technology="lte", pci=435, cell_id=None, source="sigmf:a"))
    import_report(conn, _report(technology="nr", pci=435, cell_id=None, source="sigmf:b"))
    techs = sorted(r["technology"] for r in conn.execute("SELECT technology FROM cells"))
    assert techs == ["lte", "nr"]


def test_cell_report_does_not_range_check_pci():
    """Recorded deliberately: a silent absence is worth a test.

    `CellReport` accepts an out-of-range pci without complaint, in either
    direction. This documents the contract as it actually is rather than as
    its comment used to imply, and it is the reason docs/NR_DECODER.md §3.4
    exists at all. Change this test only alongside a deliberate decision to
    start validating, which is a `PLUGIN_CONTRACT.md` change.
    """
    assert _report(technology="nr", pci=99_999).pci == 99_999
    assert _report(technology="lte", pci=-1).pci == -1

def test_strong_cells_sharing_frequency_and_pci_leave_weak_sightings_unlinked(tmp_path):
    path = tmp_path / "store.sqlite3"
    conn = open_store(path)
    weak = _report(source="sigmf:weak")
    first = import_report(conn, _report(cell_id="0x0000101", source="sigmf:first"))
    assert import_report(conn, weak).cell_row_id == first.cell_row_id
    second = import_report(conn, _report(cell_id="0x0000201", source="sigmf:second"))
    assert second.cell_row_id != first.cell_row_id

    assert import_report(conn, weak).cell_row_id is None
    conn.close()
    conn = open_store(path)
    assert import_report(conn, _report(source="sigmf:later")).cell_row_id is None
    assert [tuple(r) for r in conn.execute("SELECT source, cell_ref FROM observations ORDER BY id")] == [
        ("sigmf:first", first.cell_row_id),
        ("sigmf:weak", None),
        ("sigmf:second", second.cell_row_id),
        ("sigmf:later", None),
    ]


def test_alias_migration_recovers_other_frequencies_from_identified_reports(tmp_path):
    path = tmp_path / "store.sqlite3"
    conn = open_store(path)
    first = import_report(conn, _report(cell_id="0x0000101"))
    import_report(conn, _report(cell_id="0x0000101", centre_freq_hz=1841e6))
    # Recreate the previous schema's weak index and discard the new bridge.
    conn.execute("DROP TABLE cell_weak_aliases")
    conn.execute("DROP INDEX idx_cells_weak_key")
    conn.execute("CREATE UNIQUE INDEX idx_cells_weak_key ON cells(weak_key) WHERE weak_key IS NOT NULL")
    conn.close()

    conn = open_store(path)
    assert import_report(conn, _report(centre_freq_hz=1841e6)).cell_row_id == first.cell_row_id
    other = import_report(conn, _report(cell_id="0x0000201", centre_freq_hz=1841e6))
    assert other.cell_row_id != first.cell_row_id
    assert import_report(conn, _report(centre_freq_hz=1841e6, source="sigmf:weak")).cell_row_id is None


def test_earlier_reports_extend_first_seen_across_promotion_and_touch(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    late = "2000-01-01T00:00:00.1Z"
    early = "2000-01-01T01:00:00+01:00"
    import_report(conn, _report(timestamp_utc=late))
    import_report(conn, _report(cell_id="0x0000101", timestamp_utc="2000-01-01T00:00:00.05Z"))
    import_report(conn, _report(cell_id="0x0000101", timestamp_utc=early))
    assert tuple(conn.execute("SELECT first_seen, last_seen FROM cells").fetchone()) == (early, late)

    precise_late = "2000-01-01T01:00:00.100000001+01:00"
    import_report(conn, _report(cell_id="0x0000101", timestamp_utc=precise_late))
    assert tuple(conn.execute("SELECT first_seen, last_seen FROM cells").fetchone()) == (early, precise_late)


def test_jsonl_failure_rolls_back_all_lines_and_valid_file_commits_once(tmp_path):
    conn = open_store(tmp_path / "store.sqlite3")
    path = tmp_path / "reports.jsonl"
    line = json.dumps(_report().to_dict()) + "\n"
    path.write_text(line + "{invalid", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        import_jsonl(conn, path)
    assert conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0

    path.write_text(line * 2, encoding="utf-8")
    trace = []
    conn.set_trace_callback(trace.append)
    assert [result.observation_created for result in import_jsonl(conn, path)] == [True, False]
    assert trace.count("COMMIT") == 1
