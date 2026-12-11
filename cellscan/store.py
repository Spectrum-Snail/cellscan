# SPDX-License-Identifier: AGPL-3.0-or-later
"""The survey store -- docs/REPORTING.md §1-§2. Identity and sighting tables:

`cells`         one row per distinct cell   -- identity, first_seen, last_seen
`observations`  one row per decode          -- cell_ref, time, location, measurements

`CellReport` stays exactly as `docs/PLUGIN_CONTRACT.md` freezes it (§1 of
REPORTING.md: "the sink splits it across the two tables on write. No schema
version bump."). Nothing here reads or writes a `CellReport` field that
`PLUGIN_CONTRACT.md` does not already define, except the location columns
(docs/REPORTING.md §4), which are supplied by the caller (the CLI's
`--location-*` flags), never decoded.

Deduplication (docs/REPORTING.md §2), in order of preference:

1. `(technology, plmn, cell_id)` -- the real key, only available once SIB1's
   `cellIdentity` has decoded.
2. `(technology, centre_freq_hz, pci)` -- fallback when SIB1 did not decode.
   An alias is only a probable match. If it belongs to several strong
   identities, weak sightings at that alias remain observations without cell links.
3. Never key on frequency alone (REPORTING.md §2 rule 3).
4. **A record with no PCI and no cell ID is not a cell** (REPORTING.md §2 rule
   4). `unverified` means nothing was found, so it produces an observation
   with `cell_ref = NULL` -- no cell row at all. Keying such a record on the
   capture's own `source` string (the previous approach) made the key unique
   by construction, so every rescan of an empty frequency minted a fresh
   phantom cell; this store no longer does that.

A row keyed by (2) that later yields a `cell_id` is **promoted**: the
existing row gains the strong key and identity fields, keeps its
`first_seen` and its observation history, and `key_kind` flips from
`"freq_pci"` to `"cell_id"`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from cellscan.model.cell_report import CellReport
from cellscan.model.survey_finding import (
    Sweep,
    SurveyFinding,
    SurveyOutcome,
    outcome_for_confidence,
)
from cellscan.model.lte_constants import CELL_IDENTITY_BITS

logger = logging.getLogger("cellscan.store")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cells (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    technology TEXT NOT NULL,
    key_kind TEXT NOT NULL,          -- 'cell_id' | 'freq_pci'
    strong_key TEXT,                 -- (technology, plmn, cell_id)
    weak_key TEXT,                   -- (technology, centre_freq_hz, pci)
    plmn_mcc TEXT,
    plmn_mnc TEXT,
    cell_id TEXT,
    enb_id INTEGER,                  -- top 20 bits of cell_id -- docs/PLUGIN_CONTRACT.md §3
    cell_sector_id INTEGER,          -- low 8 bits of cell_id
    centre_freq_hz REAL,
    pci INTEGER,
    band INTEGER,
    bandwidth_hz REAL,
    arfcn INTEGER,
    tac_lac INTEGER,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_cells_strong_key
    ON cells(strong_key) WHERE strong_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_cells_weak_key
    ON cells(weak_key) WHERE weak_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS cell_weak_aliases (
    weak_key TEXT NOT NULL,
    cell_ref INTEGER NOT NULL REFERENCES cells(id),
    PRIMARY KEY (weak_key, cell_ref)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_weak_aliases_cell ON cell_weak_aliases(cell_ref);

CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    -- NULL when the report has neither pci nor cell_id (REPORTING.md §2 rule
    -- 4): "not a cell" observations are recorded against the frequency only.
    cell_ref INTEGER REFERENCES cells(id),
    observation_key TEXT NOT NULL UNIQUE,  -- hash of the CellReport, for idempotent re-import
    schema_version TEXT NOT NULL,
    technology TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    centre_freq_hz REAL NOT NULL,
    bandwidth_hz REAL,
    arfcn INTEGER,
    band INTEGER,
    cell_id TEXT,
    pci INTEGER,
    plmn_mcc TEXT,
    plmn_mnc TEXT,
    tac_lac INTEGER,
    rssi_dbm REAL,
    rsrp_dbm REAL,
    rsrq_db REAL,
    snr_db REAL,
    decoder TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence TEXT NOT NULL,
    extra TEXT NOT NULL,
    lat REAL,
    lon REAL,
    location_label TEXT,
    location_source TEXT
);

-- M15 Stage D -- docs/ARCHITECTURE.md D22. A sweep is a first-class object:
-- without one, two survey runs are an undifferentiated pile of findings and
-- "what changed since last time" cannot be asked.
CREATE INDEX IF NOT EXISTS idx_observations_cell ON observations(cell_ref);
CREATE INDEX IF NOT EXISTS idx_observations_weak ON observations(technology, pci, centre_freq_hz);

CREATE TABLE IF NOT EXISTS sweeps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sweep_id TEXT NOT NULL UNIQUE,       -- operator-supplied label, e.g. 'example-sweep'
    started_utc TEXT NOT NULL,
    finished_utc TEXT,
    lat REAL,
    lon REAL,
    location_label TEXT,
    location_source TEXT,                -- 'manual' | 'gps' | 'estimated'
    tile_plan TEXT NOT NULL,             -- JSON, the plan as executed
    tile_plan_fingerprint TEXT NOT NULL, -- sha256 of the above, for comparing sweeps
    tile_count INTEGER NOT NULL,
    notes TEXT
);

-- M15 Stage D -- docs/ARCHITECTURE.md D21. One candidate centre within one
-- sweep. `cell_ref`/`observation_ref` are NULL for the two states that have no
-- CellReport at all (energy_no_match, decode_failed); for the other three they
-- point at rows the *existing* import path created, so no second
-- deduplication mechanism exists.
CREATE TABLE IF NOT EXISTS survey_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sweep_ref INTEGER NOT NULL REFERENCES sweeps(id),
    finding_key TEXT NOT NULL UNIQUE,    -- sweep_id + content hash, idempotent re-import
    survey_schema_version TEXT NOT NULL,
    outcome TEXT NOT NULL,               -- SurveyOutcome, five values
    timestamp_utc TEXT NOT NULL,
    centre_freq_hz REAL NOT NULL,
    technology TEXT,                     -- NULL iff outcome = 'energy_no_match'
    tile_index INTEGER,
    block_low_hz REAL,
    block_high_hz REAL,
    occupied_bandwidth_hz REAL,
    peak_over_floor_db REAL,             -- above the per-tile measured floor, never dBm
    classifier_outcome TEXT,
    surrogate_margin_db REAL,
    runner_up TEXT,
    runner_up_margin_db REAL,
    source TEXT,
    detail TEXT NOT NULL,
    cell_ref INTEGER REFERENCES cells(id),
    observation_ref INTEGER REFERENCES observations(id)
);

CREATE INDEX IF NOT EXISTS idx_findings_sweep ON survey_findings(sweep_ref);
CREATE INDEX IF NOT EXISTS idx_findings_outcome ON survey_findings(outcome);
CREATE INDEX IF NOT EXISTS idx_findings_freq ON survey_findings(centre_freq_hz);
CREATE INDEX IF NOT EXISTS idx_findings_observation ON survey_findings(observation_ref);
"""

_ENB_ID_BITS = 20  # docs/PLUGIN_CONTRACT.md §3: "Macro eNB ID is the 20 MSBs"


@dataclass(frozen=True)
class Location:
    lat: float | None = None
    lon: float | None = None
    label: str | None = None
    source: str | None = None  # "manual" | "gps" | "estimated"


@dataclass(frozen=True)
class ImportResult:
    cell_row_id: int | None  # None when the report is not a cell -- REPORTING.md §2 rule 4
    cell_created: bool
    cell_promoted: bool
    observation_created: bool


@contextmanager
def _write_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """Serialize writers and keep a caller's existing transaction intact."""
    if conn.in_transaction:
        conn.execute("SAVEPOINT cellscan_write")
        try:
            yield
        except BaseException:
            conn.execute("ROLLBACK TO cellscan_write")
            conn.execute("RELEASE cellscan_write")
            raise
        else:
            conn.execute("RELEASE cellscan_write")
        return

    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def _apply_schema(conn: sqlite3.Connection) -> None:
    # executescript() implicitly commits a pending transaction. Run each
    # complete statement within the same transaction as the data migration.
    statement = ""
    for line in _SCHEMA.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            conn.execute(statement)
            statement = ""


def _needs_phantom_cell_migration(conn: sqlite3.Connection) -> bool:
    """True for a pre-M9 database: `observations.cell_ref` is still `NOT
    NULL` and `cells.source_key` still exists -- both artifacts of the
    phantom-cell mechanism REPORTING.md §2 rule 4 replaces. `CREATE TABLE IF
    NOT EXISTS` is a no-op against an existing table, so a database written
    by the old code needs an explicit one-time migration, not just a fresh
    schema string.
    """
    if not _table_exists(conn, "observations"):
        return False
    cols = conn.execute("PRAGMA table_info(observations)").fetchall()
    cell_ref_col = next((c for c in cols if c["name"] == "cell_ref"), None)
    return cell_ref_col is not None and bool(cell_ref_col["notnull"])


def _migrate_phantom_cells(conn: sqlite3.Connection) -> None:
    """Rebuild `cells`/`observations` under the current schema, dropping
    every `key_kind = 'source'` phantom cell row that the old fallback
    minted (docs/REPORTING.md §2 rule 4) and re-pointing its observations at
    `cell_ref = NULL` instead of deleting them.
    """
    logger.info("migrating survey store: dropping phantom source-keyed cells")
    old_cells = _table_exists(conn, "cells_old_phantom_migration")
    old_observations = _table_exists(conn, "observations_old_phantom_migration")
    if not old_cells:
        if old_observations:
            raise sqlite3.DatabaseError("interrupted phantom-cell migration is missing its legacy cells")
        conn.execute("ALTER TABLE cells RENAME TO cells_old_phantom_migration")
    if not old_observations:
        if not _needs_phantom_cell_migration(conn):
            raise sqlite3.DatabaseError("interrupted phantom-cell migration is missing its legacy observations")
        conn.execute("ALTER TABLE observations RENAME TO observations_old_phantom_migration")

    # The old implementation committed its renames and replacement schema
    # before copying the rows. Continue that migration if no one has written
    # unrelated data into the replacement tables.
    for table in ("cells", "observations"):
        if _table_exists(conn, table) and conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
            raise sqlite3.DatabaseError("interrupted phantom-cell migration has populated replacement tables")
    _apply_schema(conn)

    conn.execute(
        """
        INSERT INTO cells (
            id, technology, key_kind, strong_key, weak_key,
            plmn_mcc, plmn_mnc, cell_id, enb_id, cell_sector_id,
            centre_freq_hz, pci, band, bandwidth_hz, arfcn, tac_lac,
            first_seen, last_seen
        )
        SELECT
            id, technology, key_kind, strong_key, weak_key,
            plmn_mcc, plmn_mnc, cell_id, enb_id, cell_sector_id,
            centre_freq_hz, pci, band, bandwidth_hz, arfcn, tac_lac,
            first_seen, last_seen
        FROM cells_old_phantom_migration
        WHERE key_kind != 'source'
        """
    )
    conn.execute(
        """
        INSERT INTO observations (
            id, cell_ref, observation_key, schema_version, technology, timestamp_utc,
            centre_freq_hz, bandwidth_hz, arfcn, band, cell_id, pci,
            plmn_mcc, plmn_mnc, tac_lac, rssi_dbm, rsrp_dbm, rsrq_db, snr_db,
            decoder, source, confidence, extra, lat, lon, location_label, location_source
        )
        SELECT
            o.id,
            CASE WHEN c.id IS NULL OR c.key_kind = 'source' THEN NULL ELSE o.cell_ref END,
            o.observation_key, o.schema_version, o.technology, o.timestamp_utc,
            o.centre_freq_hz, o.bandwidth_hz, o.arfcn, o.band, o.cell_id, o.pci,
            o.plmn_mcc, o.plmn_mnc, o.tac_lac, o.rssi_dbm, o.rsrp_dbm, o.rsrq_db, o.snr_db,
            o.decoder, o.source, o.confidence, o.extra, o.lat, o.lon, o.location_label, o.location_source
        FROM observations_old_phantom_migration o
        LEFT JOIN cells_old_phantom_migration c ON c.id = o.cell_ref
        """
    )
    conn.execute("DROP TABLE observations_old_phantom_migration")
    conn.execute("DROP TABLE cells_old_phantom_migration")


def _initialize_weak_aliases(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO cell_weak_aliases (weak_key, cell_ref)
        SELECT weak_key, id FROM cells WHERE weak_key IS NOT NULL
        """
    )
    # Older releases only stored the first weak key in cells. Recover
    # additional aliases from independently identified observations.
    known = conn.execute(
        """
        SELECT DISTINCT o.technology, o.centre_freq_hz, o.pci, o.cell_ref
        FROM observations o JOIN cells c ON c.id = o.cell_ref
        WHERE o.pci IS NOT NULL AND o.cell_id IS NOT NULL
          AND o.cell_id = c.cell_id AND o.plmn_mcc = c.plmn_mcc AND o.plmn_mnc = c.plmn_mnc
        """
    )
    conn.executemany(
        "INSERT OR IGNORE INTO cell_weak_aliases (weak_key, cell_ref) VALUES (?, ?)",
        ((_make_weak_key(row["technology"], row["centre_freq_hz"], row["pci"]),
          row["cell_ref"]) for row in known),
    )
    for row in conn.execute(
        "SELECT weak_key FROM cell_weak_aliases GROUP BY weak_key HAVING COUNT(*) > 1"
    ).fetchall():
        _detach_ambiguous_observations(conn, row["weak_key"])


def open_store(path: Path) -> sqlite3.Connection:
    """Open the survey store and apply schema changes atomically."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # Keep existing foreign-key declarations targeting the final table names
    # while a legacy parent table is temporarily renamed.
    conn.execute("PRAGMA legacy_alter_table = ON")
    try:
        with _write_transaction(conn):
            recover = _table_exists(conn, "cells_old_phantom_migration") or _table_exists(
                conn, "observations_old_phantom_migration"
            )
            migrate = recover or _needs_phantom_cell_migration(conn)
            initialize_aliases = migrate or not _table_exists(conn, "cell_weak_aliases")
            if migrate:
                _migrate_phantom_cells(conn)
            if initialize_aliases:
                conn.execute("DROP INDEX IF EXISTS idx_cells_weak_key")
            _apply_schema(conn)
            if initialize_aliases:
                _initialize_weak_aliases(conn)
            if migrate and conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise sqlite3.DatabaseError("phantom-cell migration would leave dangling references")
        conn.execute("PRAGMA legacy_alter_table = OFF")
    except BaseException:
        conn.close()
        raise
    return conn


def _split_cell_id(technology: str, cell_id: str) -> tuple[int | None, int | None]:
    """`enb_id`/`cell_sector_id` are an LTE-specific decomposition of the 28-bit
    `cellIdentity` (docs/PLUGIN_CONTRACT.md §3: "Macro eNB ID is the 20 MSBs").
    docs/ROADMAP.md M10: GSM's `cell_id` is `"<LAC>-<CI>"` (contract §3's GSM
    row), a different format with no eNB concept at all -- attempting the LTE
    hex split on it raised `ValueError` the first time a real GSM decode
    reached this function. Every technology but LTE gets `(None, None)` here
    rather than a guess; the `cells` table's own columns stay LTE-shaped
    until a second RAT needs a comparable decomposition of its own.

    **NR is the case where that is not merely conservative but required**
    (M11 Stage E). An NR Cell Identity is 36 bits, not LTE's 28
    (`nr_constants.NR_CELL_IDENTITY_BITS`), and TS 23.003 §19.6 splits it into
    a gNB Identifier of **22 to 32** bits plus a Cell Identifier -- a variable
    boundary whose `gNB-ID-Length` is carried over NGAP and in OAM and is
    **never broadcast on the downlink**. LTE's 20/8 split is fixed by
    TS 36.300 for a macro eNB and can be applied to any decoded
    `cellIdentity`; NR's cannot be applied to any. Splitting an NCI here would
    mean picking one of eleven possible lengths and reporting the result as a
    gNB identity, which is the fabricated default CLAUDE.md rule 8 forbids.
    So NR returns `(None, None)`, and the whole 36-bit value lives in
    `cell_id` -- nine hex digits, `docs/PLUGIN_CONTRACT.md` §3's NR row.
    """
    if technology != "lte":
        return None, None
    value = int(cell_id, 16)
    enb_id = value >> (CELL_IDENTITY_BITS - _ENB_ID_BITS)
    cell_sector_id = value & ((1 << (CELL_IDENTITY_BITS - _ENB_ID_BITS)) - 1)
    return enb_id, cell_sector_id


def _freq_key(centre_freq_hz: float) -> str:
    # Rounded to the nearest Hz -- every capture in this project targets an
    # exact frequency, so this only guards against float-repr drift between
    # two writes of the same nominal value, not real ambiguity.
    return f"{round(centre_freq_hz)}"


def _strong_key(report: CellReport) -> str | None:
    if report.plmn is None or report.cell_id is None:
        return None
    return f"{report.technology}|{report.plmn.mcc}-{report.plmn.mnc}|{report.cell_id}"


def _weak_key(report: CellReport) -> str | None:
    if report.pci is None:
        return None
    return _make_weak_key(report.technology, report.centre_freq_hz, report.pci)


def _make_weak_key(technology: str, centre_freq_hz: float, pci: int) -> str:
    return f"{technology}|{_freq_key(centre_freq_hz)}|{pci}"


def _observation_key(report: CellReport, location: Location) -> str:
    payload = {
        "report": report.to_dict(),
        "location": {
            "lat": location.lat,
            "lon": location.lon,
            "label": location.label,
            "source": location.source,
        },
    }
    canonical = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _find_strong_cell(conn: sqlite3.Connection, strong_key: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM cells WHERE strong_key = ?", (strong_key,)).fetchone()


def _insert_cell(
    conn: sqlite3.Connection,
    report: CellReport,
    *,
    key_kind: str,
    strong_key: str | None,
    weak_key: str | None,
) -> int:
    enb_id = cell_sector_id = None
    if report.cell_id is not None:
        enb_id, cell_sector_id = _split_cell_id(report.technology, report.cell_id)

    cur = conn.execute(
        """
        INSERT INTO cells (
            technology, key_kind, strong_key, weak_key,
            plmn_mcc, plmn_mnc, cell_id, enb_id, cell_sector_id,
            centre_freq_hz, pci, band, bandwidth_hz, arfcn, tac_lac,
            first_seen, last_seen
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            report.technology, key_kind, strong_key, weak_key,
            report.plmn.mcc if report.plmn else None,
            report.plmn.mnc if report.plmn else None,
            report.cell_id, enb_id, cell_sector_id,
            report.centre_freq_hz, report.pci, report.band, report.bandwidth_hz,
            report.arfcn, report.tac_lac,
            report.timestamp_utc, report.timestamp_utc,
        ),
    )
    return cur.lastrowid


_SUBSECOND = re.compile(r"[T ]\d{2}:?\d{2}:?\d{2}[.,](\d+)")


def _sighting_order(timestamp: str) -> tuple[int, datetime | str, str]:
    """Compare ISO timestamps in UTC and keep legacy opaque strings sortable."""
    try:
        parsed = datetime.fromisoformat(timestamp)
        utc = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return 1, timestamp, ""
    fraction = _SUBSECOND.search(timestamp)
    # datetime truncates beyond microseconds. Keep the rest as a tiebreaker
    # so an imported timestamp can retain its original precision.
    tail = fraction[1][6:].rstrip("0") if fraction else ""
    return 0, utc, tail


def _sighting_span(row: sqlite3.Row, timestamp: str) -> tuple[str, str]:
    return (
        min(row["first_seen"], timestamp, key=_sighting_order),
        max(row["last_seen"], timestamp, key=_sighting_order),
    )


def _promote_cell(conn: sqlite3.Connection, row: sqlite3.Row, report: CellReport, strong_key: str) -> None:
    # promotion only happens when cell_id is not None
    enb_id, cell_sector_id = _split_cell_id(report.technology, report.cell_id)
    conn.execute(
        """
        UPDATE cells SET
            key_kind = 'cell_id', strong_key = ?,
            plmn_mcc = ?, plmn_mnc = ?, cell_id = ?, enb_id = ?, cell_sector_id = ?,
            band = COALESCE(?, band), bandwidth_hz = COALESCE(?, bandwidth_hz),
            arfcn = COALESCE(?, arfcn), tac_lac = COALESCE(?, tac_lac),
            first_seen = ?, last_seen = ?
        WHERE id = ?
        """,
        (
            strong_key,
            report.plmn.mcc, report.plmn.mnc, report.cell_id, enb_id, cell_sector_id,
            report.band, report.bandwidth_hz, report.arfcn, report.tac_lac,
            *_sighting_span(row, report.timestamp_utc), row["id"],
        ),
    )


def _touch_cell(conn: sqlite3.Connection, row: sqlite3.Row, report: CellReport) -> None:
    conn.execute(
        """
        UPDATE cells SET
            band = COALESCE(?, band), bandwidth_hz = COALESCE(?, bandwidth_hz),
            arfcn = COALESCE(?, arfcn), tac_lac = COALESCE(?, tac_lac),
            first_seen = ?, last_seen = ?
        WHERE id = ?
        """,
        (report.band, report.bandwidth_hz, report.arfcn, report.tac_lac,
         *_sighting_span(row, report.timestamp_utc), row["id"]),
    )


def _weak_matches(conn: sqlite3.Connection, weak_key: str) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.* FROM cell_weak_aliases a JOIN cells c ON c.id = a.cell_ref
        WHERE a.weak_key = ? LIMIT 2
        """,
        (weak_key,),
    ).fetchall()


def _detach_ambiguous_observations(conn: sqlite3.Connection, weak_key: str) -> None:
    technology, rounded_hz, pci = weak_key.split("|")
    centre = int(rounded_hz)
    observations = conn.execute(
        """
        SELECT id, centre_freq_hz, cell_ref FROM observations
        WHERE technology = ? AND pci = ? AND centre_freq_hz BETWEEN ? AND ?
          AND cell_ref IS NOT NULL
          AND (cell_id IS NULL OR plmn_mcc IS NULL OR plmn_mnc IS NULL)
        """,
        (technology, int(pci), centre - 0.5, centre + 0.5),
    ).fetchall()
    ambiguous = [row for row in observations if round(row["centre_freq_hz"]) == centre]
    refs = [(row["id"],) for row in ambiguous]
    conn.executemany("UPDATE survey_findings SET cell_ref = NULL WHERE observation_ref = ?", refs)
    conn.executemany("UPDATE observations SET cell_ref = NULL WHERE id = ?", refs)
    for cell_ref in {row["cell_ref"] for row in ambiguous}:
        timestamps = conn.execute(
            "SELECT timestamp_utc FROM observations WHERE cell_ref = ?", (cell_ref,)
        )
        span = next(timestamps, None)
        if span is None:
            continue
        first = last = span["timestamp_utc"]
        for row in timestamps:
            timestamp = row["timestamp_utc"]
            first = min(first, timestamp, key=_sighting_order)
            last = max(last, timestamp, key=_sighting_order)
        conn.execute(
            "UPDATE cells SET first_seen = ?, last_seen = ? WHERE id = ?",
            (first, last, cell_ref),
        )



def _link_alias(conn: sqlite3.Connection, weak_key: str, cell_ref: int) -> bool:
    inserted = conn.execute(
        "INSERT OR IGNORE INTO cell_weak_aliases (weak_key, cell_ref) VALUES (?, ?)",
        (weak_key, cell_ref),
    )
    if inserted.rowcount and len(_weak_matches(conn, weak_key)) > 1:
        _detach_ambiguous_observations(conn, weak_key)
        return True
    return False


def _merge_weak_placeholder(conn: sqlite3.Connection, weak: sqlite3.Row, strong: sqlite3.Row) -> None:
    conn.execute("UPDATE observations SET cell_ref = ? WHERE cell_ref = ?", (strong["id"], weak["id"]))
    conn.execute("UPDATE survey_findings SET cell_ref = ? WHERE cell_ref = ?", (strong["id"], weak["id"]))
    conn.execute(
        "UPDATE cells SET first_seen = ?, last_seen = ? WHERE id = ?",
        (min(strong["first_seen"], weak["first_seen"], key=_sighting_order),
         max(strong["last_seen"], weak["last_seen"], key=_sighting_order), strong["id"]),
    )
    conn.execute("DELETE FROM cell_weak_aliases WHERE cell_ref = ?", (weak["id"],))
    conn.execute("DELETE FROM cells WHERE id = ?", (weak["id"],))


def _resolve_cell(conn: sqlite3.Connection, report: CellReport) -> tuple[int | None, bool, bool]:
    """Resolve a strong identity first, or an unambiguous frequency/PCI alias."""
    strong_key = _strong_key(report)
    weak_key = _weak_key(report)
    matches = _weak_matches(conn, weak_key) if weak_key is not None else []
    match = matches[0] if len(matches) == 1 else None

    if strong_key is not None:
        row = _find_strong_cell(conn, strong_key)
        if row is not None:
            cell_ref = row["id"]
            merged = match is not None and match["strong_key"] is None
            if merged:
                _merge_weak_placeholder(conn, match, row)
            detached = weak_key is not None and _link_alias(conn, weak_key, cell_ref)
            if merged or detached:
                row = conn.execute("SELECT * FROM cells WHERE id = ?", (cell_ref,)).fetchone()
            _touch_cell(conn, row, report)
            return cell_ref, False, False

        if match is not None and match["strong_key"] is None:
            _promote_cell(conn, match, report, strong_key)
            return match["id"], False, True

        cell_ref = _insert_cell(conn, report, key_kind="cell_id", strong_key=strong_key, weak_key=weak_key)
        if weak_key is not None:
            _link_alias(conn, weak_key, cell_ref)
        return cell_ref, True, False

    if match is not None:
        _touch_cell(conn, match, report)
        return match["id"], False, False
    if weak_key is None or matches:
        return None, False, False

    cell_ref = _insert_cell(conn, report, key_kind="freq_pci", strong_key=None, weak_key=weak_key)
    _link_alias(conn, weak_key, cell_ref)
    return cell_ref, True, False


def import_report(
    conn: sqlite3.Connection, report: CellReport, location: Location | None = None
) -> ImportResult:
    """Atomically store a report and its cell, deduplicated by report and location."""
    with _write_transaction(conn):
        result, _ = _import_report_row(conn, report, location)
    return result


def _import_report_row(
    conn: sqlite3.Connection, report: CellReport, location: Location | None
) -> tuple[ImportResult, int]:
    location = location or Location()
    observation_key = _observation_key(report, location)
    existing = conn.execute(
        "SELECT id, cell_ref FROM observations WHERE observation_key = ?", (observation_key,)
    ).fetchone()
    if existing is not None:
        return ImportResult(existing["cell_ref"], False, False, False), existing["id"]

    cell_row_id, cell_created, cell_promoted = _resolve_cell(conn, report)
    observation = conn.execute(
        """
        INSERT INTO observations (
            cell_ref, observation_key, schema_version, technology, timestamp_utc,
            centre_freq_hz, bandwidth_hz, arfcn, band, cell_id, pci,
            plmn_mcc, plmn_mnc, tac_lac, rssi_dbm, rsrp_dbm, rsrq_db, snr_db,
            decoder, source, confidence, extra, lat, lon, location_label, location_source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            cell_row_id, observation_key, report.schema_version, report.technology,
            report.timestamp_utc, report.centre_freq_hz, report.bandwidth_hz,
            report.arfcn, report.band, report.cell_id, report.pci,
            report.plmn.mcc if report.plmn else None,
            report.plmn.mnc if report.plmn else None,
            report.tac_lac, report.rssi_dbm, report.rsrp_dbm, report.rsrq_db, report.snr_db,
            report.decoder, report.source, report.confidence, json.dumps(report.extra),
            location.lat, location.lon, location.label, location.source,
        ),
    )
    return ImportResult(cell_row_id, cell_created, cell_promoted, True), observation.lastrowid


def import_jsonl(conn: sqlite3.Connection, path: Path, location: Location | None = None) -> list[ImportResult]:
    """Import the JSONL file in one transaction, with no partial imports on error."""
    results = []
    with path.open("r", encoding="utf-8") as f, _write_transaction(conn):
        for line in f:
            if line.strip():
                report = CellReport.from_dict(json.loads(line))
                result, _ = _import_report_row(conn, report, location)
                results.append(result)
    return results


# ---------------------------------------------------------------------------
# M15 Stage D -- sweeps and survey findings
# ---------------------------------------------------------------------------
#
# docs/ARCHITECTURE.md D21 and D22, docs/REPORTING.md §8, docs/SURVEY.md §5.
#
# Nothing below invents a deduplication mechanism. Cells are still resolved by
# `_resolve_cell()` and docs/REPORTING.md §2's key ladder, unchanged; a
# finding's own identity is a per-sweep content hash, which deduplicates
# *findings within one sweep* and deliberately does not collapse the same
# frequency seen in two different sweeps -- that comparison is the reason
# sweeps exist as rows.


@dataclass(frozen=True)
class FindingImportResult:
    finding_row_id: int
    finding_created: bool
    cell_row_id: int | None
    observation_row_id: int | None
    cell_created: bool
    cell_promoted: bool


def start_sweep(conn: sqlite3.Connection, sweep: Sweep) -> int:
    """Insert (or return the existing) sweep row for `sweep.sweep_id`.

    Idempotent on `sweep_id` so that a resumed sweep -- ROADMAP.md M15 Stage E
    task 5's "resume from a stored sweep's PSDs" -- attaches its findings to
    the run they belong to rather than minting a second run.
    """
    existing = conn.execute(
        "SELECT id FROM sweeps WHERE sweep_id = ?", (sweep.sweep_id,)
    ).fetchone()
    if existing is not None:
        return existing["id"]
    cur = conn.execute(
        """
        INSERT INTO sweeps (
            sweep_id, started_utc, finished_utc, lat, lon,
            location_label, location_source,
            tile_plan, tile_plan_fingerprint, tile_count, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sweep.sweep_id, sweep.started_utc, sweep.finished_utc,
            sweep.lat, sweep.lon, sweep.location_label, sweep.location_source,
            json.dumps(sweep.tile_plan), sweep.tile_plan_fingerprint,
            len(sweep.tile_plan), sweep.notes,
        ),
    )
    conn.commit()
    return cur.lastrowid


def finish_sweep(conn: sqlite3.Connection, sweep_id: str, finished_utc: str) -> None:
    conn.execute(
        "UPDATE sweeps SET finished_utc = ? WHERE sweep_id = ?", (finished_utc, sweep_id)
    )
    conn.commit()


def update_sweep_location(
    conn: sqlite3.Connection,
    sweep_id: str,
    lat: float,
    lon: float,
    location_label: str | None,
    location_source: str = "manual",
) -> bool:
    """Retroactively set/correct a sweep's location (GUI: the operator was not
    prompted for GPS when the sweep launched, or the recorded value was
    wrong). Returns False for an unknown `sweep_id`, never a guess or a
    silent no-op (CLAUDE.md rule 8) -- the caller is expected to surface that
    as a 404.
    """
    cur = conn.execute(
        """
        UPDATE sweeps SET lat = ?, lon = ?, location_label = ?, location_source = ?
        WHERE sweep_id = ?
        """,
        (lat, lon, location_label, location_source, sweep_id),
    )
    conn.commit()
    return cur.rowcount > 0


def get_sweep(conn: sqlite3.Connection, sweep_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM sweeps WHERE sweep_id = ?", (sweep_id,)).fetchone()


def list_sweeps(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM sweeps ORDER BY started_utc, id"))


def _finding_key(sweep_id: str, finding: SurveyFinding, report: CellReport | None) -> str:
    payload = {
        "sweep_id": sweep_id,
        "finding": finding.to_dict(),
        "report": report.to_dict() if report is not None else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _import_finding_row(
    conn: sqlite3.Connection,
    sweep_id: str,
    finding: SurveyFinding,
    report: CellReport | None,
    location: Location | None,
) -> FindingImportResult:
    """Shared per-row logic behind `import_finding()` and
    `import_findings_batch()`: validates, resolves/creates the cell and
    observation rows, and inserts the finding row if it is not already
    present (idempotent on `finding_key`, unchanged). Does **not** commit --
    callers control the transaction boundary, so a single-row caller can
    commit immediately and a batch caller can commit once per batch.
    """
    if finding.outcome.has_cell_report and report is None:
        raise ValueError(f"outcome {finding.outcome.value!r} requires a CellReport")
    if finding.outcome.is_survey_only and report is not None:
        raise ValueError(
            f"outcome {finding.outcome.value!r} has no CellReport by construction; "
            "a decode that produced a report is decoded/partial/unverified"
        )
    if report is not None:
        expected = outcome_for_confidence(report.confidence)
        if expected is not finding.outcome:
            raise ValueError(
                f"finding outcome {finding.outcome.value!r} disagrees with "
                f"CellReport.confidence {report.confidence!r}"
            )

    sweep_row = get_sweep(conn, sweep_id)
    if sweep_row is None:
        raise ValueError(f"no sweep {sweep_id!r} in the store; call start_sweep() first")

    key = _finding_key(sweep_id, finding, report)
    existing = conn.execute(
        "SELECT id, cell_ref, observation_ref FROM survey_findings WHERE finding_key = ?", (key,)
    ).fetchone()
    if existing is not None:
        return FindingImportResult(
            existing["id"], False, existing["cell_ref"], existing["observation_ref"], False, False
        )

    cell_row_id = observation_row_id = None
    cell_created = cell_promoted = False
    if report is not None:
        result, observation_row_id = _import_report_row(conn, report, location)
        cell_row_id = result.cell_row_id
        cell_created = result.cell_created
        cell_promoted = result.cell_promoted

    cur = conn.execute(
        """
        INSERT INTO survey_findings (
            sweep_ref, finding_key, survey_schema_version, outcome, timestamp_utc,
            centre_freq_hz, technology, tile_index,
            block_low_hz, block_high_hz, occupied_bandwidth_hz, peak_over_floor_db,
            classifier_outcome, surrogate_margin_db, runner_up, runner_up_margin_db,
            source, detail, cell_ref, observation_ref
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sweep_row["id"], key, finding.survey_schema_version, finding.outcome.value,
            finding.timestamp_utc, finding.centre_freq_hz, finding.technology,
            finding.tile_index, finding.block_low_hz, finding.block_high_hz,
            finding.occupied_bandwidth_hz, finding.peak_over_floor_db,
            finding.classifier_outcome, finding.surrogate_margin_db,
            finding.runner_up, finding.runner_up_margin_db,
            finding.source, json.dumps(finding.detail),
            cell_row_id, observation_row_id,
        ),
    )
    return FindingImportResult(
        cur.lastrowid, True, cell_row_id, observation_row_id, cell_created, cell_promoted
    )


def import_finding(
    conn: sqlite3.Connection,
    sweep_id: str,
    finding: SurveyFinding,
    report: CellReport | None = None,
    location: Location | None = None,
) -> FindingImportResult:
    """Store one survey finding, optionally alongside the `CellReport` it produced.

    Fan-out (ROADMAP.md M15 Stage D, docs/WCDMA_DECODER.md §6 item 1): one tile
    yields many candidates and hence many findings; one candidate yields many
    cells and hence **many findings sharing one candidate centre**, one per
    `CellReport`, exactly as `PLUGIN_CONTRACT.md` §2 rule 5 already requires
    one report per detected cell per capture. Call this once per report.

    Rules enforced here:

    * A finding whose outcome has a `CellReport` **must** be given one, and one
      whose outcome does not **must not** be -- otherwise `outcome` and the
      stored rows could disagree.
    * The report's own `confidence` must match the finding's outcome.
    * The cell/observation rows come from `import_report()` unchanged, so
      docs/REPORTING.md §2's key ladder and §2 rule 4's phantom-cell rule apply
      identically to a survey and to a single-frequency CLI run.

    Commits immediately after the row (unchanged behaviour) -- this is the
    real-time, one-commit-per-finding path the operator relies on for live
    logging of hardware-triggered findings (classified rows that captured or
    decoded). For the high-volume, pure-bookkeeping `energy_no_match` rows a
    survey produces, prefer `import_findings_batch()` instead, which groups
    many rows under one transaction.
    """
    with _write_transaction(conn):
        return _import_finding_row(conn, sweep_id, finding, report, location)


def import_findings_batch(
    conn: sqlite3.Connection,
    sweep_id: str,
    findings_and_reports: list[tuple[SurveyFinding, CellReport | None]],
    location: Location | None = None,
    batch_size: int = 200,
) -> list[FindingImportResult]:
    """Import findings in bounded transactions.

    Per-row idempotency (`finding_key`, and `_resolve_cell`/`import_report`'s
    own dedup) is unchanged -- calling this twice with the same findings
    creates zero duplicate rows the second time, identical to calling
    `import_finding()` twice. The only behavioural difference from a loop of
    `import_finding()` calls is the transaction boundary: rows are grouped
    into batches of `batch_size`, each wrapped in an explicit
    `BEGIN`/`COMMIT`, so a crash partway through only rolls back the batch
    that was in flight -- every batch committed before it, and any row
    written on the separate per-row `import_finding()` path (the
    hardware-triggered findings this function is not used for), survive.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    results: list[FindingImportResult] = []
    for start in range(0, len(findings_and_reports), batch_size):
        chunk = findings_and_reports[start:start + batch_size]
        with _write_transaction(conn):
            for finding, report in chunk:
                results.append(_import_finding_row(conn, sweep_id, finding, report, location))
    return results


def findings_for_sweep(
    conn: sqlite3.Connection, sweep_id: str, outcome: SurveyOutcome | str | None = None
) -> list[sqlite3.Row]:
    """Every finding of one sweep, optionally filtered to one outcome."""
    sql = (
        "SELECT f.* FROM survey_findings f JOIN sweeps s ON s.id = f.sweep_ref "
        "WHERE s.sweep_id = ?"
    )
    params: list = [sweep_id]
    if outcome is not None:
        sql += " AND f.outcome = ?"
        params.append(outcome.value if isinstance(outcome, SurveyOutcome) else outcome)
    sql += " ORDER BY f.centre_freq_hz, f.id"
    return list(conn.execute(sql, params))


def outcome_counts(conn: sqlite3.Connection, sweep_id: str | None = None) -> dict[str, int]:
    """Counts per outcome, over one sweep or the whole store. All five states
    appear, zeroed where absent, so a reader cannot mistake "none of these"
    for "this state is not represented"."""
    if sweep_id is None:
        rows = conn.execute("SELECT outcome, COUNT(*) n FROM survey_findings GROUP BY outcome")
    else:
        rows = conn.execute(
            "SELECT f.outcome, COUNT(*) n FROM survey_findings f "
            "JOIN sweeps s ON s.id = f.sweep_ref WHERE s.sweep_id = ? GROUP BY f.outcome",
            (sweep_id,),
        )
    counts = {o.value: 0 for o in SurveyOutcome}
    for row in rows:
        counts[row["outcome"]] = row["n"]
    return counts


def compare_sweeps(conn: sqlite3.Connection, sweep_a: str, sweep_b: str) -> dict:
    """What changed between two sweeps, keyed by (centre_freq_hz, technology).

    Reports whether the two ran the same tile plan; a False there means the
    frequency-by-frequency comparison below is over different coverage and any
    "gone" entry may simply not have been looked at.

    Each carrier is compared by its complete set of outcomes and their
    multiplicities. In a changed entry, a single finding keeps its outcome
    string; multiple findings are represented by a sorted tuple of outcomes.
    """
    rows_a = get_sweep(conn, sweep_a)
    rows_b = get_sweep(conn, sweep_b)
    if rows_a is None or rows_b is None:
        missing = sweep_a if rows_a is None else sweep_b
        raise ValueError(f"no sweep {missing!r} in the store")

    def keyed(sweep_ref: int) -> dict[tuple[int, str | None], str | tuple[str, ...]]:
        groups: dict[tuple[int, str | None], list[str]] = {}
        rows = conn.execute(
            "SELECT centre_freq_hz, technology, outcome FROM survey_findings WHERE sweep_ref = ?",
            (sweep_ref,),
        )
        for frequency, technology, outcome in rows:
            groups.setdefault((round(frequency), technology), []).append(outcome)
        return {
            key: outcomes[0] if len(outcomes) == 1 else tuple(sorted(outcomes))
            for key, outcomes in groups.items()
        }

    a, b = keyed(rows_a["id"]), keyed(rows_b["id"])
    # `technology` is None for energy_no_match, so keys cannot be compared
    # directly -- sort on a total order that treats None as the empty string.
    def order(key: tuple[int, str | None]) -> tuple[int, str]:
        return (key[0], key[1] or "")

    return {
        "same_tile_plan": rows_a["tile_plan_fingerprint"] == rows_b["tile_plan_fingerprint"],
        "only_in_a": sorted((k for k in a if k not in b), key=order),
        "only_in_b": sorted((k for k in b if k not in a), key=order),
        "changed": sorted(
            ((k, a[k], b[k]) for k in a.keys() & b.keys() if a[k] != b[k]),
            key=lambda t: order(t[0]),
        ),
        "unchanged": sorted((k for k in a.keys() & b.keys() if a[k] == b[k]), key=order),
    }
