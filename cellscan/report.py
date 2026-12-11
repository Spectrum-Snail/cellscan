# SPDX-License-Identifier: AGPL-3.0-or-later
"""Survey report renderer -- docs/REPORTING.md §7.

A rendered view over the store (`cellscan/store.py`), not a new source of
truth: every field printed here already lives in `cells` or `observations`.
Operator names are resolved here, at render time, never written back
(docs/REPORTING.md §3 rule 1).

Grouping: operator, then eNB (`enb_id`), then cell. Decoded cells are always
listed in a section separate from partial/unverified ones -- REPORTING.md §7:
"[a partial row] must never be rendered alongside a decoded row as though the
two were equally trustworthy."

Corroboration (docs/REPORTING.md §2b): a cell first seen as `partial` is
*provisional* -- a MIB passed CRC but SIB1 never decoded, so nothing
corroborates the detection -- until it has been observed in a second,
independent capture (a distinct `source`). Provisional cells get their own
section and are never promoted to the PARTIAL listing on a single sighting.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from cellscan.model.operators import OperatorTable, render_operator_name
from cellscan.model.survey_finding import SurveyOutcome

# Precedence for a cell's overall status: the strongest confidence any of its
# observations ever reached. "decoded" is sticky -- once a cell's SIB1 has
# been read, a later marginal capture that only re-confirms PCI doesn't
# demote it back to "partial" in the report.
_CONFIDENCE_RANK = {"decoded": 2, "partial": 1, "unverified": 0}


@dataclass(frozen=True)
class CellRow:
    id: int
    technology: str
    key_kind: str
    plmn_mcc: str | None
    plmn_mnc: str | None
    cell_id: str | None
    enb_id: int | None
    cell_sector_id: int | None
    centre_freq_hz: float | None
    pci: int | None
    band: int | None
    bandwidth_hz: float | None
    tac_lac: int | None
    first_seen: str
    last_seen: str
    observation_count: int
    best_confidence: str
    independent_source_count: int
    file_observation_count: int = 0

    @property
    def corroborated(self) -> bool:
        """docs/REPORTING.md §2b: seen in a second, independent capture."""
        return self.independent_source_count >= 2


def _fetch_cell_rows(conn: sqlite3.Connection) -> list[CellRow]:
    rows = conn.execute(
        """
        SELECT c.*, COUNT(o.id) AS observation_count,
               GROUP_CONCAT(o.confidence) AS confidences,
               COUNT(DISTINCT o.source) AS independent_source_count,
               SUM(CASE WHEN o.source LIKE 'file:%' THEN 1 ELSE 0 END) AS file_observation_count
        FROM cells c
        LEFT JOIN observations o ON o.cell_ref = c.id
        GROUP BY c.id
        ORDER BY c.plmn_mcc, c.plmn_mnc, c.enb_id, c.cell_id, c.centre_freq_hz, c.pci
        """
    ).fetchall()

    out = []
    for row in rows:
        confidences = (row["confidences"] or "").split(",") if row["confidences"] else []
        best = max(confidences, key=lambda c: _CONFIDENCE_RANK.get(c, -1), default="unverified")
        out.append(
            CellRow(
                id=row["id"], technology=row["technology"], key_kind=row["key_kind"],
                plmn_mcc=row["plmn_mcc"], plmn_mnc=row["plmn_mnc"], cell_id=row["cell_id"],
                enb_id=row["enb_id"], cell_sector_id=row["cell_sector_id"],
                centre_freq_hz=row["centre_freq_hz"], pci=row["pci"], band=row["band"],
                bandwidth_hz=row["bandwidth_hz"], tac_lac=row["tac_lac"],
                first_seen=row["first_seen"], last_seen=row["last_seen"],
                observation_count=row["observation_count"], best_confidence=best,
                independent_source_count=row["independent_source_count"],
                file_observation_count=row["file_observation_count"],
            )
        )
    return out


def _operator_label(row: CellRow, operators: OperatorTable) -> str:
    if row.plmn_mcc is None:
        return "Unidentified (no PLMN decoded)"
    name, verified = render_operator_name(row.plmn_mcc, row.plmn_mnc, operators)
    tag = "" if verified else " [unverified name]"
    return f"{name}{tag}"


def _enb_label(row: CellRow) -> str:
    """eNB grouping label. `enb_id` is an LTE-specific decomposition of the
    28-bit `cellIdentity` (docs/PLUGIN_CONTRACT.md §3) -- always null for GSM
    and WCDMA, which have no eNB concept at all (docs/store.py::_split_cell_id).
    "eNB unknown" is kept for LTE, where a missing `enb_id` means the strong
    key has not resolved yet, not that the concept doesn't apply; other
    technologies get a label that says so instead of implying a missing LTE
    eNB (the cosmetic gap M10 left, docs/WCDMA_DECODER.md M12 Stage C2 task 4).
    """
    if row.enb_id is not None:
        return f"eNB 0x{row.enb_id:05X}"
    if row.technology == "lte":
        return "eNB unknown"
    return f"{row.technology.upper()} (no eNB concept)"


def _cell_line(row: CellRow) -> str:
    freq_mhz = f"{row.centre_freq_hz / 1e6:.2f} MHz" if row.centre_freq_hz else "freq unknown"
    band = f"B{row.band}" if row.band is not None else "band ?"
    bw = f"{row.bandwidth_hz / 1e6:.1f} MHz" if row.bandwidth_hz else "bw ?"
    # docs/WCDMA_DECODER.md §6: `pci` holds a primary scrambling code for
    # WCDMA, not a physical-layer cell identity -- label it accordingly so
    # it is never misread as an LTE-style PCI (docs/PLUGIN_CONTRACT.md §3).
    pci_label = "PSC" if row.technology == "wcdma" else "PCI"
    pci = f"{pci_label} {row.pci}" if row.pci is not None else f"{pci_label} ?"
    cell_id = row.cell_id or f"({row.key_kind} key, no cell_id)"
    tac = f"TAC {row.tac_lac}" if row.tac_lac is not None else ""
    recording_marker = (
        f"  [{row.file_observation_count} of {row.observation_count} obs from a recording: "
        "rate operator-asserted, drops not measured by cellscan]"
        if row.file_observation_count > 0 else ""
    )
    return (
        f"      {cell_id:>14}  {freq_mhz:>12}  {band:<5}  {bw:>9}  {pci:<9}  {tac:<9}  "
        f"confidence={row.best_confidence:<10} obs={row.observation_count}  "
        f"first={row.first_seen}  last={row.last_seen}{recording_marker}"
    )


def _render_section(title: str, rows: list[CellRow], operators: OperatorTable) -> list[str]:
    if not rows:
        return []
    lines = [f"=== {title} ===", ""]

    by_operator: dict[str, list[CellRow]] = {}
    for row in rows:
        by_operator.setdefault(_operator_label(row, operators), []).append(row)

    for operator_label in sorted(by_operator):
        lines.append(f"{operator_label}")
        by_enb: dict[str, list[CellRow]] = {}
        for row in by_operator[operator_label]:
            by_enb.setdefault(_enb_label(row), []).append(row)
        for enb_label in sorted(by_enb):
            lines.append(f"  {enb_label}")
            for row in by_enb[enb_label]:
                lines.append(_cell_line(row))
        lines.append("")
    return lines


@dataclass(frozen=True)
class FindingRow:
    """One `survey_findings` row that has **no** `CellReport` behind it --
    `energy_no_match` or `decode_failed` (docs/REPORTING.md §8.1). These are
    the M15 Stage F "undecoded findings": M15 design decision 5's whole point
    was that a survey candidate that never became a cell is still a finding,
    not a blank, and REPORTING.md §8.4 requires them rendered as prominently
    as a decoded cell -- not folded into a footnote.
    """

    id: int
    sweep_id: str
    outcome: str
    timestamp_utc: str
    centre_freq_hz: float | None
    technology: str | None
    occupied_bandwidth_hz: float | None
    peak_over_floor_db: float | None
    classifier_outcome: str | None
    surrogate_margin_db: float | None
    runner_up: str | None
    runner_up_margin_db: float | None
    source: str | None


def _fetch_undecoded_findings(
    conn: sqlite3.Connection, sweep_id: str | None = None
) -> list[FindingRow]:
    """`energy_no_match` and `decode_failed` rows -- `has_cell_report` is
    False for both, so there is no `cells`/`observations` row to join against
    (docs/REPORTING.md §8.2); everything renderable lives on the finding
    itself.
    """
    sql = (
        "SELECT f.*, s.sweep_id AS sweep_id FROM survey_findings f "
        "JOIN sweeps s ON s.id = f.sweep_ref "
        "WHERE f.outcome IN (?, ?)"
    )
    params: list = [SurveyOutcome.ENERGY_NO_MATCH.value, SurveyOutcome.DECODE_FAILED.value]
    if sweep_id is not None:
        sql += " AND s.sweep_id = ?"
        params.append(sweep_id)
    sql += " ORDER BY f.technology, f.centre_freq_hz, f.id"
    rows = conn.execute(sql, params)
    return [
        FindingRow(
            id=row["id"], sweep_id=row["sweep_id"], outcome=row["outcome"],
            timestamp_utc=row["timestamp_utc"], centre_freq_hz=row["centre_freq_hz"],
            technology=row["technology"], occupied_bandwidth_hz=row["occupied_bandwidth_hz"],
            peak_over_floor_db=row["peak_over_floor_db"],
            classifier_outcome=row["classifier_outcome"],
            surrogate_margin_db=row["surrogate_margin_db"], runner_up=row["runner_up"],
            runner_up_margin_db=row["runner_up_margin_db"], source=row["source"],
        )
        for row in rows
    ]


def _finding_line(row: FindingRow) -> str:
    freq_mhz = f"{row.centre_freq_hz / 1e6:.3f} MHz" if row.centre_freq_hz else "freq unknown"
    bw = f"{row.occupied_bandwidth_hz / 1e6:.3f} MHz" if row.occupied_bandwidth_hz else "bw ?"
    peak = f"{row.peak_over_floor_db:.2f} dB over floor" if row.peak_over_floor_db is not None else "level ?"
    if row.outcome == SurveyOutcome.DECODE_FAILED.value:
        tech = row.technology or "technology ?"
        margin = (
            f"surrogate margin {row.surrogate_margin_db:.2f} dB"
            if row.surrogate_margin_db is not None else "surrogate margin ?"
        )
        runner_up = (
            f", runner-up {row.runner_up} @ {row.runner_up_margin_db:.2f} dB"
            if row.runner_up is not None and row.runner_up_margin_db is not None else ""
        )
        return (
            f"      {freq_mhz:>14}  technology matched: {tech:<8}  decode FAILED  "
            f"{bw:>12}  {peak:<20}  {margin}{runner_up}  sweep={row.sweep_id}  time={row.timestamp_utc}"
        )
    return (
        f"      {freq_mhz:>14}  energy present, no technology matched  "
        f"{bw:>12}  {peak:<20}  sweep={row.sweep_id}  time={row.timestamp_utc}"
    )


def _render_findings_section(title: str, rows: list[FindingRow]) -> list[str]:
    if not rows:
        return []
    lines = [f"=== {title} ===", ""]
    by_tech: dict[str, list[FindingRow]] = {}
    for row in rows:
        by_tech.setdefault(row.technology or "(unclassified)", []).append(row)
    for tech in sorted(by_tech):
        lines.append(f"{tech}")
        for row in sorted(by_tech[tech], key=lambda r: (r.centre_freq_hz or 0)):
            lines.append(_finding_line(row))
        lines.append("")
    return lines


@dataclass(frozen=True)
class CoverageStats:

    sweep_id: str | None
    tile_count: int
    rejected_tile_count: int
    rejected_tiles: tuple[dict[str, Any], ...]
    bands_swept: tuple[str, ...]
    bands_with_gaps: tuple[str, ...]
    """Bands where `band_plan.tile_coverage_gaps()` found spectrum in scope
    but not covered by any tile passband -- M11 Stage A's n78 precedent: a
    band like this is reported as PARTIAL COVERAGE, never silently absent."""
    measured_false_alarm_rate_per_bin: float | None
    false_alarm_operating_margin_db: float
    stage_c_coverage_loss: tuple[dict[str, Any], ...] | None = None
    """M26: Stage C block captures that yielded no classifiable IQ (rejected,
    errored, or unplannable), from `cellscan.survey.coverage_loss`. `None`
    means "not known for this report" (no Stage C manifest was found) and
    prints nothing; an empty tuple means "known, none lost"."""


def render_coverage_statement(coverage: CoverageStats) -> list[str]:
    lines = ["=== COVERAGE ===", ""]
    if coverage.sweep_id:
        lines.append(f"sweep: {coverage.sweep_id}")
    lines.append(f"tiles captured: {coverage.tile_count}")
    lines.append(
        f"tiles rejected by the quality gate: {coverage.rejected_tile_count}"
    )
    for rej in coverage.rejected_tiles:
        lines.append(
            f"    tile {rej.get('tile_index')}  {rej.get('centre_hz', 0) / 1e6:.3f} MHz  "
            f"gain {rej.get('gain_db')} dB  reason: {rej.get('reason')}"
        )
    lines.append("")
    loss = coverage.stage_c_coverage_loss
    if loss is not None:
        if loss:
            lines.append(
                f"Stage C coverage: INCOMPLETE -- {len(loss)} classification "
                "span(s) lost; no candidate inside them could be classified, so "
                "their absence from this report is not evidence of no signal:"
            )
            for entry in loss:
                low, high = entry.get("block_low_hz"), entry.get("block_high_hz")
                span = (
                    f"{low / 1e6:.3f}-{high / 1e6:.3f} MHz"
                    if low is not None and high is not None else "unknown span"
                )
                elapsed = entry.get("elapsed_s")
                lines.append(
                    f"    block {entry.get('capture_index')}  {span}  "
                    f"{entry.get('reason')}: {entry.get('detail')}"
                    + (f"  (after {elapsed:.1f} s)" if elapsed is not None else "")
                )
        else:
            lines.append("Stage C coverage: complete (no classification capture lost)")
        lines.append("")
    lines.append("bands swept (full coverage): " + (", ".join(coverage.bands_swept) or "(none)"))
    if coverage.bands_with_gaps:
        lines.append(
            "bands with PARTIAL COVERAGE (spectrum in scope, not covered by any "
            "tile passband -- see docs/SURVEY.md §1.6 and the n78 precedent, "
            "ROADMAP.md M11 Stage A): " + ", ".join(coverage.bands_with_gaps)
        )
    else:
        lines.append("bands with PARTIAL COVERAGE: (none)")
    lines.append("")
    if coverage.measured_false_alarm_rate_per_bin is None:
        lines.append("measured false-alarm rate: unavailable")
    else:
        lines.append(
            f"measured false-alarm rate: {coverage.measured_false_alarm_rate_per_bin:.2e} "
            f"per bin at the {coverage.false_alarm_operating_margin_db:.1f} dB operating margin."
        )
    lines.append("")
    return lines


def render_report(
    conn: sqlite3.Connection,
    operators: OperatorTable,
    *,
    sweep_id: str | None = None,
    coverage: CoverageStats | None = None,
) -> str:
    """Render the full survey: coverage statement, then decoded cells, then
    corroborated partial/unverified cells, then provisional (single-sighting)
    ones, then the undecoded survey findings -- never interleaved
    (docs/REPORTING.md §7, §2b, §8.4).

    `sweep_id` restricts the undecoded-findings sections to one sweep; the
    cell/observation sections are always over the whole store, matching M7's
    original report (a re-run sweep adds observations to the same cells, and
    the report is a view over the accumulated store, not one run).
    """
    all_rows = _fetch_cell_rows(conn)
    decoded = [r for r in all_rows if r.best_confidence == "decoded"]
    weak = [r for r in all_rows if r.best_confidence != "decoded"]
    corroborated = [r for r in weak if r.corroborated]
    provisional = [r for r in weak if not r.corroborated]

    findings = _fetch_undecoded_findings(conn, sweep_id)
    decode_failed = [f for f in findings if f.outcome == SurveyOutcome.DECODE_FAILED.value]
    energy_no_match = [f for f in findings if f.outcome == SurveyOutcome.ENERGY_NO_MATCH.value]

    lines: list[str] = []
    if operators.revision:
        lines.append(f"operator names: configs/operators.toml revision {operators.revision}")
        lines.append("")
    lines.append(
        "power figures (rssi/rsrp/rsrq/snr, where present) are UNCALIBRATED -- "
        "reflevel = -gain_db is a convention, not a measurement; comparable only "
        "across captures at the same gain (docs/REPORTING.md §7)."
    )
    lines.append("")

    if coverage is not None:
        lines += render_coverage_statement(coverage)

    lines += _render_section("DECODED", decoded, operators)
    lines += _render_section("PARTIAL / UNVERIFIED -- identity not confirmed", corroborated, operators)
    lines += _render_section(
        "PROVISIONAL -- single sighting, not yet corroborated (docs/REPORTING.md §2b)",
        provisional, operators,
    )
    # REPORTING.md §8.4: undecoded findings are rendered as prominently as
    # the decoded ones -- their own top-level sections, not a footnote.
    lines += _render_findings_section(
        "TECHNOLOGY MATCHED, DECODE FAILED -- signal present, classifier matched, no CellReport",
        decode_failed,
    )
    lines += _render_findings_section(
        "ENERGY PRESENT, NO TECHNOLOGY MATCHED -- unclassified signal",
        energy_no_match,
    )

    return "\n".join(lines).rstrip() + "\n"
