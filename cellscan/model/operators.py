# SPDX-License-Identifier: AGPL-3.0-or-later
"""Operator name lookup -- docs/REPORTING.md §3.

Parsed with Python 3.12's stdlib `tomllib` (CLAUDE.md rule 6: no new
dependency). A pure lookup table: nothing here decodes a PLMN or asserts one.
Resolution happens only at report render time, never when a CellReport is
written to the store -- a rename or correction to the TOML must not require
re-decoding anything (docs/REPORTING.md §3 rule 1).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OPERATORS_PATH = Path(__file__).resolve().parents[2] / "configs" / "operators.toml"


@dataclass(frozen=True)
class OperatorInfo:
    name: str
    country: str
    verified: bool


@dataclass(frozen=True)
class OperatorTable:
    revision: str | None
    source: str | None
    entries: dict[str, OperatorInfo]  # keyed "<mcc>-<mnc>"


def load_operators(path: Path | None = None) -> OperatorTable:
    """Load `configs/operators.toml`. An absent file is not an error --
    render_operator_name() below falls back to the raw PLMN either way, per
    docs/REPORTING.md §3 rule 2, so a missing table is just an empty one.
    """
    toml_path = path or DEFAULT_OPERATORS_PATH
    if not toml_path.is_file():
        return OperatorTable(revision=None, source=None, entries={})

    with toml_path.open("rb") as f:
        raw = tomllib.load(f)

    meta = raw.get("meta", {})
    entries = {
        key: OperatorInfo(
            name=value["name"],
            country=value.get("country", ""),
            verified=bool(value.get("verified", False)),
        )
        for key, value in raw.get("plmn", {}).items()
    }
    return OperatorTable(
        revision=meta.get("revision"), source=meta.get("source"), entries=entries
    )


def plmn_key(mcc: str, mnc: str) -> str:
    return f"{mcc}-{mnc}"


def render_operator_name(mcc: str, mnc: str, table: OperatorTable) -> tuple[str, bool]:
    """Resolve a decoded PLMN to a display name at render time.

    docs/REPORTING.md §3 rule 2: a missing entry renders as the raw PLMN,
    never "Unknown" -- `001-99` is more useful than a blank. Rule 3: the
    `verified` flag is carried through so an unverified name is visibly
    marked, never presented as fact. Returns (name, verified); an unresolved
    PLMN is reported as (raw key, False) -- unverified because it is not even
    a claim, just the decoded fact itself.
    """
    key = plmn_key(mcc, mnc)
    entry = table.entries.get(key)
    if entry is None:
        return key, False
    return entry.name, entry.verified
