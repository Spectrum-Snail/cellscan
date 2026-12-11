# SPDX-License-Identifier: AGPL-3.0-or-later
"""Writes CellReport records as newline-delimited JSON."""

from __future__ import annotations

import json
from pathlib import Path

from cellscan.model.cell_report import CellReport


def write_jsonl(reports: list[CellReport], path: Path) -> None:
    """Append each report as one JSON line to path, creating it if needed."""
    with path.open("a", encoding="utf-8") as f:
        for report in reports:
            f.write(json.dumps(report.to_dict()))
            f.write("\n")
