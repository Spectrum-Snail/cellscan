# SPDX-License-Identifier: AGPL-3.0-or-later
"""WCDMA/UMTS FDD decoder package.

M12 Stage A is a detection spike: `sync_codes` generates the primary
synchronisation code from TS 25.213 and `tools/wcdma_spike.py` correlates a
capture against it. Stage B (`ssch`) reads the secondary SCH for a
scrambling code group and frame boundary, and Stage C (`cpich`) confirms a
primary scrambling code on CPICH. `plugin.WcdmaPlugin`, wired in here via
`register_plugin()` (M12 Stage C2), drives all three in-process against a
capture's own IQ and emits `CellReport` records. docs/ROADMAP.md M12,
docs/PLUGIN_CONTRACT.md §6.
"""

from __future__ import annotations

from cellscan.decoders.registry import register
from cellscan.decoders.wcdma.plugin import WcdmaPlugin


def register_plugin() -> None:
    register(WcdmaPlugin())
