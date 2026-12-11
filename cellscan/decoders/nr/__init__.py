# SPDX-License-Identifier: AGPL-3.0-or-later
"""5G NR decoding, M11 + M14-lite.

Stages 0/A/B built the rasters, a PSS/SSS generator and an SSB detector
(`sync_signals.py`, plus the spikes under `tools/`). Stage C's Gate C verdict
was WRAPPER, so Stage D added a subprocess wrapper over srsRAN_4G's
`ssb_file_test` (`ssb_file_test_runner.py`) and a pure parser for its output
(`parsers.py`), reaching a CRC-valid MIB.

**M14-lite (operator decision 2026-09-15) registers a MIB-level plugin**,
`plugin.NrPlugin`, wired in here via `register_plugin()` exactly like
`cellscan/decoders/{lte,gsm,wcdma}/__init__.py` do. It emits `pci`,
`extra.sfn` and the MIB fields with `confidence: "partial"`; `plmn`,
`cell_id` and `tac_lac` are always `None`. SIB1, PLMN, TAC and the 36-bit NR
Cell Identity are still M14's job and are not attempted -- see
`docs/M11_NR5G_PLAN.md`, `docs/NR_DECODER.md` §5.8, and `plugin.py`'s own
docstring.
"""

from __future__ import annotations

from cellscan.decoders.nr.plugin import NrPlugin
from cellscan.decoders.registry import register


def register_plugin(**plugin_options) -> None:
    """`plugin_options` are `NrPlugin.__init__` kwargs (M29: `native_windows`;
    M14: `sib1`, `scs_khz`);
    none given is the unchanged default plugin."""
    register(NrPlugin(**plugin_options))
