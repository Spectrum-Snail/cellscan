# SPDX-License-Identifier: AGPL-3.0-or-later
"""LTE decoder plugin. docs/PLUGIN_CONTRACT.md §6: register() wires it into
cellscan.decoders.registry; nothing imports this package as a side effect,
so callers (cellscan/cli.py) register explicitly.
"""

from __future__ import annotations

from typing import Any

from cellscan.decoders.lte.plugin import LtePlugin
from cellscan.decoders.registry import register


def register_plugin(**lte_plugin_kwargs: Any) -> None:
    """`**lte_plugin_kwargs` forwards straight to `LtePlugin.__init__` --
    currently `srsue_retry`, `retry_timeout_s`, `retry_on_no_cell` (survey
    speed plan phase 3, 2026-09-26). Every existing call site (this
    project's own `register_plugin()` with no arguments) is unaffected:
    `LtePlugin()`'s defaults are unchanged.
    """
    register(LtePlugin(**lte_plugin_kwargs))
