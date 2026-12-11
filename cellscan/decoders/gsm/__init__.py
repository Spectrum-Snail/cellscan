# SPDX-License-Identifier: AGPL-3.0-or-later
"""GSM decoder plugin. docs/PLUGIN_CONTRACT.md §6: register() wires it into
cellscan.decoders.registry; nothing imports this package as a side effect,
so callers (cellscan/cli.py) register explicitly.
"""

from __future__ import annotations

from cellscan.decoders.gsm.plugin import GsmPlugin
from cellscan.decoders.registry import register


def register_plugin() -> None:
    register(GsmPlugin())
