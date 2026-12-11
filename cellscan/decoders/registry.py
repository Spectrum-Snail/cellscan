# SPDX-License-Identifier: AGPL-3.0-or-later
"""Maps technology name -> DecoderPlugin implementation.

New plugins register here per docs/PLUGIN_CONTRACT.md §6.
"""

from __future__ import annotations

from cellscan.decoders.base import DecoderPlugin

_REGISTRY: dict[str, DecoderPlugin] = {}


def register(plugin: DecoderPlugin) -> None:
    """Register a plugin under its own `technology` name.

    Re-registering the same technology (e.g. a test double replacing the
    real plugin) overwrites the previous entry rather than raising --
    tests need to do exactly this without importing internals.
    """
    _REGISTRY[plugin.technology] = plugin


def get(technology: str) -> DecoderPlugin:
    try:
        return _REGISTRY[technology]
    except KeyError:
        raise KeyError(
            f"no decoder plugin registered for technology {technology!r} -- "
            f"registered: {sorted(_REGISTRY)}"
        ) from None
