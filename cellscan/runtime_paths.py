# SPDX-License-Identifier: AGPL-3.0-or-later
"""Resolve runtime helper paths for source checkouts and installed wheels."""

from __future__ import annotations

import os
from pathlib import Path


def runtime_root() -> Path:
    """Return the helper root, optionally overridden by the operator.

    In a checkout this is the repository root. In a wheel it is the installed
    package root, which also contains the packaged ``tools`` module. Set
    ``CELLSCAN_RUNTIME_ROOT`` to a checkout/build tree to use its native tools.
    """
    override = os.environ.get("CELLSCAN_RUNTIME_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parent.parent
