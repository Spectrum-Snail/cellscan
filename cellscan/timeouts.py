# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decoder and helper subprocess timeout scaling (M35 phase 2, D85).

Not scaled, by design: the OTA capture tool (capture behaviour is out of scope), GUI
process control, the thermal guard, heartbeats, and non-decoder housekeeping
timeouts such as the `ldd` probe.
"""

from __future__ import annotations

import logging
import math
import os

logger = logging.getLogger(__name__)

ENV_TIMEOUT_SCALE = "CELLSCAN_TIMEOUT_SCALE"
DEFAULT_SCALE = 1.0

_warned_values: set[str] = set()


def timeout_scale(environ: "os._Environ[str] | dict[str, str] | None" = None) -> float:
    """The active scale (>= 1.0)."""
    env = os.environ if environ is None else environ
    raw = env.get(ENV_TIMEOUT_SCALE)
    if raw is None or not raw.strip():
        return DEFAULT_SCALE
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < DEFAULT_SCALE:
        if raw not in _warned_values:
            _warned_values.add(raw)
            logger.warning("%s=%r is not a finite number >= 1.0; using %.1f",
                           ENV_TIMEOUT_SCALE, raw, DEFAULT_SCALE)
        return DEFAULT_SCALE
    return value


def scaled(seconds: float) -> float:
    """`seconds` times the active scale. Identity at the default."""
    scale = timeout_scale()
    return seconds if scale == DEFAULT_SCALE else seconds * scale


def set_scale_for_process_tree(scale: float) -> None:
    """Export the scale so spawned workers inherit it. Validates like the
    reader does (a bad CLI value is reported by the caller before this)."""
    os.environ[ENV_TIMEOUT_SCALE] = repr(float(scale))
