# SPDX-License-Identifier: AGPL-3.0-or-later
"""In-sweep free-disk floor and free-disk bookkeeping (M30, D75).

Orchestration bookkeeping only: no RF, DSP or classification decision lives
here, and nothing is ever deleted to make room (CLAUDE.md rule 10).

`DiskFloorError` deliberately does not subclass `OtaCaptureError` or
`CaptureRejected`: those are expected per-capture outcomes the stages catch and
record, whereas this is a whole-survey stop that must propagate to the survey's
ordinary failure path.
"""

from __future__ import annotations

import csv
import logging
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

BYTES_PER_GB = 1_000_000_000

# The OTA capture tool writes `cf32_le` IQ: one complex sample is two float32
# (docs/CAPTURE_INTERFACE.md, SigMF datatype `cf32_le`).
BYTES_PER_COMPLEX_SAMPLE = 8
IN_SWEEP_FLOOR_MARGIN_GB = 2.0

# Column of the thermal guard's periodic CSV carrying free space on the
# survey's data filesystem (tools/thermal_guard.py).
GUARD_FREE_DISK_COLUMN = "free_disk_gb"


class DiskFloorError(RuntimeError):
    """Free space is below the in-sweep floor; the survey must stop before
    the capture that was about to start."""


FreeBytesFn = Callable[[Path], int | None]


def read_free_bytes(path: Path) -> int | None:
    """Free bytes on the filesystem holding `path` (or its nearest existing
    parent); `None` when it cannot be determined."""
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def capture_bytes(sample_rate_hz: float, duration_s: float) -> int:
    """Size of a `cf32_le` capture of `duration_s` at `sample_rate_hz`."""
    return int(round(float(sample_rate_hz) * float(duration_s))) * BYTES_PER_COMPLEX_SAMPLE


def peak_capture_bytes(sample_rate_hz: float, duration_s: float, *,
                       backend: str | None = None, technology: str = "") -> int:
    """Transient source plus delivered IQ; OTA keeps its original arithmetic."""
    from cellscan.capture.registry import device_capabilities

    size = capture_bytes(sample_rate_hz, duration_s)
    if device_capabilities(backend).survey_hardware_passband_hz is not None:
        from cellscan.capture.uhd_runner import HARDWARE_RATE_BY_TECHNOLOGY, DEFAULT_HARDWARE_RATE_HZ

        hardware_rate = HARDWARE_RATE_BY_TECHNOLOGY.get(technology.lower(), DEFAULT_HARDWARE_RATE_HZ)
        if hardware_rate != sample_rate_hz:
            size += capture_bytes(hardware_rate, duration_s)
    return size


def floor_bytes_for(sample_rate_hz: float, duration_s: float, *,
                    backend: str | None = None, technology: str = "") -> int:
    """The floor for one capture: its own size plus the fixed margin."""
    return peak_capture_bytes(sample_rate_hz, duration_s, backend=backend, technology=technology) + int(IN_SWEEP_FLOOR_MARGIN_GB * BYTES_PER_GB)


_lock = threading.Lock()
_min_observed_free_bytes: int | None = None


def reset_observations() -> None:
    """Forget the minimum seen so far (called once at survey start)."""
    global _min_observed_free_bytes
    with _lock:
        _min_observed_free_bytes = None


def min_observed_free_bytes() -> int | None:
    """Smallest free space any `check_before_capture` call in this process
    has seen, or `None` when none ran."""
    with _lock:
        return _min_observed_free_bytes


def _observe(free: int) -> None:
    global _min_observed_free_bytes
    with _lock:
        if _min_observed_free_bytes is None or free < _min_observed_free_bytes:
            _min_observed_free_bytes = free


def check_before_capture(
    output_root: Path,
    sample_rate_hz: float,
    duration_s: float,
    *,
    what: str,
    backend: str | None = None,
    technology: str = "",
    free_bytes: FreeBytesFn = read_free_bytes,
) -> None:
    """Raise `DiskFloorError` when free space on `output_root`'s filesystem is
    below the floor for a capture of this size. `what` names the capture in
    the message ("Stage C block 12").

    An undeterminable free-space reading is logged at WARNING and does not
    stop the survey: the preflight already refused (or the operator waived
    with `--allow-low-disk`) the unreadable case, and a transient `statvfs`
    failure must not abort a radio session. Nothing is deleted.
    """
    free = free_bytes(output_root)
    if free is None:
        logger.warning("disk floor: cannot read free space on %s before %s; not enforced",
                       output_root, what)
        return
    _observe(free)
    floor = floor_bytes_for(sample_rate_hz, duration_s, backend=backend, technology=technology)
    if free < floor:
        message = (
            f"free disk space {free / BYTES_PER_GB:.2f} GB on {output_root} is below the "
            f"in-sweep floor {floor / BYTES_PER_GB:.2f} GB (capture "
            f"{peak_capture_bytes(sample_rate_hz, duration_s, backend=backend, technology=technology) / BYTES_PER_GB:.2f} GB + "
            f"{IN_SWEEP_FLOOR_MARGIN_GB:.1f} GB margin); stopping before {what}. "
            "Nothing was deleted -- free space (docs/IQ_CLEANUP_20260921.md) and use --resume."
        )
        logger.error("survey: %s", message)
        raise DiskFloorError(message)


def min_free_from_guard_csv(path: Path) -> float | None:
    """Smallest `free_disk_gb` in a thermal-guard system CSV, or `None` when
    the file, the column or any numeric value is missing."""
    try:
        with Path(path).open(newline="") as handle:
            values = []
            for row in csv.DictReader(handle):
                text = (row.get(GUARD_FREE_DISK_COLUMN) or "").strip()
                if text:
                    try:
                        values.append(float(text))
                    except ValueError:
                        continue
    except OSError:
        return None
    return min(values) if values else None
