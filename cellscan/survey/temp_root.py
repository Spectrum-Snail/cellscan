# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-sweep temporary-directory root and leftover reporting (M30, D75).

`SweepTempRoot` points `tempfile` at one directory for the life of a survey:
it sets `TMPDIR` in the environment (inherited by the spawned classify and
decode workers and by the helper subprocesses) and `tempfile.tempdir` in this
process, and removes the directory -- and restores both -- on exit. It touches
only the directory it created. Nothing under `ota_dataset/` or `survey_out/`
is ever involved.

Leftovers from earlier runs are reported, never deleted: they may belong to a
process that is still running (CLAUDE.md rule 10).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

TEMP_PREFIX = "cellscan-"
SWEEP_ROOT_PREFIX = "cellscan-sweep-"
SIGMF_DATA_TMP_SUFFIX = ".sigmf-data.tmp"
BYTES_PER_GB = 1_000_000_000


def tree_size_bytes(path: Path) -> int:
    """Total size of the regular files under `path`; unreadable entries count
    as zero."""
    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for name in files:
            try:
                total += (Path(root) / name).lstat().st_size
            except OSError:
                continue
    return total


def find_leftover_temp_dirs(temp_dir: Path | None = None) -> list[tuple[Path, int]]:
    """`(path, size_bytes)` of every `cellscan-*` directory directly under the
    system temp directory."""
    base = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
    found: list[tuple[Path, int]] = []
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return found
    for entry in entries:
        if entry.name.startswith(TEMP_PREFIX) and entry.is_dir() and not entry.is_symlink():
            found.append((entry, tree_size_bytes(entry)))
    return found


def warn_leftover_temp_dirs(temp_dir: Path | None = None) -> list[tuple[Path, int]]:
    """Log one WARNING listing leftover `cellscan-*` temp directories and their
    total size. Deletes nothing. Returns what it found."""
    leftovers = find_leftover_temp_dirs(temp_dir)
    if leftovers:
        total = sum(size for _path, size in leftovers)
        logger.warning(
            "survey: %d leftover cellscan-* temp director%s from earlier runs, %.2f GB in "
            "total (NOT deleted -- one may belong to a running process): %s",
            len(leftovers), "y" if len(leftovers) == 1 else "ies", total / BYTES_PER_GB,
            "; ".join(f"{path} ({size / BYTES_PER_GB:.3f} GB)" for path, size in leftovers),
        )
    return leftovers


def find_sigmf_data_tmp(roots: list[Path], sweep_id: str) -> list[tuple[Path, int]]:
    """`*.sigmf-data.tmp` files carrying `sweep_id` under any of `roots`: what
    the OTA capture tool leaves when a write fails part-way."""
    found: dict[Path, int] = {}
    for root in roots:
        if not Path(root).is_dir():
            continue
        for path in Path(root).glob(f"**/*{sweep_id}*{SIGMF_DATA_TMP_SUFFIX}"):
            try:
                found[path] = path.stat().st_size
            except OSError:
                continue
    return sorted(found.items())


def warn_leftover_sigmf_tmp(roots: list[Path], sweep_id: str) -> list[tuple[Path, int]]:
    """Log one WARNING listing this sweep's `*.sigmf-data.tmp` files with
    sizes. The OTA capture tool is a black box (CLAUDE.md §2) and rule 10 forbids
    cleanup of the capture directories, so nothing is deleted."""
    found = find_sigmf_data_tmp(roots, sweep_id)
    if found:
        logger.warning(
            "survey %s: %d incomplete capture file(s) left by a failed write by the OTA capture tool, "
            "%.2f GB in total (NOT deleted): %s",
            sweep_id, len(found), sum(s for _p, s in found) / BYTES_PER_GB,
            "; ".join(f"{p} ({s} bytes)" for p, s in found),
        )
    return found


class SweepTempRoot:
    """One survey's temp root. `create()` routes `tempfile` to it; `cleanup()`
    (idempotent) removes it and restores the previous routing."""

    def __init__(self, sweep_id: str, base: Path | None = None) -> None:
        self._sweep_id = sweep_id
        self._base = Path(base) if base is not None else Path(tempfile.gettempdir())
        self.path: Path | None = None
        self._saved_env: str | None = None
        self._saved_tempdir: str | None = None
        self._active = False

    def create(self) -> Path:
        self.path = Path(tempfile.mkdtemp(prefix=f"{SWEEP_ROOT_PREFIX}{self._sweep_id}-",
                                          dir=self._base))
        self._saved_env = os.environ.get("TMPDIR")
        self._saved_tempdir = tempfile.tempdir
        os.environ["TMPDIR"] = str(self.path)
        tempfile.tempdir = str(self.path)
        self._active = True
        logger.info("survey: temporary files for this sweep go under %s", self.path)
        return self.path

    def cleanup(self) -> None:
        if not self._active or self.path is None:
            return
        self._active = False
        if self._saved_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = self._saved_env
        tempfile.tempdir = self._saved_tempdir
        try:
            size = tree_size_bytes(self.path)
            shutil.rmtree(self.path)
            logger.info("survey: removed sweep temp root %s (%.3f GB)", self.path,
                        size / BYTES_PER_GB)
        except OSError as exc:
            logger.warning("survey: could not remove sweep temp root %s: %s", self.path, exc)
