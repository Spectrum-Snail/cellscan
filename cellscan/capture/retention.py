# SPDX-License-Identifier: AGPL-3.0-or-later
"""IQ retention -- docs/REPORTING.md §5.

Operator decision, 2026-08-18: no `.sigmf-data` survives a decode run, on
success or failure. `.sigmf-meta` is always kept -- it carries the applied
rate, frequency, quality flags, and provenance, everything except the
samples. Deletion is recorded, not just performed, so `cellscan/capture/
sigmf.py`'s `cellscan:iq_deleted` check (docs/REPORTING.md §5) can tell a
deliberate deletion from a SIGINT-truncated capture (docs/CAPTURE_INTERFACE.md
§8.4) -- both leave the `.sigmf-data` missing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("cellscan.capture.retention")

# Read in fixed-size chunks so hashing a multi-gigabyte capture doesn't load
# it into memory whole.
_HASH_CHUNK_BYTES = 1024 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_meta_atomic(path: Path, raw: dict) -> None:
    """Replace metadata atomically, keeping its original file on failure."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def delete_iq(meta_path: Path) -> int | None:
    """Delete samples with a recoverable pending record before claiming success."""
    meta_path = Path(meta_path)
    data_path = meta_path.with_suffix(".sigmf-data")
    from cellscan.capture._file_lock import file_lock
    if not meta_path.exists() and not data_path.exists():
        return
    with file_lock(meta_path):
        if not meta_path.exists() and not data_path.exists():
            return
        raw = json.loads(meta_path.read_text())
        glob = raw.setdefault("global", {})
        if glob.get("cellscan:import_pending"):
            raise RuntimeError(f"{data_path}: incomplete import requires manual recovery")
        pending = glob.get("cellscan:iq_delete_pending")
        deleted_bytes = None
        if data_path.is_file():
            before = data_path.lstat()
            iq_bytes = data_path.stat().st_size
            iq_sha256 = _sha256_file(data_path)
            after = data_path.lstat()
            identity = {"device": after.st_dev, "inode": after.st_ino,
                        "modified_ns": after.st_mtime_ns}
            if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
                    after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
                raise RuntimeError(f"{data_path}: samples changed while being checked")
            current = {"bytes": iq_bytes, "sha256": iq_sha256, "identity": identity}
            if pending is not None and pending != current:
                raise RuntimeError(f"{data_path}: samples changed since deletion was started")
            pending = current
            glob.pop("cellscan:iq_deleted", None)
            glob.pop("cellscan:iq_deleted_at", None)
            glob["cellscan:iq_delete_pending"] = pending
            _write_meta_atomic(meta_path, raw)
            data_path.unlink()
            deleted_bytes = iq_bytes
        elif pending is None:
            return
        glob.pop("cellscan:iq_delete_pending", None)
        glob["cellscan:iq_deleted"] = True
        glob["cellscan:iq_deleted_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        glob["cellscan:iq_sha256"] = pending["sha256"]
        glob["cellscan:iq_bytes"] = pending["bytes"]
        _write_meta_atomic(meta_path, raw)
        logger.info("deleted %s (%d bytes, sha256=%s)", data_path, pending["bytes"], pending["sha256"])
        return deleted_bytes


def delete_all_iq(meta_paths: list[Path]) -> int:
    """Delete IQ for every meta path given (raw capture plus any resampled
    intermediate -- docs/REPORTING.md §5 scope item 1). Returns bytes freed.
    """
    freed = 0
    for meta_path in meta_paths:
        size = delete_iq(meta_path)
        if size is not None:
            freed += size
    return freed


def purge(
    output_root: Path,
    *,
    refuse: Callable[[Path], str | None] | None = None,
    refused_out: list[tuple[Path, str]] | None = None,
) -> tuple[int, int]:
    """Sweep every `.sigmf-data` under `output_root`, stamping its
    `.sigmf-meta` the same way `delete_iq` does (docs/REPORTING.md §5 scope
    item 3 / CLAUDE.md M7 item 6). Returns (files_deleted, bytes_freed).

    A `.sigmf-data` with no matching `.sigmf-meta` is skipped, not deleted --
    with no metadata to stamp, deleting it would be indistinguishable from
    the SIGINT-interrupted-capture case sigmf.py exists to catch, and this
    sweep's job is retention, not interrupted-capture cleanup.

    `refuse`, when given, is asked about each `.sigmf-data` first; a returned
    reason means the file is left alone, logged at WARNING and appended to
    `refused_out` (M24: the evidence corpus, and the IQ of a live or
    unknown-liveness survey run).
    """
    files_deleted = 0
    bytes_freed = 0
    for data_path in sorted(output_root.rglob("*.sigmf-data")):
        reason = refuse(data_path) if refuse is not None else None
        if reason is not None:
            logger.warning("purge: REFUSED %s -- %s", data_path, reason)
            if refused_out is not None:
                refused_out.append((data_path, reason))
            continue
        meta_path = data_path.with_suffix(".sigmf-meta")
        if not meta_path.is_file():
            logger.warning("skipping %s -- no matching %s", data_path, meta_path)
            continue
        # A pending marker cannot prove who created an existing data file.
        # Preserve it for manual recovery, including while an import is live.
        raw = json.loads(meta_path.read_text())
        if raw.get("global", {}).get("cellscan:import_pending"):
            reason = "incomplete import requires manual recovery"
            logger.warning("purge: REFUSED %s -- %s", data_path, reason)
            if refused_out is not None:
                refused_out.append((data_path, reason))
            continue
        size = delete_iq(meta_path)
        if size is not None:
            files_deleted += 1
            bytes_freed += size
    # Finish a prior deletion interrupted after unlink but before its final stamp.
    for meta_path in sorted(output_root.rglob("*.sigmf-meta")):
        data_path = meta_path.with_suffix(".sigmf-data")
        if data_path.exists() or data_path.is_symlink():
            continue
        reason = refuse(data_path) if refuse is not None else None
        if reason is not None:
            continue
        try:
            raw = json.loads(meta_path.read_text())
            pending = raw.get("global", {}).get("cellscan:iq_delete_pending")
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            logger.warning("purge: skipping unreadable metadata %s: %s", meta_path, exc)
            continue
        if pending:
            delete_iq(meta_path)
    return files_deleted, bytes_freed

