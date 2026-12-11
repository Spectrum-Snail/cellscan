# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retained survey tile IQ: find it, describe it, delete it on request.

`tools/survey_sweep.py` deletes each tile's `.sigmf-data` inside `sweep_tile`
before it returns (docs/SURVEY.md §1.9), so a healthy sweep leaves none. A
file can still be there afterwards -- a sweep killed between capture and
delete, a crash of the OTA capture tool, a previous session interrupted -- and until
GUI Stage 5 that made the *next* sweep exit non-zero even though the sweep
itself had been perfect. docs/ARCHITECTURE.md D33 records why that is now a
reported condition with an operator decision attached instead.

Two boundaries this module does not cross, both deliberate:

- **`raw_iq/ambiguous/` only.** That is the survey's own label
  (`SURVEY_LABEL`), the only directory Gate 0 has ever policed, and the only
  place a sweep tile's IQ lands. `raw_iq/lte/`, `raw_iq/nr5g/` and
  `raw_iq/wcdma/` hold tens of gigabytes of *deliberately* retained decoder
  and Stage C material that no button in a survey GUI may sweep up.
- **Nothing here runs on its own.** Every deletion is an explicit operator
  action on a named list of files. This is not the retention pass CLAUDE.md
  rule 10 forbids, and there is no scheduled, automatic or on-sweep-exit
  variant of it -- the sweep tool reports, the operator decides.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# tools/survey_sweep.py::SURVEY_LABEL. Imported by value rather than from
# that module: this module lives under `cellscan/survey/` rather than
# `cellscan/gui/` so the sweep tool can share its filename parser without a
# tool depending on the GUI package, and `test_retained_iq_label_matches_the_sweep_tool`
# asserts the two never drift apart.
SURVEY_LABEL = "ambiguous"

_IQ_SUFFIX = ".sigmf-data"


@dataclass(frozen=True)
class RetainedIqFile:
    """One surviving `.sigmf-data`, described well enough for an operator to
    decide about it without leaving the GUI."""

    path: str
    name: str
    sweep_id: str | None      # parsed from the filename; None if unparseable
    size_bytes: int
    modified_utc: str


@dataclass(frozen=True)
class RetainedIqListing:
    files: tuple[RetainedIqFile, ...]
    total_bytes: int
    directory: str
    reason: str | None = None   # why the listing is empty, when it is


@dataclass(frozen=True)
class DeletionResult:
    """What a delete actually did. Per-file, because a partial failure --
    a permissions problem, a file another process removed first -- must be
    visible rather than averaged into a single boolean (CLAUDE.md rule 8)."""

    deleted: tuple[str, ...]
    freed_bytes: int
    failed: tuple[dict[str, str], ...]      # {"path", "reason"}
    refused: tuple[dict[str, str], ...]     # {"path", "reason"} -- out of scope


def retained_iq_dir(output_root: Path) -> Path:
    """The one directory this module will ever look in or delete from."""
    return Path(output_root) / "raw_iq" / SURVEY_LABEL


def sweep_id_from_iq_name(name: str) -> str | None:
    """`SWEEP_<UTC>_MAXHOLD_t005.sigmf-data` -> the sweep id.

    The OTA capture tool names a capture `<session_id>_t<NNN>`, and the sweep passes
    its own sweep id as the session id (`tools/survey_sweep.py::main`), so the
    id is everything before the final `_t<digits>`. Returns `None` rather than
    a guess when the name does not have that shape -- an unrecognised file is
    still listed, it just cannot be attributed to a sweep.
    """
    stem = name[: -len(_IQ_SUFFIX)] if name.endswith(_IQ_SUFFIX) else name
    head, sep, tail = stem.rpartition("_t")
    if sep and head and tail.isdigit():
        return head
    return None


def list_retained_iq(output_root: Path) -> RetainedIqListing:
    """Every surviving survey-tile `.sigmf-data`, largest first.

    Reads only: no file is opened, nothing is deleted, and a missing
    directory is an empty listing with a reason, never an exception.
    """
    directory = retained_iq_dir(output_root)
    if not directory.is_dir():
        return RetainedIqListing(
            files=(), total_bytes=0, directory=str(directory),
            reason=f"{directory} does not exist -- no sweep has written IQ here",
        )

    files: list[RetainedIqFile] = []
    for path in sorted(directory.glob(f"*{_IQ_SUFFIX}")):
        try:
            stat = path.stat()
        except OSError as exc:      # pragma: no cover - a file vanishing mid-scan
            logger.warning("retained IQ: cannot stat %s: %s", path, exc)
            continue
        files.append(RetainedIqFile(
            path=str(path),
            name=path.name,
            sweep_id=sweep_id_from_iq_name(path.name),
            size_bytes=stat.st_size,
            modified_utc=datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat(timespec="seconds"),
        ))

    files.sort(key=lambda f: f.size_bytes, reverse=True)
    return RetainedIqListing(
        files=tuple(files),
        total_bytes=sum(f.size_bytes for f in files),
        directory=str(directory),
        reason=None if files else f"no {_IQ_SUFFIX} files in {directory}",
    )


def corpus_refusal_reason(
    unresolved: Path,
    resolved: Path,
    corpus: Path,
    given_parts: tuple[str, ...] = (),
) -> str | None:
    """Why `resolved` must never be deleted because it lies inside the
    evidence corpus `corpus` (already resolved), or `None` when it does not.

    `unresolved` is the path as given: only it shows whether a symlink was
    involved. Shared by `delete_retained_iq` and `cellscan purge`
    (`cellscan.capture.retention.purge`) so the two cannot drift apart.
    """
    if not resolved.is_relative_to(corpus):
        return None
    linked = os.path.islink(unresolved) or any(
        parent.is_symlink() for parent in unresolved.parents
    )
    if linked:
        return (
            f"symlink into the evidence corpus ({corpus}): resolves "
            f"to {resolved}; the evidence corpus is never deleted from here"
        )
    if ".." in given_parts:
        return (
            f"path traverses into the evidence corpus ({corpus}): "
            f"resolves to {resolved}; the evidence corpus is never "
            f"deleted from here"
        )
    return (
        f"inside the evidence corpus ({corpus}); the evidence "
        f"corpus is never deleted from here"
    )


def delete_retained_iq(
    output_root: Path,
    paths: list[str] | tuple[str, ...] | None = None,
    *,
    protected_sweep_ids: set[str] | frozenset[str] = frozenset(),
    corpus_root: Path | None = None,
    protected_reasons: Mapping[str, str] | None = None,
) -> DeletionResult:
    """Delete the named files, or every listed file when `paths` is None.

    `protected_reasons` maps a protected sweep id to the sentence given as the
    refusal reason (M24: a `live` or `unknown` run.json, whose wording says
    which); an id without one gets the generic "still running" text.
    """
    if corpus_root is None:
        from cellscan.evidence_corpus import evidence_corpus_root

        corpus_root = evidence_corpus_root()
    corpus = Path(corpus_root).resolve()
    directory = retained_iq_dir(output_root).resolve()
    listing = list_retained_iq(output_root)
    by_path = {f.path: f for f in listing.files}

    wanted = list(by_path) if paths is None else list(paths)

    deleted: list[str] = []
    failed: list[dict[str, str]] = []
    refused: list[dict[str, str]] = []
    freed = 0

    for raw in wanted:
        candidate = Path(raw)
        unresolved = candidate if candidate.is_absolute() else (directory / candidate)
        try:
            resolved = unresolved.resolve()
        except OSError as exc:      # pragma: no cover
            failed.append({"path": str(raw), "reason": str(exc)})
            continue

        corpus_reason = corpus_refusal_reason(unresolved, resolved, corpus, candidate.parts)
        if corpus_reason is not None:
            refused.append({"path": str(raw), "reason": corpus_reason})
            continue

        if resolved.parent != directory or resolved.name.endswith(_IQ_SUFFIX) is False:
            refused.append({
                "path": str(raw),
                "reason": f"not a {_IQ_SUFFIX} file directly inside {directory}",
            })
            continue
        if os.path.islink(unresolved):
            refused.append({"path": str(raw), "reason": "symlink, not a real capture file"})
            continue

        sweep_id = sweep_id_from_iq_name(resolved.name)
        if sweep_id is not None and sweep_id in protected_sweep_ids:
            refused.append({
                "path": str(resolved),
                "reason": (protected_reasons or {}).get(sweep_id)
                or f"sweep {sweep_id} is still running -- its IQ is in use",
            })
            continue

        known = by_path.get(str(resolved))
        size = known.size_bytes if known is not None else 0
        try:
            if known is None:
                size = resolved.stat().st_size
            resolved.unlink()
        except OSError as exc:
            failed.append({"path": str(resolved), "reason": str(exc)})
            continue

        logger.info("retained IQ: operator deleted %s (%.1f MB)", resolved, size / 1e6)
        deleted.append(str(resolved))
        freed += size

    return DeletionResult(
        deleted=tuple(deleted), freed_bytes=freed,
        failed=tuple(failed), refused=tuple(refused),
    )
