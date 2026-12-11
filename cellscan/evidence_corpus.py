# SPDX-License-Identifier: AGPL-3.0-or-later
"""Frozen evidence corpus manifest, loader and verifier (M23A).

A corpus directory (``<repo>/evidence_corpus/<sweep id>/``) holds hard links
to the decision-critical ``.sigmf-data`` files of one sweep and physical
copies of their ``.sigmf-meta`` files, plus ``MANIFEST.json`` and
``SHA256SUMS``. This module is the pure, hardware-free part: the manifest
record types, the loader/validator, and the verifier. It never writes to a
corpus and never touches ``survey_out/`` or ``ota_dataset/``.

Everything here fails loudly (CLAUDE.md rule 8): the verifier returns one
explicit problem string per offending path and never skips a file silently.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_NAME = "MANIFEST.json"
SHA256SUMS_NAME = "SHA256SUMS"
README_NAME = "README.md"
SPEC_NAME = "corpus_spec.json"
PROVENANCE_DIR = "provenance"
# Files and directories that belong to the corpus itself rather than being
# evidence. Everything else under the corpus directory must be in the manifest.
CONTROL_FILES = frozenset({MANIFEST_NAME, SHA256SUMS_NAME, README_NAME, SPEC_NAME})
CONTROL_DIRS = frozenset({PROVENANCE_DIR})

KIND_DATA = "data"
KIND_META = "meta"
MATERIALISATION_HARDLINK = "hardlink"
MATERIALISATION_COPY = "copy"
_VALID_KINDS = {
    KIND_DATA: MATERIALISATION_HARDLINK,
    KIND_META: MATERIALISATION_COPY,
}

_HASH_CHUNK_BYTES = 8 * 1024 * 1024


class ManifestError(ValueError):
    """The manifest is missing, unparseable or structurally invalid."""


@dataclass(frozen=True)
class ManifestRow:
    """One corpus file (a data file or a meta file)."""

    sha256: str
    bytes: int
    corpus_path: str  # relative to the corpus directory, POSIX separators
    original_path: str  # repo-relative
    sweep_id: str
    capture_id: str
    kind: str  # "data" | "meta"
    materialisation: str  # "hardlink" | "copy"
    role: str
    technology: str | None
    centre_frequency_hz: float | None
    sample_rate_hz: float | None
    evidences: list[dict[str, Any]] = field(default_factory=list)
    covered_span_hz: list[float] | None = None


@dataclass(frozen=True)
class Manifest:
    schema_version: int
    sweep_id: str
    created_utc: str
    decisions: list[str]
    totals: dict[str, Any]
    rows: list[ManifestRow]


def evidence_corpus_root() -> Path:
    """Return ``<repo>/evidence_corpus``; the repo root comes from ``__file__``."""
    return Path(__file__).resolve().parent.parent / "evidence_corpus"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


_REQUIRED_ROW_FIELDS = (
    "sha256", "bytes", "corpus_path", "original_path", "sweep_id",
    "capture_id", "kind", "materialisation", "role",
)


def _row_from_dict(raw: Any, index: int) -> ManifestRow:
    if not isinstance(raw, dict):
        raise ManifestError(f"row {index} is not an object")
    for name in _REQUIRED_ROW_FIELDS:
        if name not in raw:
            raise ManifestError(f"row {index} lacks required field {name!r}")
    sha = raw["sha256"]
    if not (isinstance(sha, str) and len(sha) == 64
            and all(c in "0123456789abcdef" for c in sha)):
        raise ManifestError(f"row {index} has a malformed sha256")
    size = raw["bytes"]
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ManifestError(f"row {index} has a malformed byte count")
    corpus_path = raw["corpus_path"]
    if not isinstance(corpus_path, str) or not corpus_path:
        raise ManifestError(f"row {index} has an empty corpus_path")
    parts = Path(corpus_path).parts
    if Path(corpus_path).is_absolute() or ".." in parts:
        raise ManifestError(
            f"row {index} corpus_path {corpus_path!r} is absolute or traverses upward"
        )
    kind = raw["kind"]
    if kind not in _VALID_KINDS:
        raise ManifestError(f"row {index} has unknown kind {kind!r}")
    if raw["materialisation"] != _VALID_KINDS[kind]:
        raise ManifestError(
            f"row {index} kind {kind!r} must be {_VALID_KINDS[kind]!r}, "
            f"got {raw['materialisation']!r}"
        )
    evidences = raw.get("evidences", [])
    if not isinstance(evidences, list):
        raise ManifestError(f"row {index} evidences is not a list")
    return ManifestRow(
        sha256=sha,
        bytes=size,
        corpus_path=corpus_path,
        original_path=str(raw["original_path"]),
        sweep_id=str(raw["sweep_id"]),
        capture_id=str(raw["capture_id"]),
        kind=kind,
        materialisation=raw["materialisation"],
        role=str(raw["role"]),
        technology=raw.get("technology"),
        centre_frequency_hz=raw.get("centre_frequency_hz"),
        sample_rate_hz=raw.get("sample_rate_hz"),
        evidences=evidences,
        covered_span_hz=raw.get("covered_span_hz"),
    )


def parse_manifest(text: str) -> Manifest:
    """Pure: manifest JSON text to a validated ``Manifest``."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError("manifest top level is not an object")
    if raw.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ManifestError(
            f"unsupported manifest schema_version {raw.get('schema_version')!r}"
        )
    rows_raw = raw.get("rows")
    if not isinstance(rows_raw, list) or not rows_raw:
        raise ManifestError("manifest has no rows")
    rows = [_row_from_dict(r, i) for i, r in enumerate(rows_raw)]
    seen: set[str] = set()
    for row in rows:
        if row.corpus_path in seen:
            raise ManifestError(f"duplicate corpus_path {row.corpus_path!r}")
        seen.add(row.corpus_path)
    return Manifest(
        schema_version=raw["schema_version"],
        sweep_id=str(raw.get("sweep_id", "")),
        created_utc=str(raw.get("created_utc", "")),
        decisions=list(raw.get("decisions", [])),
        totals=dict(raw.get("totals", {})),
        rows=rows,
    )


def load_manifest(corpus_dir: Path) -> Manifest:
    path = corpus_dir / MANIFEST_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    return parse_manifest(text)


def manifest_to_json(manifest: Manifest) -> str:
    payload = {
        "schema_version": manifest.schema_version,
        "sweep_id": manifest.sweep_id,
        "created_utc": manifest.created_utc,
        "decisions": manifest.decisions,
        "totals": manifest.totals,
        "rows": [asdict(r) for r in manifest.rows],
    }
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


def _is_control(rel: Path) -> bool:
    if len(rel.parts) == 1 and rel.name in CONTROL_FILES:
        return True
    return bool(rel.parts) and rel.parts[0] in CONTROL_DIRS


def verify_manifest(corpus_dir: Path) -> list[str]:
    """Re-hash every listed file; return an explicit problem per offence.

    An empty list means the corpus matches its manifest exactly. Problems:
    malformed manifest, listed-but-missing file, size mismatch, hash
    mismatch, and a file present in the corpus but not listed.
    """
    problems: list[str] = []
    try:
        manifest = load_manifest(corpus_dir)
    except ManifestError as exc:
        return [f"MALFORMED MANIFEST: {exc}"]

    listed: set[str] = set()
    for row in manifest.rows:
        listed.add(row.corpus_path)
        path = corpus_dir / row.corpus_path
        if not path.is_file():
            problems.append(f"MISSING: {row.corpus_path} is listed but not present")
            continue
        size = path.stat().st_size
        if size != row.bytes:
            problems.append(
                f"SIZE MISMATCH: {row.corpus_path} is {size} bytes, "
                f"manifest says {row.bytes}"
            )
            continue
        actual = sha256_file(path)
        if actual != row.sha256:
            problems.append(
                f"HASH MISMATCH: {row.corpus_path} sha256 {actual}, "
                f"manifest says {row.sha256}"
            )

    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() and not path.is_symlink():
            continue
        rel = path.relative_to(corpus_dir)
        if _is_control(rel):
            continue
        if rel.as_posix() not in listed:
            problems.append(
                f"UNLISTED: {rel.as_posix()} is in the corpus but not in the manifest"
            )
    return problems
