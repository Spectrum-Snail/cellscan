#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build, hash and verify the frozen evidence corpus (M23A).

Subcommands:

    hash-originals --spec <spec.json> --out <file>
        sha256sum-format listing (repo-relative paths, runnable with
        ``sha256sum -c`` from the repo root) of every original data and meta
        file in the spec, plus ``<out stem>.sizes.tsv`` with path, bytes,
        inode, nlink and mtime_ns. Read-only on the originals.

    build --spec <spec.json>
        Hard-link each ``.sigmf-data``, copy each ``.sigmf-meta``, then write
        MANIFEST.json and SHA256SUMS. Refuses to overwrite a destination that
        is not already correct.

    verify --corpus-dir <dir>
        Re-hash every file against MANIFEST.json; exit 0 clean, 1 otherwise.

Rule 10: originals are only read and hard-linked, never moved, edited or
removed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cellscan.evidence_corpus import (  # noqa: E402
    KIND_DATA,
    KIND_META,
    MANIFEST_NAME,
    MANIFEST_SCHEMA_VERSION,
    MATERIALISATION_COPY,
    MATERIALISATION_HARDLINK,
    SHA256SUMS_NAME,
    Manifest,
    ManifestRow,
    manifest_to_json,
    sha256_file,
    verify_manifest,
)

logger = logging.getLogger("evidence_corpus")

DECISIONS = [
    "Every .sigmf-data is a hard link (os.link) to the original: a copy does "
    "not fit on the host (about 19.7 GiB free against about 31 GB of IQ). "
    "Deleting either name frees no space; an in-place write through either "
    "name changes both.",
    "Every .sigmf-meta is a physical copy (shutil.copy2), never a link, "
    "because cellscan/capture/retention.py::delete_iq rewrites a meta in "
    "place and would otherwise change a shared inode.",
]
_REQUIRED_SPEC_FIELDS = (
    "capture_id", "original_data_path", "corpus_subdir", "role", "technology",
    "centre_frequency_hz", "sample_rate_hz", "evidences",
)


class BuildError(RuntimeError):
    """A build precondition failed; nothing is guessed or overwritten."""


def load_spec(path: Path) -> dict[str, Any]:
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot load spec {path}: {exc}") from exc
    if not isinstance(spec, dict) or "entries" not in spec or "sweep_id" not in spec:
        raise BuildError(f"spec {path} lacks sweep_id/entries")
    for i, entry in enumerate(spec["entries"]):
        for name in _REQUIRED_SPEC_FIELDS:
            if name not in entry:
                raise BuildError(f"spec entry {i} lacks {name!r}")
    return spec


def _original_files(spec: dict[str, Any], repo: Path) -> list[tuple[dict[str, Any], str, Path]]:
    """(entry, kind, absolute original path) for every data and meta file."""
    out = []
    for entry in spec["entries"]:
        data = repo / entry["original_data_path"]
        out.append((entry, KIND_DATA, data))
        out.append((entry, KIND_META, data.with_suffix(".sigmf-meta")))
    return out


def _rel(path: Path, repo: Path) -> str:
    return path.relative_to(repo).as_posix()


def hash_originals(spec: dict[str, Any], out: Path, repo: Path = REPO_ROOT) -> int:
    lines: list[str] = []
    sizes = ["path\tbytes\tinode\tnlink\tmtime_ns"]
    for _entry, _kind, path in _original_files(spec, repo):
        if not path.is_file():
            raise BuildError(f"original missing: {path}")
        st = path.stat()
        lines.append(f"{sha256_file(path)}  {_rel(path, repo)}")
        sizes.append(f"{_rel(path, repo)}\t{st.st_size}\t{st.st_ino}\t{st.st_nlink}\t{st.st_mtime_ns}")
        logger.info("hashed %s", _rel(path, repo))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sizes_path = out.with_name(out.stem + ".sizes.tsv")
    sizes_path.write_text("\n".join(sizes) + "\n", encoding="utf-8")
    logger.info("wrote %s and %s (%d files)", out, sizes_path, len(lines))
    return len(lines)


def _same_content(a: Path, b: Path) -> bool:
    return a.stat().st_size == b.stat().st_size and sha256_file(a) == sha256_file(b)


def _materialise(src: Path, dst: Path, kind: str) -> None:
    """Create dst from src, or accept an already-correct dst; never overwrite."""
    if dst.exists() or dst.is_symlink():
        if kind == KIND_DATA:
            if dst.is_file() and not dst.is_symlink() and os.path.samefile(src, dst):
                return
            raise BuildError(f"{dst} exists and is not a hard link to {src}")
        if (dst.is_file() and not dst.is_symlink() and not os.path.samefile(src, dst)
                and _same_content(src, dst)):
            return
        raise BuildError(f"{dst} exists and is not an independent copy of {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if kind == KIND_DATA:
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def build(spec: dict[str, Any], corpus_dir: Path, repo: Path = REPO_ROOT) -> Manifest:
    sweep_id = spec["sweep_id"]
    _check_against_meta(spec, repo)
    rows: list[ManifestRow] = []
    for entry, kind, original in _original_files(spec, repo):
        if not original.is_file():
            raise BuildError(f"original missing: {original}")
        dst = corpus_dir / entry["corpus_subdir"] / original.name
        _materialise(original, dst, kind)
        rows.append(ManifestRow(
            sha256=sha256_file(dst),
            bytes=dst.stat().st_size,
            corpus_path=dst.relative_to(corpus_dir).as_posix(),
            original_path=_rel(original, repo),
            sweep_id=sweep_id,
            capture_id=entry["capture_id"],
            kind=kind,
            materialisation=MATERIALISATION_HARDLINK if kind == KIND_DATA else MATERIALISATION_COPY,
            role=entry["role"],
            technology=entry["technology"],
            centre_frequency_hz=entry["centre_frequency_hz"],
            sample_rate_hz=entry["sample_rate_hz"],
            evidences=entry["evidences"],
            covered_span_hz=entry.get("covered_span_hz"),
        ))
        logger.info("%s %s", kind, dst.relative_to(corpus_dir))
    rows.sort(key=lambda r: r.corpus_path)
    per_role: dict[str, dict[str, int]] = {}
    for r in rows:
        slot = per_role.setdefault(r.role, {"files": 0, "bytes": 0})
        slot["files"] += 1
        slot["bytes"] += r.bytes
    manifest = Manifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        sweep_id=sweep_id,
        created_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        decisions=DECISIONS,
        totals={
            "files": len(rows),
            "captures": len(spec["entries"]),
            "bytes": sum(r.bytes for r in rows),
            "per_role": per_role,
        },
        rows=rows,
    )
    (corpus_dir / MANIFEST_NAME).write_text(manifest_to_json(manifest), encoding="utf-8")
    (corpus_dir / SHA256SUMS_NAME).write_text(
        "".join(f"{r.sha256}  {r.corpus_path}\n" for r in rows), encoding="utf-8")
    return manifest


def _check_against_meta(spec: dict[str, Any], repo: Path) -> None:
    """The spec's frequency and rate must equal what the .sigmf-meta says."""
    for entry in spec["entries"]:
        meta_path = (repo / entry["original_data_path"]).with_suffix(".sigmf-meta")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        freq = meta["captures"][0]["core:frequency"]
        rate = meta["global"]["core:sample_rate"]
        if freq != entry["centre_frequency_hz"] or rate != entry["sample_rate_hz"]:
            raise BuildError(
                f"{entry['capture_id']}: spec freq/rate {entry['centre_frequency_hz']}/"
                f"{entry['sample_rate_hz']} disagree with meta {freq}/{rate}"
            )


def cmd_verify(corpus_dir: Path) -> int:
    problems = verify_manifest(corpus_dir)
    if problems:
        for p in problems:
            logger.error("%s", p)
        logger.error("VERIFY FAILED: %d problem(s) in %s", len(problems), corpus_dir)
        return 1
    logger.info("VERIFY OK: %s", corpus_dir)
    return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash-originals")
    h.add_argument("--spec", type=Path, required=True)
    h.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--spec", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--corpus-dir", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "verify":
            return cmd_verify(args.corpus_dir)
        spec = load_spec(args.spec)
        if args.cmd == "hash-originals":
            hash_originals(spec, args.out)
        else:
            build(spec, args.spec.resolve().parent)
    except BuildError as exc:
        logger.error("ERROR: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
