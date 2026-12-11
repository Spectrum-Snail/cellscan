#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Add SPDX licence comments to supported source and configuration files."""
from __future__ import annotations

import argparse
import codecs
import logging
import os
from pathlib import Path
import re
from collections.abc import Iterator

LOGGER = logging.getLogger(__name__)
HASH_SUFFIXES = {'.py', '.sh', '.bash', '.cmake', '.toml', '.yml', '.yaml'}
SLASH_SUFFIXES = {'.c', '.h', '.cc', '.cpp', '.hpp'}
ENCODING_LINE = re.compile(br'^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+')


def source_files(paths: list[Path]) -> Iterator[Path]:
    """Walk inputs once, pruning Git metadata directories."""
    seen: set[Path] = set()
    for path in paths:
        if '.git' in path.parts:
            continue
        if path.is_dir():
            candidates: list[Path] = []
            for root, directories, names in os.walk(path):
                directories[:] = sorted(name for name in directories if name != '.git')
                candidates.extend(Path(root) / name for name in sorted(names))
        elif path.is_file():
            candidates = [path]
        else:
            raise OSError(f'Input does not exist or is not a file or directory: {path}')
        for candidate in candidates:
            identity = candidate.resolve()
            if '.git' in identity.parts or identity in seen:
                continue
            seen.add(identity)
            if candidate.name == 'CMakeLists.txt' or candidate.suffix in HASH_SUFFIXES | SLASH_SUFFIXES:
                yield candidate


def with_header(data: bytes, path: Path, licence: str) -> bytes:
    """Insert a comment without decoding or normalizing existing source bytes."""
    bom = codecs.BOM_UTF8 if data.startswith(codecs.BOM_UTF8) else b''
    body = data[len(bom):]
    lines = body.splitlines(keepends=True)
    if any(b'SPDX-License-Identifier' in line for line in lines[:10]):
        return data
    match = re.search(br'\r\n|\n|\r', body)
    newline = match.group() if match else b'\n'
    position = 1 if lines and lines[0].startswith(b'#!') else 0
    if path.suffix == '.py':
        for index, line in enumerate(lines[:2]):
            if index == 1 and not re.match(br'^[ \t\f]*(?:#|[\r\n]|$)', lines[0]):
                break
            if ENCODING_LINE.match(line):
                position = max(position, index + 1)
                break
    prefix = b''.join(lines[:position])
    suffix = b''.join(lines[position:])
    comment = b'// ' if path.suffix in SLASH_SUFFIXES else b'# '
    header = comment + b'SPDX-License-Identifier: ' + licence.encode('utf-8')
    if prefix and not prefix.endswith((b'\n', b'\r')):
        prefix += newline
    # An unterminated final line stays unterminated, including a lone shebang.
    if suffix or body.endswith((b'\n', b'\r')):
        header += newline
    return bom + prefix + header + suffix


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='List missing headers without editing')
    parser.add_argument('--licence', default='AGPL-3.0-or-later')
    parser.add_argument('paths', metavar='PATH', nargs='+', type=Path)
    args = parser.parse_args(argv)
    if not args.licence.strip() or '\n' in args.licence or '\r' in args.licence:
        parser.error('--licence must be a nonempty single line')
    missing = 0
    errors = 0
    try:
        for path in source_files(args.paths):
            try:
                data = path.read_bytes()
                updated = with_header(data, path, args.licence)
                if updated == data:
                    continue
                missing += 1
                if args.check:
                    LOGGER.warning('Missing SPDX header: %s', path)
                else:
                    path.write_bytes(updated)
                    LOGGER.info('Added SPDX header: %s', path)
            except OSError as exc:
                errors += 1
                LOGGER.error('%s: %s', path, exc)
    except OSError as exc:
        errors += 1
        LOGGER.error('%s', exc)
    action = 'missing' if args.check else 'added'
    print(f'SPDX headers: {action}={missing} errors={errors}')
    return 1 if errors or (args.check and missing) else 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    raise SystemExit(main())
