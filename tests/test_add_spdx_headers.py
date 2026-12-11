# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import add_spdx_headers as spdx

HEADER = b'SPDX-License-Identifier: AGPL-3.0-or-later'


@pytest.mark.parametrize('name,comment', [
    ('module.py', b'# '), ('run.sh', b'# '), ('run.bash', b'# '),
    ('source.c', b'// '), ('source.h', b'// '), ('source.cc', b'// '),
    ('source.cpp', b'// '), ('source.hpp', b'// '),
    ('CMakeLists.txt', b'# '), ('build.cmake', b'# '),
    ('config.toml', b'# '), ('tests.yml', b'# '), ('tests.yaml', b'# '),
])
def test_comment_styles(tmp_path: Path, name: str, comment: bytes):
    path = tmp_path / name
    path.write_bytes(b'content\n')
    assert spdx.main([str(path)]) == 0
    assert path.read_bytes() == comment + HEADER + b'\ncontent\n'


@pytest.mark.parametrize('name,before,after', [
    ('run.sh', b'#!/bin/sh\necho hello\n', b'#!/bin/sh\n# ' + HEADER + b'\necho hello\n'),
    ('module.py', b'#!/usr/bin/python3\n# coding: latin-1\nvalue = "\xe9"\n',
     b'#!/usr/bin/python3\n# coding: latin-1\n# ' + HEADER + b'\nvalue = "\xe9"\n'),
    ('module.py', b'# -*- coding: utf-8 -*-\nx = 1\n',
     b'# -*- coding: utf-8 -*-\n# ' + HEADER + b'\nx = 1\n'),
    ('module.py', b'# a comment\n# coding=utf-8\nx = 1\n',
     b'# a comment\n# coding=utf-8\n# ' + HEADER + b'\nx = 1\n'),
])
def test_placement(tmp_path: Path, name: str, before: bytes, after: bytes):
    path = tmp_path / name
    path.write_bytes(before)
    assert spdx.main([str(path)]) == 0
    assert path.read_bytes() == after


@pytest.mark.parametrize('prefix', ['', '#!/usr/bin/python3\n# coding: utf-8\n'])
def test_module_docstring(tmp_path: Path, prefix: str):
    path = tmp_path / 'module.py'
    docstring = '"""Module documentation.\n\nMore details.\n"""\nx = 1\n'
    path.write_text(prefix + docstring)
    assert spdx.main([str(path)]) == 0
    assert path.read_text() == prefix + '# ' + HEADER.decode() + '\n' + docstring
    assert ast.get_docstring(ast.parse(path.read_text())) == ast.get_docstring(ast.parse(docstring))


def test_idempotency(tmp_path: Path):
    path = tmp_path / 'module.py'
    path.write_bytes(b'x = 1\n')
    assert spdx.main([str(path)]) == 0
    before = path.read_bytes()
    mtime = path.stat().st_mtime_ns
    assert spdx.main([str(path), str(tmp_path)]) == 0
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == mtime


@pytest.mark.parametrize('line', [1, 10, 11])
def test_existing_header_window(tmp_path: Path, line: int):
    path = tmp_path / 'module.py'
    before = b'# comment\n' * (line - 1) + b'# ' + HEADER + b'\n'
    path.write_bytes(before)
    assert spdx.main([str(path)]) == 0
    assert path.read_bytes() == (before if line <= 10 else b'# ' + HEADER + b'\n' + before)


def test_check_cli(tmp_path: Path):
    path = tmp_path / 'module.py'
    path.write_bytes(b'x = 1\n')
    command = [sys.executable, 'scripts/add_spdx_headers.py', '--check', str(path)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert str(path) in result.stderr
    assert path.read_bytes() == b'x = 1\n'
    assert spdx.main([str(path)]) == 0
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0
    assert 'missing=0' in result.stdout


def test_skip_unknown_and_git(tmp_path: Path):
    paths = [tmp_path / 'notes.txt', tmp_path / '.git/config.py',
             tmp_path / 'nested/.git/hooks/run.sh']
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'unchanged\n')
    supported = tmp_path / 'nested/module.py'
    supported.write_bytes(b'x = 1\n')
    assert spdx.main([str(tmp_path), str(paths[1])]) == 0
    assert supported.read_bytes().startswith(b'# ' + HEADER)
    assert all(path.read_bytes() == b'unchanged\n' for path in paths)


@pytest.mark.parametrize('newline', [b'\r\n', b'\n'])
@pytest.mark.parametrize('final_newline', [True, False])
def test_newline_preservation(tmp_path: Path, newline: bytes, final_newline: bool):
    path = tmp_path / 'run.sh'
    before = b'#!/bin/sh' + newline + b'echo hello' + (newline if final_newline else b'')
    path.write_bytes(before)
    assert spdx.main([str(path)]) == 0
    assert path.read_bytes() == b'#!/bin/sh' + newline + b'# ' + HEADER + newline + before.split(newline, 1)[1]


@pytest.mark.parametrize('mode', [0o644, 0o755, 0o750])
def test_file_modes_untouched(tmp_path: Path, mode: int):
    path = tmp_path / 'run.sh'
    path.write_bytes(b'#!/bin/sh\nexit 0\n')
    path.chmod(mode)
    assert spdx.main([str(path)]) == 0
    assert path.stat().st_mode & 0o777 == mode


def test_custom_licence(tmp_path: Path):
    path = tmp_path / 'module.py'
    path.write_bytes(b'x = 1')
    assert spdx.main(['--licence', 'MIT', str(path)]) == 0
    assert path.read_bytes() == b'# SPDX-License-Identifier: MIT\nx = 1'


@pytest.mark.parametrize('before', [b'', b'#!/bin/sh'])
def test_no_final_newline(tmp_path: Path, before: bytes):
    path = tmp_path / 'run.sh'
    path.write_bytes(before)
    assert spdx.main([str(path)]) == 0
    assert path.read_bytes() == (before + b'\n' if before else b'') + b'# ' + HEADER
