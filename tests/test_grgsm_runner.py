# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/gsm/grgsm_runner.py.

No hardware and no real grgsm_decode: subprocess.run is monkeypatched.
Unlike cellscan/decoders/lte/srsue_runner.py, grgsm_decode exits on its own
at EOF (confirmed in the M10 spike -- exit 0, sub-second, no repeated
error), so there is no stream-until-marker/kill loop to test here; what's
under test is the command line built and the non-zero-exit/timeout ->
GrgsmDecodeError mapping.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cellscan.decoders.gsm.grgsm_runner import GrgsmDecodeError, run_grgsm_decode


class _FakeCompletedProcess:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_run_grgsm_decode_returns_stdout_on_success(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    captured = {}

    def fake_run(command, capture_output, text, timeout):
        captured["command"] = command
        captured["timeout"] = timeout
        return _FakeCompletedProcess(0, stdout="967298 1494036:  49 06 1b\n")

    monkeypatch.setattr(subprocess, "run", fake_run)

    output = run_grgsm_decode(
        data_path, 945_800_000.0, 1_920_000.0, binary="grgsm_decode"
    )
    assert output == "967298 1494036:  49 06 1b\n"

    command = captured["command"]
    assert command[0] == "grgsm_decode"
    assert "--cfile" in command
    assert str(data_path.resolve()) in command
    assert "--fc" in command
    assert command[command.index("--fc") + 1] == repr(945_800_000.0)
    assert "--samp-rate" in command
    assert command[command.index("--samp-rate") + 1] == repr(1_920_000.0)
    assert "--mode" in command
    assert command[command.index("--mode") + 1] == "BCCH"
    assert "--verbose" in command


def test_run_grgsm_decode_raises_on_nonzero_exit(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"

    def fake_run(command, capture_output, text, timeout):
        return _FakeCompletedProcess(1, stderr="RuntimeError: can't open file")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(GrgsmDecodeError, match="can't open file"):
        run_grgsm_decode(data_path, 945_800_000.0, 1_920_000.0, binary="grgsm_decode")


def test_run_grgsm_decode_raises_on_timeout(tmp_path, monkeypatch):
    data_path = tmp_path / "cap.sigmf-data"

    def fake_run(command, capture_output, text, timeout):
        raise subprocess.TimeoutExpired(cmd=command, timeout=timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(GrgsmDecodeError, match="did not finish"):
        run_grgsm_decode(
            data_path, 945_800_000.0, 1_920_000.0, timeout_s=5.0, binary="grgsm_decode"
        )


def test_default_binary_not_found_raises(monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None)
    from cellscan.decoders.gsm.grgsm_runner import default_grgsm_decode_binary

    with pytest.raises(FileNotFoundError):
        default_grgsm_decode_binary()
