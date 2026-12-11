# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/lte/srsue_runner.py.

No hardware: subprocess.Popen is monkeypatched with a fake process object
that yields scripted stdout lines. What's under test is D18's stop condition
(kill as soon as Found Cell + Found PLMN are both seen, or on timeout) and
D17's template rendering, not real srsue behaviour.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

import cellscan.decoders.lte.srsue_runner as runner_module
from cellscan.decoders.lte.srsue_runner import render_ue_conf, run_srsue


def test_render_ue_conf_writes_expected_content(tmp_path):
    template = tmp_path / "template.conf"
    template.write_text("[log]\nall_level = warning\n")
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    rendered = render_ue_conf(dest_dir, template_path=template)
    assert rendered.read_text() == template.read_text()
    assert rendered.parent == dest_dir


class _FakeStdout:
    """Feeds scripted lines to iter(readline, ""), then raises if over-read."""

    def __init__(self, lines: list[str], hang_after: bool = False) -> None:
        self._lines = list(lines)
        self._hang_after = hang_after

    def readline(self) -> str:
        if self._lines:
            return self._lines.pop(0)
        if self._hang_after:
            # Simulate the real EOF-hang (D13): block "forever" from the
            # reader thread's point of view. The test's timeout is short, so
            # this just needs to outlast it.
            time.sleep(5.0)
            return ""
        return ""


class _FakeProcess:
    def __init__(self, lines: list[str], hang_after: bool = False) -> None:
        self.stdout = _FakeStdout(lines, hang_after=hang_after)
        self.terminated = False
        self.killed = False
        self._waited = False

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float | None = None) -> int:
        self._waited = True
        return 0


def _patch_popen(monkeypatch, fake_process: _FakeProcess) -> None:
    def fake_popen(command, stdout, stderr, text, bufsize):
        return fake_process

    monkeypatch.setattr(subprocess, "Popen", fake_popen)


def test_run_srsue_stops_after_found_cell_and_plmn(tmp_path, monkeypatch):
    lines = [
        "Opening 1 channels in RF device=file with args=...\n",
        "Found Cell:  Mode=FDD, PCI=100, PRB=75, Ports=2, CP=Normal, CFO=0.3 KHz\n",
        "Found PLMN:  Id=00107, TAC=1\n",
        "Random Access Transmission: seq=1, tti=1, ra-rnti=0x2\n",  # must not be read
    ]
    fake_process = _FakeProcess(lines)
    _patch_popen(monkeypatch, fake_process)
    monkeypatch.setattr(runner_module, "default_srsue_binary", lambda: "/fake/srsue")

    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    output = run_srsue(
        data_path, 23_040_000.0, timeout_s=5.0, binary="/fake/srsue", template_path=template
    )

    assert "Found Cell:" in output
    assert "Found PLMN:" in output
    assert "Random Access Transmission" not in output  # stopped reading before this line
    assert fake_process.terminated


def test_run_srsue_gives_up_after_timeout_with_no_decode(tmp_path, monkeypatch):
    fake_process = _FakeProcess([], hang_after=True)
    _patch_popen(monkeypatch, fake_process)

    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    output = run_srsue(
        data_path, 1_920_000.0, timeout_s=0.2, binary="/fake/srsue", template_path=template
    )

    assert output == ""
    assert fake_process.terminated


def test_run_srsue_device_args_include_resolved_path_and_rate(tmp_path, monkeypatch):
    captured_command = {}

    def fake_popen(command, stdout, stderr, text, bufsize):
        captured_command["command"] = command
        return _FakeProcess(["Found Cell:  Mode=FDD, PCI=1, PRB=6, Ports=1, CP=Normal, CFO=0.0 KHz\n"])

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    run_srsue(data_path, 1_920_000.0, timeout_s=5.0, binary="/fake/srsue", template_path=template)

    command = captured_command["command"]
    assert command[0] == "/fake/srsue"
    assert "--rf.device_name" in command
    assert command[command.index("--rf.device_name") + 1] == "file"
    device_args = command[command.index("--rf.device_args") + 1]
    assert f"rx_file={data_path.resolve()}" in device_args
    assert "base_srate=1920000" in device_args
    assert command[command.index("--expert.lte_sample_rates") + 1] == "true"


def test_default_srsue_binary_raises_when_not_on_path_and_no_pinned_build(monkeypatch, tmp_path):
    monkeypatch.delenv(runner_module.ENV_SRSUE_BINARY, raising=False)
    monkeypatch.setattr(runner_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(runner_module, "_REPO_ROOT", tmp_path)  # no pinned build under it
    with pytest.raises(FileNotFoundError, match="srsue not found"):
        runner_module.default_srsue_binary()


def test_default_srsue_binary_falls_back_to_the_pinned_build(monkeypatch, tmp_path):
    monkeypatch.delenv(runner_module.ENV_SRSUE_BINARY, raising=False)
    monkeypatch.setattr(runner_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(runner_module, "_REPO_ROOT", tmp_path)
    pinned = tmp_path / runner_module.PINNED_SRSUE_RELATIVE
    pinned.parent.mkdir(parents=True)
    pinned.write_text("#!/bin/sh\n")
    assert runner_module.default_srsue_binary() == str(pinned)


def test_default_srsue_binary_prefers_path_over_the_pinned_build(monkeypatch, tmp_path):
    monkeypatch.delenv(runner_module.ENV_SRSUE_BINARY, raising=False)
    monkeypatch.setattr(runner_module.shutil, "which", lambda name: "/usr/local/bin/srsue")
    monkeypatch.setattr(runner_module, "_REPO_ROOT", tmp_path)
    pinned = tmp_path / runner_module.PINNED_SRSUE_RELATIVE
    pinned.parent.mkdir(parents=True)
    pinned.write_text("#!/bin/sh\n")
    assert runner_module.default_srsue_binary() == "/usr/local/bin/srsue"


def test_default_srsue_binary_env_override(monkeypatch, tmp_path):
    fake = tmp_path / "srsue"
    fake.write_text("#!/bin/sh\n")
    monkeypatch.setenv(runner_module.ENV_SRSUE_BINARY, str(fake))
    assert runner_module.default_srsue_binary() == str(fake)
    monkeypatch.setenv(runner_module.ENV_SRSUE_BINARY, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        runner_module.default_srsue_binary()


def test_metrics_csv_args_added_when_requested(tmp_path, monkeypatch):
    captured_command = {}

    def fake_popen(command, stdout, stderr, text, bufsize):
        captured_command["command"] = command
        return _FakeProcess(["Found Cell:  Mode=FDD, PCI=1, PRB=6, Ports=1, CP=Normal, CFO=0.0 KHz\n"])

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")
    metrics_path = tmp_path / "metrics.csv"

    run_srsue(
        data_path, 1_920_000.0, timeout_s=5.0, binary="/fake/srsue", template_path=template,
        metrics_csv_path=metrics_path, metrics_period_s=0.5,
    )

    command = captured_command["command"]
    assert command[command.index("--general.metrics_csv_enable") + 1] == "true"
    assert command[command.index("--general.metrics_csv_filename") + 1] == str(metrics_path)
    assert command[command.index("--general.metrics_period_secs") + 1] == repr(0.5)


def test_metrics_csv_path_without_period_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProcess([]))
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    with pytest.raises(ValueError, match="metrics_period_s"):
        run_srsue(
            data_path, 1_920_000.0, binary="/fake/srsue", template_path=template,
            metrics_csv_path=tmp_path / "metrics.csv",
        )


DATA = Path(__file__).parent / "data"


def test_eof_fast_fail_stops_well_short_of_full_log_or_timeout(tmp_path, monkeypatch):
    """A synthetic stream has two stop markers, followed by repeated EOF errors."""
    fixture_lines = (DATA / "srsue_sib1_decoded.log").read_text().splitlines(keepends=True)
    fake_process = _FakeProcess(fixture_lines)
    _patch_popen(monkeypatch, fake_process)
    monkeypatch.setattr(runner_module, "default_srsue_binary", lambda: "/fake/srsue")

    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    output = run_srsue(
        data_path, 23_040_000.0, timeout_s=120.0, binary="/fake/srsue", template_path=template,
        stop_markers=("Found Cell:", "Found PLMN:", '"cellIdentity"'),
    )

    assert "Found Cell:" in output
    assert "Found PLMN:" in output
    assert '"cellIdentity"' not in output  # never printed in this fixture
    assert sum("Error receiving samples" in line for line in fixture_lines) > runner_module.DEFAULT_EOF_REPEAT_COUNT
    assert output.count("Error receiving samples") == runner_module.DEFAULT_EOF_REPEAT_COUNT
    assert fake_process.terminated


def test_eof_fast_fail_survives_interleaved_companion_lines(tmp_path, monkeypatch):
    """Synthetic RRC and PHY diagnostics may separate repeated EOF errors."""
    debug_lines = (DATA / "srsue_sib1_decoded_debug.log").read_text().splitlines(keepends=True)
    eof_section = [line for line in debug_lines if line.startswith(("[PHY]", "[RRC]")) or "Error receiving samples" in line]
    # Assert that both companion diagnostics occur between retries.
    assert eof_section[3:6] == eof_section[:3]
    assert any("MEAS" in line for line in eof_section)
    assert any("Error receiving samples" in line for line in eof_section)

    fake_process = _FakeProcess(eof_section)
    _patch_popen(monkeypatch, fake_process)
    monkeypatch.setattr(runner_module, "default_srsue_binary", lambda: "/fake/srsue")

    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    output = run_srsue(
        data_path, 23_040_000.0, timeout_s=30.0, binary="/fake/srsue", template_path=template,
        stop_markers=("Found Nothing That Ever Appears",),
    )

    assert output.count("Error receiving samples") == runner_module.DEFAULT_EOF_REPEAT_COUNT
    assert fake_process.terminated


def test_eof_markers_disabled_falls_back_to_timeout(tmp_path, monkeypatch):
    lines = ["Error receiving samples\n"] * 10
    fake_process = _FakeProcess(lines, hang_after=True)
    _patch_popen(monkeypatch, fake_process)

    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    output = run_srsue(
        data_path, 1_920_000.0, timeout_s=0.3, binary="/fake/srsue", template_path=template,
        eof_markers=(),
    )

    assert output.count("Error receiving samples") == 10  # read past the would-be EOF stop
    assert fake_process.terminated


def test_no_metrics_args_when_not_requested(tmp_path, monkeypatch):
    captured_command = {}

    def fake_popen(command, stdout, stderr, text, bufsize):
        captured_command["command"] = command
        return _FakeProcess(["Found Cell:  Mode=FDD, PCI=1, PRB=6, Ports=1, CP=Normal, CFO=0.0 KHz\n"])

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    data_path = tmp_path / "cap.sigmf-data"
    data_path.write_bytes(b"\x00" * 8)
    template = tmp_path / "template.conf"
    template.write_text("[log]\n")

    run_srsue(data_path, 1_920_000.0, timeout_s=5.0, binary="/fake/srsue", template_path=template)

    assert "--general.metrics_csv_enable" not in captured_command["command"]
