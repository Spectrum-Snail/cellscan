# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capture backend selection without hardware or saved capture fixtures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cellscan.capture import registry


def test_import_does_not_load_backends():
    subprocess.run(
        [sys.executable, "-c", """
import sys
import cellscan.capture.registry
assert 'cellscan.capture.ota_runner' not in sys.modules
assert 'cellscan.capture.persistent_runner' not in sys.modules
"""],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


@pytest.mark.requires_ota_backend
def test_default_backend(monkeypatch):
    monkeypatch.delenv("CELLSCAN_CAPTURE_BACKEND", raising=False)
    assert registry.DEFAULT_BACKEND == "ota"
    assert registry.default_backend() == "ota"
    assert registry.available_backends() == ("ota", "file", "uhd")
    monkeypatch.setenv("CELLSCAN_CAPTURE_BACKEND", "alternative")
    assert registry.default_backend() == "alternative"


@pytest.mark.parametrize("session", [False, True])
@pytest.mark.requires_ota_backend
def test_selected_class_and_arguments(monkeypatch, session):
    calls = []
    instance = object()
    token = object()

    def construct(**kwargs):
        calls.append(kwargs)
        return instance

    def import_module(name):
        assert name == (
            "cellscan.capture.persistent_runner" if session else "cellscan.capture.ota_runner"
        )
        return SimpleNamespace(OtaCapturer=construct, PersistentOtaCapturer=construct)

    monkeypatch.setattr(registry.importlib, "import_module", import_module)
    # An explicit backend overrides the environment.
    monkeypatch.setenv("CELLSCAN_CAPTURE_BACKEND", "unknown")
    factory = registry.open_session if session else registry.open_capturer
    assert factory("ota", binary_path=token, extra=42) is instance
    assert calls == [{"binary_path": token, "extra": 42}]


@pytest.mark.parametrize("factory", [registry.open_capturer, registry.open_session])
@pytest.mark.parametrize("explicit", [False, True])
def test_unknown_backend_does_not_import(monkeypatch, factory, explicit):
    def unexpected_import(name):
        pytest.fail(f"unexpected backend import: {name}")

    monkeypatch.setattr(registry.importlib, "import_module", unexpected_import)
    monkeypatch.setenv("CELLSCAN_CAPTURE_BACKEND", "missing")
    with pytest.raises(ValueError) as exc:
        factory("missing" if explicit else None)
    assert "missing" in str(exc.value)
    assert str(registry.available_backends()) in str(exc.value)


@pytest.mark.requires_ota_backend
def test_default_factories_and_compatibility(monkeypatch, tmp_path):
    from cellscan.capture.base import CaptureError, CaptureRejected
    from cellscan.capture.gate import rejection_reasons
    from cellscan.capture.ota_runner import (
        CaptureRejected as LegacyRejected,
        OtaCaptureError,
        OtaCapturer,
        rejection_reasons as legacy_reasons,
    )
    from cellscan.capture.persistent_runner import PersistentOtaCapturer

    monkeypatch.delenv("CELLSCAN_CAPTURE_BACKEND", raising=False)
    assert OtaCaptureError is CaptureError
    assert LegacyRejected is CaptureRejected
    assert legacy_reasons is rejection_reasons
    capturer = registry.open_capturer(binary_path=tmp_path / "fake")
    assert isinstance(capturer, OtaCapturer)
    assert capturer.binary_path == tmp_path / "fake"
    session = registry.open_session(
        technology="lte", session_id="test", location_id="test", band="3",
        antenna="default", environment="indoor", output_root=tmp_path,
        sample_rate_hz=1.92e6, bandwidth_hz=1.4e6, gain_db=42.0, duration_s=1.0,
        binary_path=tmp_path / "fake",
    )
    assert isinstance(session, PersistentOtaCapturer)
    assert session._proc is None
    assert session.binary_path == tmp_path / "fake"


def test_uhd_session_selection_is_lazy(monkeypatch):
    calls = []
    token = object()

    def import_module(name):
        calls.append(name)
        return SimpleNamespace(UhdSession=lambda **kwargs: (token, kwargs))

    monkeypatch.setattr(registry.importlib, "import_module", import_module)
    assert registry.open_session("uhd", technology="lte") == (token, {"technology": "lte"})
    assert calls == ["cellscan.capture.uhd_session"]


def test_without_ota(monkeypatch):
    find_spec = registry.importlib.util.find_spec
    monkeypatch.setattr(
        registry.importlib.util, "find_spec",
        lambda name: None if name == "cellscan.capture.ota_runner" else find_spec(name),
    )
    monkeypatch.delenv("CELLSCAN_CAPTURE_BACKEND", raising=False)
    assert registry.available_backends() == ("file", "uhd")
    with pytest.raises(ValueError, match="no default capture backend") as exc:
        registry.default_backend()
    assert "uhd" in str(exc.value) and "file" in str(exc.value)
    with pytest.raises(ValueError, match="unknown capture backend"):
        registry.open_capturer("ota")
    monkeypatch.setenv("CELLSCAN_CAPTURE_BACKEND", "uhd")
    assert registry.default_backend() == "uhd"


@pytest.mark.parametrize("backend", [None, "uhd", "file"])
def test_import_without_private_modules(tmp_path, monkeypatch, backend):
    import os
    import shutil

    root = Path(__file__).resolve().parents[1]
    for package in ("cellscan", "tools"):
        shutil.copytree(root / package, tmp_path / package, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("ota_runner", "ota_capabilities", "persistent_runner"):
        (tmp_path / "cellscan" / "capture" / f"{name}.py").unlink(missing_ok=True)
    (tmp_path / "tools" / "check_install_ota.py").unlink(missing_ok=True)
    monkeypatch.delenv("CELLSCAN_CAPTURE_BACKEND", raising=False)
    if backend is not None:
        monkeypatch.setenv("CELLSCAN_CAPTURE_BACKEND", backend)
    result = subprocess.run(
        [sys.executable, "-c", """
import cellscan.cli, cellscan.capture.registry, cellscan.capture.uhd_session, cellscan.survey.thermal
import tools.check_install
assert tools.check_install.private_checks() is None
assert tools.check_install.binary_specs()
assert cellscan.capture.registry.capture_process_names() == ()
import tools.survey_terminated_iq, tools.wcdma_stage_a_investigate
import tools.survey_dispatch_capture, tools.survey_classify_capture, tools.survey_sweep
import os
from cellscan.survey.targeted import passband_hz
if "CELLSCAN_CAPTURE_BACKEND" not in os.environ:
    # No backend at all: the file-input path must still resolve its limits.
    assert cellscan.capture.registry.configured_device_capabilities().name == "file"
    assert passband_hz(30.72e6) == 30.72e6
"""],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_capture_process_names_union(monkeypatch):
    monkeypatch.setattr(registry, "available_backends", lambda: ("first", "second"))
    capabilities = {
        "first": SimpleNamespace(capture_process_names=("capture-a", "shared")),
        "second": SimpleNamespace(capture_process_names=("shared", "capture-b")),
    }
    monkeypatch.setattr(registry, "device_capabilities", capabilities.__getitem__)
    assert registry.capture_process_names() == ("capture-a", "shared", "capture-b")
