# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixtures shared across test modules."""

from __future__ import annotations

import importlib.util
import os

# The public export has no OTA backend. Select UHD before importing modules
# that resolve device capabilities into module-level constants.
_HAS_OTA_BACKEND = importlib.util.find_spec("cellscan.capture.ota_runner") is not None
if not _HAS_OTA_BACKEND and "CELLSCAN_CAPTURE_BACKEND" not in os.environ:
    os.environ["CELLSCAN_CAPTURE_BACKEND"] = "uhd"

import pytest


def pytest_collection_modifyitems(items):
    if not _HAS_OTA_BACKEND:
        skip = pytest.mark.skip(reason="needs the private OTA capture backend")
        for item in items:
            if item.get_closest_marker("requires_ota_backend"):
                item.add_marker(skip)


@pytest.fixture
def _thermal_safety_isolated(monkeypatch):
    """docs/ARCHITECTURE.md D59: `_run_survey` now runs a power/temperature/
    disk preflight and launches a thermal guard. Those read this host's real
    sysfs (whose PL1 is 253 W), so wiring tests must not depend on them -- the
    behaviour itself is covered in tests/test_thermal_safety.py. Also keeps
    `configure_parent_environment`'s os.environ writes from leaking.

    Not autouse: tests/test_thermal_safety.py and tests/test_thermal_guard.py
    exercise the real functions. A module that drives `_run_survey` opts in
    with `pytestmark = pytest.mark.usefixtures("_thermal_safety_isolated")`."""
    import os

    from cellscan.survey import thermal

    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(
        thermal, "run_preflight",
        lambda output_dir, options, readers=None: thermal.PreflightResult(
            readings=thermal.PreflightReadings(None, None, None, None, str(output_dir))),
    )
    monkeypatch.setattr(thermal, "start_guard", lambda pid, output_dir, policy: None)


@pytest.fixture
def _lte_helper_stand_in(tmp_path, monkeypatch):
    """Use the test_cli helper-file pattern for mocked survey stages."""
    stand_in = tmp_path / "lte_cellsearch_file"
    stand_in.write_text("")
    monkeypatch.setenv("CELLSCAN_LTE_CELLSEARCH_BIN", str(stand_in))


@pytest.fixture
def sigmf_fixtures(tmp_path):
    """Recreate the small zero-IQ fixtures without modifying checked-in data."""
    import shutil
    from pathlib import Path

    source = Path(__file__).parent / "data" / "sigmf_fixtures"
    destination = tmp_path / "sigmf_fixtures"
    destination.mkdir()
    for meta in source.glob("*.sigmf-meta"):
        shutil.copyfile(meta, destination / meta.name)
    for stem, size in (
        ("interrupted_size_mismatch", 320),
        ("rejected_quality", 800),
        ("well_formed", 800),
    ):
        (destination / f"{stem}.sigmf-data").write_bytes(bytes(size))
    return destination
