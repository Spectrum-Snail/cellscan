# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device capability data: OTA values are the historical literals."""

from __future__ import annotations

import subprocess
import sys

import pytest

from cellscan.capture.registry import device_capabilities


@pytest.mark.requires_ota_backend
def test_ota_values_match_historical_literals() -> None:
    caps = device_capabilities("ota")
    assert caps.tune_low_hz == 9_000
    assert caps.tune_high_hz == 6_000_000_000
    assert caps.survey_sample_rate_hz == 61_440_000.0
    assert caps.useful_bandwidth_fraction == 49.2 / 61.44
    assert caps.clock_spur_fundamental_hz == 15_360_000.0
    assert caps.required_receiver_mode == "raw"
    assert caps.legal_sample_rates_hz == (
        1_920_000.0, 3_840_000.0, 7_680_000.0, 15_360_000.0, 30_720_000.0, 61_440_000.0,
    )
    assert caps.gain_db() == 42.0
    assert caps.gain_db("lte") == 42.0
    assert caps.gain_db("gsm") == 18.0
    assert caps.gain_db("nr") == 42.0
    assert caps.gain_db("unlisted") == 42.0


@pytest.mark.requires_ota_backend
def test_module_level_names_unchanged() -> None:
    from cellscan.cli import _DEFAULT_GAIN_DB, _DEFAULT_GSM_GAIN_DB, _DEFAULT_NR_GAIN_DB
    from cellscan.model.nr_constants import DEVICE_TUNE_HIGH_HZ, DEVICE_TUNE_LOW_HZ
    from cellscan.survey.band_plan import (
        SURVEY_SAMPLE_RATE_HZ, TILE_PASSBAND_HZ, USEFUL_BANDWIDTH_FRACTION,
    )
    from cellscan.survey.occupancy import CLOCK_SPUR_FUNDAMENTAL_HZ

    assert (_DEFAULT_GAIN_DB, _DEFAULT_GSM_GAIN_DB, _DEFAULT_NR_GAIN_DB) == (42.0, 18.0, 42.0)
    assert (DEVICE_TUNE_LOW_HZ, DEVICE_TUNE_HIGH_HZ) == (9_000, 6_000_000_000)
    assert SURVEY_SAMPLE_RATE_HZ == 61_440_000.0
    assert USEFUL_BANDWIDTH_FRACTION == 49.2 / 61.44
    assert TILE_PASSBAND_HZ == 49_200_000.0
    assert CLOCK_SPUR_FUNDAMENTAL_HZ == 15_360_000.0


@pytest.mark.requires_ota_backend
def test_gain_table_is_read_only() -> None:
    with pytest.raises(TypeError):
        device_capabilities("ota").default_gain_db["lte"] = 1.0  # type: ignore[index]


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError):
        device_capabilities("nonexistent")


def test_band_plan_import_does_not_load_ota_runner() -> None:
    code = (
        "import sys, cellscan.survey.band_plan; "
        "sys.exit(1 if 'cellscan.capture.ota_runner' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.requires_ota_backend
def test_file_capabilities_and_recording_flag() -> None:
    caps = device_capabilities("file")
    assert caps.name == "file"
    assert (caps.tune_low_hz, caps.tune_high_hz) == (0, 300_000_000_000)
    assert caps.survey_sample_rate_hz == 0.0
    assert caps.useful_bandwidth_fraction == 1.0
    assert caps.legal_sample_rates_hz == ()
    assert caps.gain_db() == 0.0
    assert caps.clock_spur_fundamental_hz is None
    assert caps.required_receiver_mode is None
    assert caps.is_recording is True
    ota = device_capabilities("ota")
    assert ota.is_recording is False
    assert ota.required_receiver_mode == "raw"
