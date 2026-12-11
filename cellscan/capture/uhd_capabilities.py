# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hardware limits and declared capabilities of the UHD (USRP) capture backend.

Self-contained: removing this file and its registry entry removes the UHD backend
from the capability table.
"""

from __future__ import annotations

from cellscan.capture.capabilities import DeviceCapabilities

# Shared hardware quality thresholds; importing these never loads UHD bindings.
MAX_CLIPPING_RATIO = 0.001
MIN_RMS_DBFS = -100.0

_TUNE_LOW_HZ = 10_000_000
_TUNE_HIGH_HZ = 6_000_000_000

_LEGAL_SAMPLE_RATES_HZ = (
    25_000_000.0,
    12_500_000.0,
)

_SURVEY_SAMPLE_RATE_HZ = 25_000_000.0

# Usable fraction of the applied sample rate (analog bandwidth fraction).
# 0.8 is an unmeasured nominal figure (CAPTURE_INTERFACE_UHD.md §15).
_USEFUL_BANDWIDTH_FRACTION = 0.8

# Default receiver gain: 20.0 dB fallback. This is not a tuned value and the
# operator is expected to pass --gain explicitly (CAPTURE_INTERFACE_UHD.md §9).
_DEFAULT_GAIN_DB = {
    "default": 20.0,
}

# Set by the survey to the CPUs the session child runs on.
RADIO_CPUS_ENV = "CELLSCAN_UHD_RADIO_CPUS"

# Receiver mode required in SigMF metadata for the capture gate.
_REQUIRED_RECEIVER_MODE = "uhd_rx"

CAPABILITIES = DeviceCapabilities(
    name="uhd",
    tune_low_hz=_TUNE_LOW_HZ,
    tune_high_hz=_TUNE_HIGH_HZ,
    survey_sample_rate_hz=_SURVEY_SAMPLE_RATE_HZ,
    useful_bandwidth_fraction=_USEFUL_BANDWIDTH_FRACTION,
    legal_sample_rates_hz=_LEGAL_SAMPLE_RATES_HZ,
    survey_rate_ladder_hz=(1.92e6, 3.84e6, 7.68e6, 15.36e6, 30.72e6),
    survey_gain_ladder_db=(38.0, 30.0, 20.0, 10.0),
    default_gain_db=_DEFAULT_GAIN_DB,
    clock_spur_fundamental_hz=None,
    required_receiver_mode=_REQUIRED_RECEIVER_MODE,
    is_recording=False,
    survey_reserve_radio_cpus=True,
    survey_hardware_passband_hz=20_000_000.0,  # floor(25e6 * 0.8).
    survey_stage_e_gain_from_stage_c=True,
)
