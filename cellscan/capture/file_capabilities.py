# SPDX-License-Identifier: AGPL-3.0-or-later
"""Limits of the ``file`` backend: a recorded SigMF file read from disk.

There is no receiver, so nothing here is a hardware limit. The values mean
"no constraint from a device": the plugin's declared sample rate and the
recording's own metadata decide what is acceptable. Self-contained: removing
this file and its registry entry removes the backend from the capability table.
"""

from __future__ import annotations

from cellscan.capture.capabilities import DeviceCapabilities

# No tuner: any centre frequency a recording declares is acceptable. The upper
# bound is a ceiling above any radio band the project handles (300 GHz), not a
# device figure.
_TUNE_LOW_HZ = 0
_TUNE_HIGH_HZ = 300_000_000_000

CAPABILITIES = DeviceCapabilities(
    name="file",
    tune_low_hz=_TUNE_LOW_HZ,
    tune_high_hz=_TUNE_HIGH_HZ,
    # Survey from files is not supported; 0.0 means "no survey tiles".
    survey_sample_rate_hz=0.0,
    useful_bandwidth_fraction=1.0,
    # Empty: the plugin's declared rate decides, recordings are never resampled.
    legal_sample_rates_hz=(),
    # No receiver, so no gain to apply.
    survey_rate_ladder_hz=(1.92e6, 3.84e6, 7.68e6, 15.36e6, 30.72e6, 61.44e6),
    survey_gain_ladder_db=(55.0, 45.0, 30.0),
    default_gain_db={"default": 0.0},
    clock_spur_fundamental_hz=None,
    required_receiver_mode=None,
    is_recording=True,
)
