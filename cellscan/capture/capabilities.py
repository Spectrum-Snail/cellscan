# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-backend device limits, as data.

Everything here is a property of the receiver hardware, not of any cellular
standard (3GPP-derived values stay in ``cellscan/model/*_constants.py``,
CLAUDE.md rule 1). A backend supplies one ``DeviceCapabilities`` instance;
consumers reach it through ``cellscan.capture.registry.device_capabilities``.

This module must stay import-light: ``cellscan.model`` and
``cellscan.survey.band_plan`` import it at module load.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class DeviceCapabilities:
    """Hardware limits of one capture backend."""

    name: str
    tune_low_hz: int
    tune_high_hz: int
    # Sample rate of the wideband survey tiles, and the usable fraction of any
    # applied sample rate (the hard ceiling on a requested bandwidth).
    survey_sample_rate_hz: float
    useful_bandwidth_fraction: float
    # Sample rates the code requests from this device.
    legal_sample_rates_hz: tuple[float, ...]
    # Delivered survey rates and descending gain attempts.
    survey_rate_ladder_hz: tuple[float, ...]
    survey_gain_ladder_db: tuple[float, ...]
    # Default receiver gain by technology key ("default" is the fallback).
    default_gain_db: Mapping[str, float]
    # Fundamental of the receiver's sample-clock spurs, or None if unknown.
    clock_spur_fundamental_hz: float | None
    # Receiver mode the backend must report in its metadata, or None. The
    # capture gate (cellscan/capture/gate.py) compares it when not None.
    required_receiver_mode: str | None
    # True when no acquisition happens through this backend (a recording read
    # from a file): capture timing and drop/stream counters cannot be proven,
    # so the gate does not require them. False for every live receiver.
    is_recording: bool = False
    survey_hardware_passband_hz: float | None = None
    survey_stage_e_gain_from_stage_c: bool = False
    # Keep the survey's CPU workers off the cores that receive the radio stream.
    survey_reserve_radio_cpus: bool = False

    # Command names belonging to this backend's capture tool.
    capture_process_names: tuple[str, ...] = ()
    # Expected model substring for the standalone metadata diagnostic.
    receiver_model_substring: str | None = None
    capture_elapsed_timing_key: str = "capture_tool_elapsed_s"

    def __post_init__(self) -> None:
        # Freeze the gain table so the shared instance cannot be mutated.
        object.__setattr__(
            self, "default_gain_db", MappingProxyType(dict(self.default_gain_db))
        )

    def gain_db(self, technology: str | None = None) -> float:
        """Default gain for ``technology``, falling back to ``"default"``."""
        if technology is not None and technology in self.default_gain_db:
            return self.default_gain_db[technology]
        return self.default_gain_db["default"]
