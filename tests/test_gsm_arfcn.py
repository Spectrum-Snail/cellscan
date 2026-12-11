# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ARFCN <-> frequency conversion (3GPP TS 45.005 §2).

Worked channel/frequency examples follow the TS 45.005 §2 anchors.
A half-step offset exercises off-raster rejection.
"""

from __future__ import annotations

import pytest

from cellscan.model.gsm_arfcn import (
    GsmArfcnError,
    OffRasterError,
    UnknownGsmBandError,
    gsm_arfcn_to_hz,
    hz_to_gsm_arfcn,
)

# (arfcn, downlink frequency in Hz), hand-worked from TS 45.005 §2's spec-quoted
# uplink anchors (890.2 MHz at ARFCN 1, 880.2 MHz at ARFCN 975, 890.0 MHz at
# ARFCN 0, 1710.2 MHz at ARFCN 512) plus the fixed 45/95 MHz duplex spacing.
KNOWN_CHANNELS = [
    # P-GSM-900: ARFCN 1 = 935.2 MHz downlink ... ARFCN 124 = 959.8 MHz.
    (1, 935_200_000.0),
    (54, 945_800_000.0),
    (124, 959_800_000.0),
    # E-GSM-900 low extension: ARFCN 975 = 925.2 MHz ... ARFCN 1023 = 934.8 MHz.
    (975, 925_200_000.0),
    (989, 928_000_000.0),
    (1023, 934_800_000.0),
    # E-GSM-900, ARFCN 0: 935.0 MHz.
    (0, 935_000_000.0),
    # DCS-1800: ARFCN 512 = 1805.2 MHz ... ARFCN 885 = 1879.8 MHz.
    (512, 1_805_200_000.0),
    (790, 1_860_800_000.0),
    (885, 1_879_800_000.0),
]


@pytest.mark.parametrize("arfcn,freq_hz", KNOWN_CHANNELS)
def test_gsm_arfcn_to_hz(arfcn: int, freq_hz: float) -> None:
    assert gsm_arfcn_to_hz(arfcn) == freq_hz


@pytest.mark.parametrize("arfcn,freq_hz", KNOWN_CHANNELS)
def test_hz_to_gsm_arfcn(arfcn: int, freq_hz: float) -> None:
    assert hz_to_gsm_arfcn(freq_hz) == arfcn


def test_round_trip_every_arfcn_in_populated_bands() -> None:
    for arfcn in list(range(0, 125)) + list(range(975, 1024)) + list(range(512, 886)):
        freq_hz = gsm_arfcn_to_hz(arfcn)
        assert hz_to_gsm_arfcn(freq_hz) == arfcn


def test_off_raster_raises_off_raster_error() -> None:
    # 945.8 MHz +100 kHz -- half a channel off the 200 kHz raster, still
    # inside P-GSM-900's span.
    with pytest.raises(OffRasterError):
        hz_to_gsm_arfcn(945_900_000.0)


def test_unknown_band_raises_unknown_gsm_band_error() -> None:
    with pytest.raises(UnknownGsmBandError):
        hz_to_gsm_arfcn(100_000_000.0)
    with pytest.raises(UnknownGsmBandError):
        gsm_arfcn_to_hz(9999)


def test_off_raster_and_unknown_band_are_gsm_arfcn_errors() -> None:
    assert issubclass(OffRasterError, GsmArfcnError)
    assert issubclass(UnknownGsmBandError, GsmArfcnError)
