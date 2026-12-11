# SPDX-License-Identifier: AGPL-3.0-or-later
"""ARFCN <-> downlink frequency conversion per 3GPP TS 45.005 §2.

    F_downlink(n) = uplink_at_arfcn_low + spacing * (n - arfcn_low) + duplex_spacing

Exposes hz_to_gsm_arfcn() / gsm_arfcn_to_hz(), built only for the bands
present in GSM_ARFCN_BANDS (cellscan/model/gsm_constants.py). A frequency
that lands in an unpopulated band raises rather than being approximated,
mirroring cellscan/model/arfcn.py's LTE EARFCN module (CLAUDE.md rules 1
and 8): an ARFCN outside the transcribed bands is a "go and transcribe the
row" condition, not a result.

All arithmetic is done in integer hertz on the 200 kHz raster, so there is
no rounding anywhere in the chain for an on-raster frequency.
"""

from __future__ import annotations

import logging

from cellscan.model.gsm_constants import CHANNEL_SPACING_HZ, GSM_ARFCN_BANDS, GsmArfcnBand

logger = logging.getLogger(__name__)

__all__ = [
    "GsmArfcnError",
    "OffRasterError",
    "UnknownGsmBandError",
    "gsm_arfcn_to_hz",
    "hz_to_gsm_arfcn",
]


class GsmArfcnError(ValueError):
    """Base class for every GSM ARFCN conversion failure."""


class UnknownGsmBandError(GsmArfcnError):
    """The frequency or ARFCN falls in no band populated in GSM_ARFCN_BANDS.

    Covers both a genuinely out-of-band value and one belonging to a TS
    45.005 band not yet transcribed (the supported subset includes
    GSM-900 and DCS-1800 locally) -- the two are not distinguished, since
    doing so would require the untranscribed rows.
    """


class OffRasterError(GsmArfcnError):
    """The frequency does not land on the 200 kHz channel raster."""


def _to_int_hz(freq_hz: float) -> int:
    rounded = round(freq_hz)
    if abs(freq_hz - rounded) > 1e-6:
        raise GsmArfcnError(f"{freq_hz!r} Hz is not an integer number of Hz")
    return rounded


def _downlink_low_hz(band: GsmArfcnBand) -> int:
    return round(band.uplink_at_arfcn_low_hz + band.duplex_spacing_hz)


def hz_to_gsm_arfcn(freq_hz: float) -> int:
    """Downlink frequency (Hz) -> ARFCN.

    Raises OffRasterError if the frequency falls inside a populated band's
    span but isn't on the 200 kHz raster, UnknownGsmBandError if no
    populated band covers it at all.
    """
    hz = _to_int_hz(freq_hz)
    spacing = round(CHANNEL_SPACING_HZ)
    off_raster_bands: list[GsmArfcnBand] = []
    for band in GSM_ARFCN_BANDS:
        dl_low = _downlink_low_hz(band)
        dl_high = dl_low + spacing * (band.arfcn_high - band.arfcn_low)
        if not (dl_low <= hz <= dl_high):
            continue
        offset = hz - dl_low
        if offset % spacing != 0:
            off_raster_bands.append(band)
            continue
        return band.arfcn_low + offset // spacing
    if off_raster_bands:
        names = ", ".join(b.name for b in off_raster_bands)
        raise OffRasterError(
            f"{freq_hz!r} Hz falls inside {names} but is not on the "
            f"{CHANNEL_SPACING_HZ / 1e3:.0f} kHz channel raster"
        )
    raise UnknownGsmBandError(
        f"{freq_hz!r} Hz is not in any populated GSM band: "
        f"{sorted({b.name for b in GSM_ARFCN_BANDS})}"
    )


def gsm_arfcn_to_hz(arfcn: int, band_name: str | None = None) -> float:
    """ARFCN -> downlink frequency (Hz).

    `band_name` disambiguates in principle (mirrors arfcn.py's earfcn_to_hz
    band= parameter); in GSM_ARFCN_BANDS today only ARFCN 0 is claimed by
    more than zero bands and only one row claims it, so the ambiguity is
    latent rather than active.
    """
    candidates = [
        band for band in GSM_ARFCN_BANDS
        if band.arfcn_low <= arfcn <= band.arfcn_high
        and (band_name is None or band.name == band_name)
    ]
    if not candidates:
        raise UnknownGsmBandError(
            f"ARFCN {arfcn} is not in any populated GSM band"
            + (f" named {band_name!r}" if band_name else "")
            + f": {sorted({b.name for b in GSM_ARFCN_BANDS})}"
        )
    band = candidates[0]
    spacing = round(CHANNEL_SPACING_HZ)
    return float(_downlink_low_hz(band) + spacing * (arfcn - band.arfcn_low))
