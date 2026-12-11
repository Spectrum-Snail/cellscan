# SPDX-License-Identifier: AGPL-3.0-or-later
"""EARFCN <-> frequency conversion per 3GPP TS 36.101 §5.7.3.

    F_DL = F_DL_low + 0.1 * (N_DL - N_Offs-DL)      [MHz]

Exposes hz_to_earfcn() and earfcn_to_hz(), built only for the bands present in
LTE_DL_BANDS (cellscan/model/lte_constants.py). Every band absent from that
table raises rather than being approximated: an EARFCN that lands in an
unpopulated band is a "go and transcribe the row" condition, not a result
(CLAUDE.md rules 1 and 8).

All arithmetic is done in integer hertz. The raster is exactly 100 kHz and the
band edges are exact multiples of it, so an EARFCN maps to an exact frequency
with no rounding anywhere in the chain.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from cellscan.model.lte_constants import EARFCN_STEP_HZ, LTE_DL_BANDS, LteDlBand
from cellscan.model.nr_constants import (
    GSCN_3G_TO_24G_GSCN_OFFSET,
    GSCN_3G_TO_24G_ORIGIN_HZ,
    GSCN_3G_TO_24G_STEP_HZ,
    GSCN_ABOVE_24G_GSCN_OFFSET,
    GSCN_ABOVE_24G_ORIGIN_HZ,
    GSCN_ABOVE_24G_STEP_HZ,
    GSCN_MAX,
    GSCN_MIN,
    GSCN_RANGES,
    GSCN_SUB3_M_STEP_HZ,
    GSCN_SUB3_M_VALUES,
    GSCN_SUB3_N_STEP_HZ,
    NR_ARFCN_RANGES,
    NR_DL_BANDS,
    NRARFCN_MAX,
    NRARFCN_MIN,
    NrArfcnRange,
    NrDlBand,
)
from cellscan.model.wcdma_constants import (
    CHIP_RATE_CPS,
    PSC_LENGTH_CHIPS,
    UARFCN_STEP_HZ,
    UTRA_DL_BANDS,
    UtraDlBand,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AmbiguousBandError",
    "ArfcnError",
    "EarfcnMatch",
    "GscnEntry",
    "NrRasterError",
    "OffRasterError",
    "OutOfRasterRangeError",
    "UnknownBandError",
    "UarfcnMatch",
    "applicable_gscn",
    "bands_containing_hz",
    "check_uarfcn_raster",
    "earfcn_to_hz",
    "enumerate_gscn",
    "gscn_to_hz",
    "hz_to_earfcn",
    "hz_to_gscn",
    "hz_to_gscn_ceil",
    "hz_to_gscn_floor",
    "hz_to_nrarfcn",
    "hz_to_uarfcn",
    "lte_bands_overlapping_utra_dl",
    "nearest_earfcn",
    "nearest_uarfcn",
    "nrarfcn_to_hz",
    "uarfcn_to_hz",
    "utra_bands_containing_hz",
]


class ArfcnError(ValueError):
    """Base class for every EARFCN conversion failure."""


class UnknownBandError(ArfcnError):
    """The frequency or EARFCN falls in no band populated in LTE_DL_BANDS.

    This is raised both for genuinely out-of-band values and for values that
    belong to a band whose Table 5.7.3-1 row has not been transcribed yet. The
    two are not distinguished, because distinguishing them would require the
    untranscribed rows.
    """


class AmbiguousBandError(ArfcnError):
    """The frequency lies in more than one populated band; pass ``band=``.

    LTE_DL_BANDS mixes FDD and TDD rows, and several TDD operating bands
    overlap FDD downlinks and each other, so a bare frequency no longer
    identifies a band on its own everywhere. Which ranges are affected follows
    from the table — :func:`cellscan.model.lte_constants.overlapping_dl_ranges`
    computes it — and is never hard-coded here.
    """


class OffRasterError(ArfcnError):
    """The frequency is not an integer number of 100 kHz steps above F_DL_low."""


@dataclass(frozen=True)
class EarfcnMatch:
    """An EARFCN, the band it was resolved in, and how far off-raster the input was."""

    earfcn: int
    band: int
    freq_hz: float
    """Exact centre frequency of ``earfcn``, per TS 36.101 §5.7.3."""
    offset_hz: float
    """Requested frequency minus ``freq_hz``. Zero for an on-raster request."""


def _to_int_hz(freq_hz: float) -> int:
    """Normalize a caller-supplied frequency to whole hertz.

    Frequencies arrive as floats from the CLI (``--centre-freq 1800e6``).
    Sub-hertz precision is meaningless against a 100 kHz raster, so round to
    the nearest hertz and do every subsequent comparison in exact integers.
    """
    value = float(freq_hz)
    if not math.isfinite(value):
        raise ArfcnError(f"frequency must be a finite number of hertz, got {freq_hz!r}")
    return round(value)


def _populated_bands_note() -> str:
    return (
        "bands populated in LTE_DL_BANDS: "
        + ", ".join(str(b) for b in sorted(LTE_DL_BANDS))
        + " (the rest of TS 36.101 Table 5.7.3-1 is TODO(spec))"
    )


def _band_row(band: int) -> LteDlBand:
    try:
        return LTE_DL_BANDS[band]
    except KeyError:
        raise UnknownBandError(
            f"band {band} has no transcribed downlink row — {_populated_bands_note()}"
        ) from None


def bands_containing_hz(freq_hz: float) -> list[int]:
    """Populated bands whose downlink channel range covers ``freq_hz``.

    A band covers frequencies from F_DL_low up to and including the centre of
    its highest EARFCN, which is one raster step below F_DL_high.
    """
    hz = _to_int_hz(freq_hz)
    return [
        band
        for band, row in sorted(LTE_DL_BANDS.items())
        if row.f_dl_low_hz <= hz <= row.f_dl_highest_channel_hz
    ]


def _resolve_band(hz: int, band: int | None, tolerance_hz: int = 0) -> LteDlBand:
    """Find the band row for ``hz``, allowing ``tolerance_hz`` past either edge.

    The tolerance exists for :func:`nearest_earfcn`: a frequency up to half a
    raster step outside the outermost channels still snaps to a real channel.
    """
    if band is not None:
        row = _band_row(band)
        if not (
            row.f_dl_low_hz - tolerance_hz
            <= hz
            <= row.f_dl_highest_channel_hz + tolerance_hz
        ):
            raise UnknownBandError(
                f"{hz} Hz is outside the downlink of band {band} "
                f"({row.f_dl_low_hz}-{row.f_dl_highest_channel_hz} Hz, "
                f"F_DL_high {row.f_dl_high_hz} Hz)"
            )
        return row

    candidates = [
        b
        for b, row in sorted(LTE_DL_BANDS.items())
        if row.f_dl_low_hz - tolerance_hz
        <= hz
        <= row.f_dl_highest_channel_hz + tolerance_hz
    ]
    if not candidates:
        raise UnknownBandError(
            f"{hz} Hz is not in the downlink of any known band — "
            f"{_populated_bands_note()}"
        )
    if len(candidates) > 1:
        described = ", ".join(
            f"{b} ({LTE_DL_BANDS[b].duplex.value}, "
            f"{LTE_DL_BANDS[b].f_dl_low_hz}-{LTE_DL_BANDS[b].f_dl_high_hz} Hz)"
            for b in candidates
        )
        raise AmbiguousBandError(
            f"{hz} Hz is in the downlink of bands {candidates}; "
            f"pass band= to disambiguate — candidates: {described}"
        )
    return LTE_DL_BANDS[candidates[0]]


def hz_to_earfcn(freq_hz: float, band: int | None = None) -> int:
    """Convert a downlink centre frequency to its EARFCN.

    Inverse of TS 36.101 §5.7.3. ``band`` is **required** for any frequency
    that falls in more than one transcribed band — the overlaps follow from
    LTE_DL_BANDS and are reported by
    :func:`cellscan.model.lte_constants.overlapping_dl_ranges` — and optional
    everywhere else, where it still serves to assert which band you expect.
    Omitting it inside an overlap raises AmbiguousBandError naming the
    candidates rather than picking one.

    Raises OffRasterError if the frequency is not exactly on the 100 kHz
    raster — an operator-typed frequency read off the spectrum application display often is
    not. Use :func:`nearest_earfcn` when snapping is acceptable and the
    residual offset should be reported rather than rejected.
    """
    hz = _to_int_hz(freq_hz)
    row = _resolve_band(hz, band)

    delta_hz = hz - row.f_dl_low_hz
    remainder = delta_hz % EARFCN_STEP_HZ
    if remainder:
        low = row.n_offs_dl + delta_hz // EARFCN_STEP_HZ
        raise OffRasterError(
            f"{hz} Hz is {remainder} Hz above EARFCN {low} and is not on the "
            f"{EARFCN_STEP_HZ} Hz raster of band {row.band}; the neighbouring "
            f"channels are {low} and {low + 1}"
        )

    earfcn = row.n_offs_dl + delta_hz // EARFCN_STEP_HZ
    logger.debug("hz_to_earfcn: %d Hz -> EARFCN %d (band %d)", hz, earfcn, row.band)
    return earfcn


def earfcn_to_hz(earfcn: int, band: int | None = None) -> float:
    """Convert a downlink EARFCN to its centre frequency in hertz.

    TS 36.101 §5.7.3 directly. ``band`` is optional: the ranges of N_DL do not
    overlap between bands, so an EARFCN identifies its band on its own — but
    only among populated bands, which is why an unrecognised EARFCN raises
    UnknownBandError rather than being extrapolated.
    """
    if isinstance(earfcn, bool) or not isinstance(earfcn, int):
        raise ArfcnError(f"EARFCN must be an int, got {earfcn!r}")

    if band is not None:
        row = _band_row(band)
        if not (row.n_dl_min <= earfcn <= row.n_dl_max):
            raise UnknownBandError(
                f"EARFCN {earfcn} is outside the N_DL range of band {band} "
                f"({row.n_dl_min}-{row.n_dl_max})"
            )
    else:
        matches = [
            r for r in LTE_DL_BANDS.values() if r.n_dl_min <= earfcn <= r.n_dl_max
        ]
        if not matches:
            raise UnknownBandError(
                f"EARFCN {earfcn} is in no known N_DL range — {_populated_bands_note()}"
            )
        if len(matches) > 1:  # pragma: no cover — Table 5.7.3-1 N_DL ranges are disjoint
            raise AmbiguousBandError(
                f"EARFCN {earfcn} is in bands {[r.band for r in matches]}; "
                "pass band= to disambiguate"
            )
        row = matches[0]

    hz = row.f_dl_low_hz + EARFCN_STEP_HZ * (earfcn - row.n_offs_dl)
    logger.debug("earfcn_to_hz: EARFCN %d (band %d) -> %d Hz", earfcn, row.band, hz)
    return float(hz)


def nearest_earfcn(freq_hz: float, band: int | None = None) -> EarfcnMatch:
    """Snap an off-raster frequency to the closest EARFCN and report the offset.

    For the operator path: the centre frequency is read visually off
    the vendor's spectrum application, so it can miss the raster by a few kilohertz. The snap is
    never silent — the caller gets ``offset_hz`` and is expected to log it, so
    a 40 kHz misread stays visible instead of being rounded away.

    Ties (exactly 50 kHz between two channels) round to the lower EARFCN.

    ``band`` is subject to the same rule as :func:`hz_to_earfcn` — required
    inside an overlap — and the half-step tolerance widens each band slightly,
    so a frequency just outside an overlap can be ambiguous here while being
    unambiguous there.
    """
    hz = _to_int_hz(freq_hz)
    row = _resolve_band(hz, band, tolerance_hz=EARFCN_STEP_HZ // 2)

    delta_hz = hz - row.f_dl_low_hz
    steps = (delta_hz + EARFCN_STEP_HZ // 2) // EARFCN_STEP_HZ
    if (delta_hz + EARFCN_STEP_HZ // 2) % EARFCN_STEP_HZ == 0:
        steps -= 1  # exact half-step: round down, not away from zero
    # Clamp into the band: the tolerance above admits frequencies up to half a
    # step outside the outermost channels.
    steps = min(max(steps, 0), row.n_dl_max - row.n_dl_min)

    earfcn = row.n_offs_dl + steps
    exact_hz = row.f_dl_low_hz + EARFCN_STEP_HZ * steps
    offset_hz = hz - exact_hz
    if offset_hz:
        logger.debug(
            "nearest_earfcn: %d Hz snapped to EARFCN %d (%d Hz), offset %+d Hz",
            hz,
            earfcn,
            exact_hz,
            offset_hz,
        )
    return EarfcnMatch(
        earfcn=earfcn,
        band=row.band,
        freq_hz=float(exact_hz),
        offset_hz=float(offset_hz),
    )


# ---------------------------------------------------------------------------
# UARFCN — UTRA FDD, 3GPP TS 25.101 §5.4.3 (formula) and §5.4.4 (ranges)
# ---------------------------------------------------------------------------
#
#     N_D = 5 * (F_DL - F_DL_Offset)      [MHz]
#
# The same shape as the EARFCN arithmetic above and the same discipline: exact
# integer hertz throughout, every band absent from UTRA_DL_BANDS raises rather
# than being approximated, and an ambiguous frequency demands band= rather than
# picking a candidate.
#


@dataclass(frozen=True)
class UarfcnMatch:
    """A UARFCN, the band it was resolved in, and how far off-raster the input was."""

    uarfcn: int
    band: int
    freq_hz: float
    """Exact centre frequency of ``uarfcn``, per TS 25.101 §5.4.3."""
    offset_hz: float
    """Requested frequency minus ``freq_hz``. Zero for an on-raster request."""

    @property
    def on_raster(self) -> bool:
        return self.offset_hz == 0.0

    def coherent_loss_db(self, window_chips: int = PSC_LENGTH_CHIPS) -> float:
        """Coherent correlation loss this offset costs over ``window_chips``.

        The detector in ``tools/wcdma_spike.py`` integrates the PSC coherently
        over 256 chips, so an uncorrected offset Δf attenuates the peak by
        ``|sinc(Δf · T)|`` with ``T = window_chips / 3.84 Mcps``. Reported in dB
        (negative = loss) so an off-raster warning can say how much it costs
        rather than only that it exists. Returns -inf at an exact sinc null.
        """
        t_s = window_chips / CHIP_RATE_CPS
        gain = abs(float(np.sinc(self.offset_hz * t_s)))
        if gain == 0.0:
            return float("-inf")
        return float(20.0 * math.log10(gain))


def _utra_populated_bands_note() -> str:
    return (
        "UTRA bands populated in UTRA_DL_BANDS: "
        + ", ".join(str(b) for b in sorted(UTRA_DL_BANDS))
        + " (the rest of TS 25.101 Table 5.1/5.2 is TODO(spec))"
    )


def _utra_band_row(band: int) -> UtraDlBand:
    try:
        return UTRA_DL_BANDS[band]
    except KeyError:
        raise UnknownBandError(
            f"UTRA band {band} has no transcribed downlink row — "
            f"{_utra_populated_bands_note()}"
        ) from None


def utra_bands_containing_hz(freq_hz: float) -> list[int]:
    """Populated UTRA bands whose downlink carrier range covers ``freq_hz``.

    Unlike the LTE table, TS 25.101 Table 5.1's F_DL_low and F_DL_high *are*
    channel centres (the lowest and highest assignable carrier), so the range
    is inclusive at both ends and there is no "one step below F_DL_high"
    correction to make.
    """
    hz = _to_int_hz(freq_hz)
    return [
        band
        for band, row in sorted(UTRA_DL_BANDS.items())
        if row.f_dl_low_hz <= hz <= row.f_dl_high_hz
    ]


def _resolve_utra_band(hz: int, band: int | None, tolerance_hz: int = 0) -> UtraDlBand:
    """UTRA counterpart of :func:`_resolve_band`, same M1b overlap discipline.

    Bands 1 and 8 do not overlap each other, so band= is optional today. It is
    still enforced generically rather than being skipped, because the UTRA
    table has *worse* overlaps waiting in it than the LTE one: TS 25.101
    Table 5.1 gives band X the downlink range 2112.4–2167.6 MHz, identical to
    band I, and band IX's 1847.4–1877.4 MHz sits inside band III's. The first
    time either is transcribed, a bare 2.1 GHz frequency stops identifying a
    band — which can occur for LTE.
    """
    if band is not None:
        row = _utra_band_row(band)
        if not (
            row.f_dl_low_hz - tolerance_hz <= hz <= row.f_dl_high_hz + tolerance_hz
        ):
            raise UnknownBandError(
                f"{hz} Hz is outside the downlink of UTRA band {band} "
                f"({row.f_dl_low_hz}-{row.f_dl_high_hz} Hz)"
            )
        return row

    candidates = [
        b
        for b, row in sorted(UTRA_DL_BANDS.items())
        if row.f_dl_low_hz - tolerance_hz <= hz <= row.f_dl_high_hz + tolerance_hz
    ]
    if not candidates:
        raise UnknownBandError(
            f"{hz} Hz is not in the downlink of any known UTRA band — "
            f"{_utra_populated_bands_note()}"
        )
    if len(candidates) > 1:  # pragma: no cover — bands 1 and 8 are disjoint
        described = ", ".join(
            f"{b} ({UTRA_DL_BANDS[b].f_dl_low_hz}-{UTRA_DL_BANDS[b].f_dl_high_hz} Hz)"
            for b in candidates
        )
        raise AmbiguousBandError(
            f"{hz} Hz is in the downlink of UTRA bands {candidates}; "
            f"pass band= to disambiguate — candidates: {described}"
        )
    return UTRA_DL_BANDS[candidates[0]]


def hz_to_uarfcn(freq_hz: float, band: int | None = None) -> int:
    """Convert a UTRA FDD downlink centre frequency to its UARFCN.

    TS 25.101 §5.4.3 inverted. ``band`` follows the same rule as
    :func:`hz_to_earfcn`: required wherever the populated table is ambiguous,
    otherwise an optional assertion of the band expected.

    Raises OffRasterError if the frequency is not an exact multiple of the
    200 kHz raster (TS 25.101 §5.4.2). Catalogue centres frequently are not —
    use :func:`nearest_uarfcn` when snapping is acceptable and the residual
    offset should be reported rather than rejected.
    """
    hz = _to_int_hz(freq_hz)
    row = _resolve_utra_band(hz, band)

    delta_hz = hz - row.f_dl_offset_hz
    remainder = delta_hz % UARFCN_STEP_HZ
    if remainder:
        low = delta_hz // UARFCN_STEP_HZ
        raise OffRasterError(
            f"{hz} Hz is {remainder} Hz above UARFCN {low} and is not on the "
            f"{UARFCN_STEP_HZ} Hz UTRA channel raster (TS 25.101 §5.4.2); the "
            f"neighbouring channels are {low} ({row.f_dl_offset_hz + low * UARFCN_STEP_HZ} Hz) "
            f"and {low + 1} ({row.f_dl_offset_hz + (low + 1) * UARFCN_STEP_HZ} Hz)"
        )

    uarfcn = delta_hz // UARFCN_STEP_HZ
    if not (row.n_dl_min <= uarfcn <= row.n_dl_max):  # pragma: no cover — edges checked
        raise UnknownBandError(
            f"{hz} Hz maps to UARFCN {uarfcn}, outside band {row.band}'s "
            f"assigned range {row.n_dl_min}-{row.n_dl_max} (TS 25.101 Table 5.2)"
        )
    logger.debug("hz_to_uarfcn: %d Hz -> UARFCN %d (UTRA band %d)", hz, uarfcn, row.band)
    return uarfcn


def uarfcn_to_hz(uarfcn: int, band: int | None = None) -> float:
    """Convert a UTRA FDD downlink UARFCN to its centre frequency in hertz.

    TS 25.101 §5.4.3 directly. ``band`` is optional among the populated bands,
    whose N_D ranges are disjoint; an unrecognised UARFCN raises rather than
    being extrapolated, because the formula offset is per-band and there is no
    band-independent mapping to fall back on.
    """
    if isinstance(uarfcn, bool) or not isinstance(uarfcn, int):
        raise ArfcnError(f"UARFCN must be an int, got {uarfcn!r}")

    if band is not None:
        row = _utra_band_row(band)
        if not (row.n_dl_min <= uarfcn <= row.n_dl_max):
            raise UnknownBandError(
                f"UARFCN {uarfcn} is outside the N_D range of UTRA band {band} "
                f"({row.n_dl_min}-{row.n_dl_max})"
            )
    else:
        matches = [
            r for r in UTRA_DL_BANDS.values() if r.n_dl_min <= uarfcn <= r.n_dl_max
        ]
        if not matches:
            raise UnknownBandError(
                f"UARFCN {uarfcn} is in no known N_D range — "
                f"{_utra_populated_bands_note()}"
            )
        if len(matches) > 1:  # pragma: no cover — bands 1 and 8 N_D ranges are disjoint
            raise AmbiguousBandError(
                f"UARFCN {uarfcn} is in UTRA bands {[r.band for r in matches]}; "
                "pass band= to disambiguate"
            )
        row = matches[0]

    hz = row.f_dl_offset_hz + UARFCN_STEP_HZ * uarfcn
    logger.debug("uarfcn_to_hz: UARFCN %d (UTRA band %d) -> %d Hz", uarfcn, row.band, hz)
    return float(hz)


def nearest_uarfcn(freq_hz: float, band: int | None = None) -> UarfcnMatch:
    """Snap an off-raster UTRA frequency to the closest UARFCN, reporting the offset.

    The operator path, exactly as :func:`nearest_earfcn`: the centre frequency
    comes off a spectrum application sweep and can miss the raster. The snap is never silent —
    the caller gets ``offset_hz`` and ``coherent_loss_db()``.

    Ties (exactly 100 kHz between two channels) round to the lower UARFCN, the
    same convention as :func:`nearest_earfcn`. The result is clamped into the
    band's assigned N_D range, so a frequency up to half a step outside the
    outermost carrier still snaps to a real channel rather than an unassigned
    number.
    """
    hz = _to_int_hz(freq_hz)
    row = _resolve_utra_band(hz, band, tolerance_hz=UARFCN_STEP_HZ // 2)

    delta_hz = hz - row.f_dl_offset_hz
    steps = (delta_hz + UARFCN_STEP_HZ // 2) // UARFCN_STEP_HZ
    if (delta_hz + UARFCN_STEP_HZ // 2) % UARFCN_STEP_HZ == 0:
        steps -= 1  # exact half-step: round down, not away from zero
    uarfcn = int(min(max(steps, row.n_dl_min), row.n_dl_max))

    exact_hz = row.f_dl_offset_hz + UARFCN_STEP_HZ * uarfcn
    offset_hz = hz - exact_hz
    if offset_hz:
        logger.debug(
            "nearest_uarfcn: %d Hz snapped to UARFCN %d (%d Hz), offset %+d Hz",
            hz,
            uarfcn,
            exact_hz,
            offset_hz,
        )
    return UarfcnMatch(
        uarfcn=uarfcn,
        band=row.band,
        freq_hz=float(exact_hz),
        offset_hz=float(offset_hz),
    )


def check_uarfcn_raster(
    freq_hz: float, band: int | None = None, *, strict: bool = False
) -> UarfcnMatch:
    """Warn (or refuse) on an off-raster UTRA downlink centre frequency.

    Returns the nearest real channel either way, so a caller that chooses to
    continue has the corrected frequency in hand rather than only a complaint.

"""
    match = nearest_uarfcn(freq_hz, band)
    if match.on_raster:
        return match

    message = (
        f"{_to_int_hz(freq_hz)} Hz is {match.offset_hz:+.0f} Hz off the "
        f"{UARFCN_STEP_HZ} Hz UTRA channel raster (TS 25.101 §5.4.2); the "
        f"nearest real channel is UARFCN {match.uarfcn} at {match.freq_hz:.0f} Hz. "
        f"Uncorrected, this costs {match.coherent_loss_db():.1f} dB of coherent "
        f"correlation gain over a {PSC_LENGTH_CHIPS}-chip window"
    )
    if strict:
        raise OffRasterError(message)
    logger.warning("%s", message)
    return match


def lte_bands_overlapping_utra_dl() -> dict[int, list[int]]:
    """UTRA band -> LTE bands whose downlink range it overlaps.

    The M1b overlap check applied across the two tables. A frequency alone
    never identifies a *technology*, so this cannot be resolved by requiring
    band=; what it can do is show whether the two numbering schemes disagree
    about which band a frequency is in.

    For the bands populated today they do not: UTRA band 1's downlink
    (2112.4–2167.6 MHz) lies wholly inside E-UTRA band 1's (2110–2170 MHz) and
    UTRA band 8's (927.4–957.6 MHz) inside E-UTRA band 8's (925–960 MHz), so
    each UTRA band overlaps exactly its same-numbered LTE band and nothing
    else. That is a computed result, not an assumption — see
    tests/test_uarfcn.py, which fails if a later transcription breaks it.
    """
    result: dict[int, list[int]] = {}
    for band, row in sorted(UTRA_DL_BANDS.items()):
        result[band] = [
            lte_band
            for lte_band, lte_row in sorted(LTE_DL_BANDS.items())
            if lte_row.f_dl_low_hz <= row.f_dl_high_hz
            and row.f_dl_low_hz <= lte_row.f_dl_highest_channel_hz
        ]
    return result


# ---------------------------------------------------------------------------
# NR-ARFCN and GSCN — 3GPP TS 38.101-1 §5.4.2 and §5.4.3
# ---------------------------------------------------------------------------
#
# NR has two rasters and the difference between them is load-bearing:
#
#   * the **channel** raster (NR-ARFCN, §5.4.2) locates a carrier centre, on a
#     5 kHz global step below 3 GHz;
#   * the **synchronization** raster (GSCN, §5.4.3) locates an SSB, on a
#     1.2 MHz step with a 50 kHz vernier below 3 GHz.
#
# An SSB search sweeps the GSCN raster. Sweeping the channel raster instead
# would be ~240x the hypotheses below 3 GHz; snapping a GSCN candidate to the
# channel raster would put the correlator up to 25 kHz off the SSB, which is
# M12 Stage A2's failure repeated in a different technology
# (docs/ROADMAP.md M12 Stage A2, docs/M11_NR5G_PLAN.md Stage 0).
#
# Unlike EARFCN and UARFCN, both NR rasters are **global**: no band offset
# enters either formula, so neither conversion takes a band= argument and
# neither can be ambiguous. The band table is used only to bound an
# enumeration (:func:`enumerate_gscn`), never to resolve a number.
#
# All arithmetic is exact integer hertz. Below 3 GHz every raster point is a
# whole multiple of 50 kHz and above it of 1.44 MHz, so nothing rounds.


class NrRasterError(ArfcnError):
    """An NR-ARFCN or GSCN conversion failed."""


class OutOfRasterRangeError(NrRasterError):
    """The frequency or raster number is outside the global raster's span."""


@dataclass(frozen=True)
class GscnEntry:
    """One synchronization-raster point: its GSCN and its exact SS_REF."""

    gscn: int
    freq_hz: float
    """SS_REF for ``gscn``, per TS 38.101-1 §5.4.3.1."""


def _nrarfcn_range_for_hz(hz: int) -> NrArfcnRange:
    for row in NR_ARFCN_RANGES:
        if row.f_low_hz <= hz < row.f_high_hz:
            return row
    raise OutOfRasterRangeError(
        f"{hz} Hz is outside the NR global frequency raster "
        f"({NR_ARFCN_RANGES[0].f_low_hz}-{NR_ARFCN_RANGES[-1].f_high_hz} Hz, "
        "TS 38.101-1 Table 5.4.2.1-1)"
    )


def _nrarfcn_range_for_n(n_ref: int) -> NrArfcnRange:
    for row in NR_ARFCN_RANGES:
        if row.n_ref_min <= n_ref <= row.n_ref_max:
            return row
    raise OutOfRasterRangeError(
        f"NR-ARFCN {n_ref} is outside {NRARFCN_MIN}-{NRARFCN_MAX} "
        "(TS 38.101-1 Table 5.4.2.1-1)"
    )


def hz_to_nrarfcn(freq_hz: float) -> int:
    """Convert a frequency to its NR-ARFCN, per TS 38.101-1 §5.4.2.1.

    Inverse of :func:`nrarfcn_to_hz`. No ``band`` argument: N_REF is global
    (Table 5.4.2.1-1), so a frequency determines it outright.

    Raises OffRasterError if the frequency is not an exact multiple of the
    range's ``delta_F_Global`` above ``F_REF-Offs`` — 5 kHz below 3 GHz,
    15 kHz to 24.25 GHz, 60 kHz above. Nothing is snapped silently; that is
    the same discipline :func:`hz_to_earfcn` applies.

    Note this is the *global* raster. TS 38.101-1 Table 5.4.2.3-1 further
    restricts, per band, which N_REF a carrier may actually use (a 15 or
    100 kHz per-band channel raster). That table is TODO(spec): M11 sweeps the
    synchronization raster, not this one, so it is not needed yet — but an
    NR-ARFCN returned here is "on the global raster", not "a legal carrier
    centre in band X".
    """
    hz = _to_int_hz(freq_hz)
    row = _nrarfcn_range_for_hz(hz)

    delta_hz = hz - row.f_ref_offs_hz
    remainder = delta_hz % row.delta_f_global_hz
    if remainder:
        low = row.n_ref_offs + delta_hz // row.delta_f_global_hz
        raise OffRasterError(
            f"{hz} Hz is {remainder} Hz above NR-ARFCN {low} and is not on "
            f"the {row.delta_f_global_hz} Hz global channel raster; the "
            f"neighbouring channels are {low} and {low + 1}"
        )

    n_ref = row.n_ref_offs + delta_hz // row.delta_f_global_hz
    logger.debug("hz_to_nrarfcn: %d Hz -> NR-ARFCN %d", hz, n_ref)
    return n_ref


def nrarfcn_to_hz(nrarfcn: int) -> float:
    """Convert an NR-ARFCN to its frequency in hertz.

    TS 38.101-1 §5.4.2.1 directly:
    ``F_REF = F_REF-Offs + delta_F_Global * (N_REF - N_REF-Offs)``.
    """
    if isinstance(nrarfcn, bool) or not isinstance(nrarfcn, int):
        raise NrRasterError(f"NR-ARFCN must be an int, got {nrarfcn!r}")
    row = _nrarfcn_range_for_n(nrarfcn)
    hz = row.f_ref_offs_hz + row.delta_f_global_hz * (nrarfcn - row.n_ref_offs)
    logger.debug("nrarfcn_to_hz: NR-ARFCN %d -> %d Hz", nrarfcn, hz)
    return float(hz)


def gscn_to_hz(gscn: int) -> float:
    """Convert a GSCN to its SS_REF in hertz, per TS 38.101-1 §5.4.3.1.

    Three formulas, one per row of Table 5.4.3.1-1. Below 3 GHz the GSCN
    packs both N and M::

        GSCN = 3N + (M - 3) / 2,   M in {1, 3, 5}

    so GSCN mod 3 recovers M (2 -> M=1, 0 -> M=3, 1 -> M=5) and N follows.
    Above 3 GHz the raster is a plain arithmetic progression.

    This is the SSB centre frequency, **not** a carrier centre: the SSB sits
    on the synchronization raster and the carrier on the channel raster, and
    a given SSB is generally not at its cell's centre frequency at all.
    """
    if isinstance(gscn, bool) or not isinstance(gscn, int):
        raise NrRasterError(f"GSCN must be an int, got {gscn!r}")

    if GSCN_RANGES[0].gscn_min <= gscn <= GSCN_RANGES[0].gscn_max:
        remainder = gscn % 3
        if remainder == 2:
            n, m = (gscn + 1) // 3, 1
        elif remainder == 0:
            n, m = gscn // 3, 3
        else:
            n, m = (gscn - 1) // 3, 5
        hz = n * GSCN_SUB3_N_STEP_HZ + m * GSCN_SUB3_M_STEP_HZ
    elif GSCN_RANGES[1].gscn_min <= gscn <= GSCN_RANGES[1].gscn_max:
        hz = GSCN_3G_TO_24G_ORIGIN_HZ + GSCN_3G_TO_24G_STEP_HZ * (
            gscn - GSCN_3G_TO_24G_GSCN_OFFSET
        )
    elif GSCN_RANGES[2].gscn_min <= gscn <= GSCN_RANGES[2].gscn_max:
        hz = GSCN_ABOVE_24G_ORIGIN_HZ + GSCN_ABOVE_24G_STEP_HZ * (
            gscn - GSCN_ABOVE_24G_GSCN_OFFSET
        )
    else:
        raise OutOfRasterRangeError(
            f"GSCN {gscn} is outside {GSCN_MIN}-{GSCN_MAX} "
            "(TS 38.101-1 Table 5.4.3.1-1)"
        )

    logger.debug("gscn_to_hz: GSCN %d -> %d Hz", gscn, hz)
    return float(hz)


def hz_to_gscn(freq_hz: float) -> int:
    """Convert an SS_REF to its GSCN, per TS 38.101-1 §5.4.3.1.

    Exact inverse of :func:`gscn_to_hz`. Raises OffRasterError if the
    frequency is not a synchronization-raster point — note that this is a much
    coarser grid than the channel raster, so a perfectly legal NR carrier
    centre will usually *not* be a GSCN. That is not an error in the input; it
    is the two rasters being different grids, and the caller wanting the
    nearest SSB candidate should enumerate with :func:`enumerate_gscn` rather
    than snapping.
    """
    hz = _to_int_hz(freq_hz)

    if GSCN_RANGES[0].f_low_hz <= hz < GSCN_RANGES[0].f_high_hz:
        n, rem = divmod(hz, GSCN_SUB3_N_STEP_HZ)
        m, m_rem = divmod(rem, GSCN_SUB3_M_STEP_HZ)
        if m_rem or m not in GSCN_SUB3_M_VALUES:
            raise OffRasterError(
                f"{hz} Hz is not on the sub-3 GHz synchronization raster: "
                f"N * {GSCN_SUB3_N_STEP_HZ} + M * {GSCN_SUB3_M_STEP_HZ} with "
                f"M in {GSCN_SUB3_M_VALUES} gives N={n} and a remainder of "
                f"{rem} Hz, which is not a legal M * {GSCN_SUB3_M_STEP_HZ}"
            )
        gscn = 3 * n + (m - 3) // 2
    elif GSCN_RANGES[1].f_low_hz <= hz < GSCN_RANGES[1].f_high_hz:
        delta = hz - GSCN_3G_TO_24G_ORIGIN_HZ
        offset, rem = divmod(delta, GSCN_3G_TO_24G_STEP_HZ)
        if rem:
            raise OffRasterError(
                f"{hz} Hz is {rem} Hz above GSCN "
                f"{GSCN_3G_TO_24G_GSCN_OFFSET + offset} and is not on the "
                f"{GSCN_3G_TO_24G_STEP_HZ} Hz synchronization raster"
            )
        gscn = GSCN_3G_TO_24G_GSCN_OFFSET + offset
    elif GSCN_RANGES[2].f_low_hz <= hz < GSCN_RANGES[2].f_high_hz:
        delta = hz - GSCN_ABOVE_24G_ORIGIN_HZ
        offset, rem = divmod(delta, GSCN_ABOVE_24G_STEP_HZ)
        if rem or offset < 0:
            raise OffRasterError(
                f"{hz} Hz is not on the {GSCN_ABOVE_24G_STEP_HZ} Hz "
                f"synchronization raster above "
                f"{GSCN_ABOVE_24G_ORIGIN_HZ} Hz"
            )
        gscn = GSCN_ABOVE_24G_GSCN_OFFSET + offset
    else:
        raise OutOfRasterRangeError(
            f"{hz} Hz is outside the NR synchronization raster "
            f"({GSCN_RANGES[0].f_low_hz}-{GSCN_RANGES[-1].f_high_hz} Hz, "
            "TS 38.101-1 Table 5.4.3.1-1)"
        )

    if not (GSCN_MIN <= gscn <= GSCN_MAX):
        raise OutOfRasterRangeError(
            f"{hz} Hz maps to GSCN {gscn}, outside {GSCN_MIN}-{GSCN_MAX}"
        )
    logger.debug("hz_to_gscn: %d Hz -> GSCN %d", hz, gscn)
    return gscn


def _nr_band_row(band: int) -> NrDlBand:
    try:
        return NR_DL_BANDS[band]
    except KeyError:
        raise UnknownBandError(
            f"NR band n{band} has no transcribed downlink row — bands "
            "populated in NR_DL_BANDS: "
            + ", ".join(f"n{b}" for b in sorted(NR_DL_BANDS))
            + " (the rest of TS 38.101-1 Table 5.2-1 is TODO(spec))"
        ) from None


def enumerate_gscn(band: int) -> list[GscnEntry]:
    """Every synchronization-raster point inside band ``band``'s downlink.

    Derived from the §5.4.3.1 formula and the band's downlink edges — nothing
    is read from TS 38.104 here. That is deliberate: this function and
    :func:`applicable_gscn` are two independently sourced answers to
    overlapping questions, and ``tests/test_nr_raster.py`` crossing them is
    what shows the formula was implemented correctly rather than plausibly.

    **This is a superset of what a UE must search.** TS 38.104 Table
    5.4.3.3-1 narrows it per band: the SSB occupies 20 resource blocks, so
    entries within roughly half an SSB of a band edge are dropped, and some
    bands thin the raster further with a step size above 1 (n41 steps by 3).
    Sweep :func:`applicable_gscn` when the band has a transcribed row; fall
    back to this only when it does not, accepting the extra hypotheses.
    """
    row = _nr_band_row(band)
    entries: list[GscnEntry] = []
    # Walking GSCN rather than frequency keeps the M vernier handled by the
    # single implementation in gscn_to_hz(), instead of a second copy here.
    lo_gscn = max(GSCN_MIN, hz_to_gscn_floor(row.f_dl_low_hz))
    hi_gscn = min(GSCN_MAX, hz_to_gscn_ceil(row.f_dl_high_hz))
    for gscn in range(lo_gscn, hi_gscn + 1):
        hz = gscn_to_hz(gscn)
        if row.f_dl_low_hz <= hz <= row.f_dl_high_hz:
            entries.append(GscnEntry(gscn=gscn, freq_hz=hz))
    logger.debug(
        "enumerate_gscn: n%d (%d-%d Hz) -> %d raster points",
        band, row.f_dl_low_hz, row.f_dl_high_hz, len(entries),
    )
    return entries


def hz_to_gscn_floor(freq_hz: float) -> int:
    """Largest GSCN whose SS_REF is at or below ``freq_hz``.

    A bracketing helper for :func:`enumerate_gscn`; it never raises
    OffRasterError, because a band edge is not expected to be on the raster.
    """
    hz = _to_int_hz(freq_hz)
    lo, hi = GSCN_MIN, GSCN_MAX
    if hz < gscn_to_hz(lo):
        return lo
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if gscn_to_hz(mid) <= hz:
            lo = mid
        else:
            hi = mid - 1
    return lo


def hz_to_gscn_ceil(freq_hz: float) -> int:
    """Smallest GSCN whose SS_REF is at or above ``freq_hz``."""
    hz = _to_int_hz(freq_hz)
    lo, hi = GSCN_MIN, GSCN_MAX
    if hz > gscn_to_hz(hi):
        return hi
    while lo < hi:
        mid = (lo + hi) // 2
        if gscn_to_hz(mid) >= hz:
            hi = mid
        else:
            lo = mid + 1
    return lo


def applicable_gscn(band: int, ssb_scs_khz: int | None = None) -> list[GscnEntry]:
    """The GSCN a UE must search in ``band``, from TS 38.104 Table 5.4.3.3-1.

    Transcribed table lookup, not arithmetic — the only arithmetic is
    :func:`gscn_to_hz` turning each GSCN into a frequency. ``ssb_scs_khz``
    selects one SSB subcarrier spacing's row; omitted, every transcribed row
    for the band is merged and de-duplicated.

    Raises UnknownBandError if the band's Table 5.4.3.3-1 cell has not been
    transcribed (no transcribed band since D80 resolved n38; see
    ``nr_constants.NR_DL_BANDS``). An empty
    search list would be a silent wrong answer, so this fails loudly instead
    (CLAUDE.md rule 8).
    """
    row = _nr_band_row(band)
    if not row.ss_raster:
        raise UnknownBandError(
            f"NR band n{band} has no transcribed TS 38.104 Table 5.4.3.3-1 "
            "row — TODO(spec). Use enumerate_gscn() to sweep the whole "
            "in-band raster instead, at the cost of extra hypotheses"
        )
    rows = [
        e for e in row.ss_raster
        if ssb_scs_khz is None or e.ssb_scs_khz == ssb_scs_khz
    ]
    if not rows:
        raise UnknownBandError(
            f"NR band n{band} has no transcribed Table 5.4.3.3-1 row for "
            f"{ssb_scs_khz} kHz SSB SCS; transcribed rows: "
            + ", ".join(f"{e.ssb_scs_khz} kHz {e.ss_block_pattern}" for e in row.ss_raster)
        )
    gscns = sorted({g for e in rows for g in e.gscns()})
    return [GscnEntry(gscn=g, freq_hz=gscn_to_hz(g)) for g in gscns]
