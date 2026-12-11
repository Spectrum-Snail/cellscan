# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spec-sourced LTE constants: PRB/bandwidth/sample-rate table, the
bandwidth -> raw-mode decimation mapping, and the E-UTRA downlink band table.

Per CLAUDE.md rule 1, every constant carries an inline comment naming its
source. The conversion arithmetic that consumes the band table lives in
cellscan/model/arfcn.py; the numbers themselves live here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Channel bandwidth (Hz) -> transmission bandwidth configuration, N_RB, and
# the LTE sample rate used for full-bandwidth capture/decode.
#
# The six (bandwidth, N_RB) pairs are the standard LTE channel bandwidths and
# their resource-block counts, per 3GPP TS 36.101 §5.6 numerology (exact
# table number not confirmed against the spec text in this session —
# (verfied) verify against TS 36.101 Table 5.6-1 before treating the table
# number itself as authoritative; the (bandwidth, N_RB) values are widely
# used and are also independently corroborated by docs/HARDWARE_NOTES.md §4).
#
# The sample-rate figures come directly from docs/HARDWARE_NOTES.md §4
# ("Sample rate arithmetic"), which is this project's own measured/derived
# table (61.44 MHz base clock / integer decimation), not a 3GPP citation.
LTE_BANDWIDTH_HZ_TO_PRB: dict[float, int] = {
    1.4e6: 6,
    3e6: 15,
    5e6: 25,
    10e6: 50,
    15e6: 75,
    20e6: 100,
}

# Channel bandwidth (Hz) -> full-bandwidth capture/decode sample rate (Hz).
# docs/HARDWARE_NOTES.md §4 table; docs/CAPTURE_INTERFACE.md §3.
LTE_BANDWIDTH_HZ_TO_SAMPLE_RATE_HZ: dict[float, float] = {
    1.4e6: 1.92e6,
    3e6: 3.84e6,
    5e6: 7.68e6,
    10e6: 15.36e6,
    15e6: 23.04e6,   # not achievable in raw mode — see LTE_BANDWIDTH_HZ_TO_DECIMATION
    20e6: 30.72e6,
}

# The receiver's raw-mode clock is fixed at 61.44 MHz, divided by an integer
# decimation factor read back and verified by the OTA capture tool.
# docs/CAPTURE_INTERFACE.md §3; docs/HARDWARE_NOTES.md §4.
RAW_CLOCK_HZ = 61.44e6
LTE_BANDWIDTH_HZ_TO_DECIMATION: dict[float, str] = {
    1.4e6: "1 / 32",
    3e6: "1 / 16",
    5e6: "1 / 8",
    10e6: "1 / 4",
    20e6: "1 / 2",
}

UNAVAILABLE_BANDWIDTH_HZ = 15e6

# The inverse of LTE_BANDWIDTH_HZ_TO_PRB: a decoded MIB's PRB count -> the
# channel bandwidth it implies. M18 (docs/ROADMAP.md M19's dependency note,
# docs/SURVEY.md §9V) needs this for Stage E's targeted re-capture -- the
# MIB is the only honest source of a carrier's real bandwidth, and Stage B's
# occupied-block guess must never be used once a PRB count is in hand
# (CLAUDE.md rule 8: report a value from a measurement, not a guess).
LTE_PRB_TO_BANDWIDTH_HZ: dict[int, float] = {
    prb: bandwidth_hz for bandwidth_hz, prb in LTE_BANDWIDTH_HZ_TO_PRB.items()
}


def bandwidth_for_prb(prb: int) -> float:
    """Channel bandwidth (Hz) implied by a decoded MIB's PRB count.

    Raises ValueError for a PRB count that is not one of the six standard
    LTE channel bandwidths' `dl_prb` values -- there is no sensible fallback
    (CLAUDE.md rule 8), and a caller must not substitute a different
    bandwidth source (such as Stage B's occupied-block estimate) in its
    place.
    """
    try:
        return LTE_PRB_TO_BANDWIDTH_HZ[prb]
    except KeyError:
        raise ValueError(
            f"{prb!r} PRB is not one of the standard LTE PRB counts: "
            f"{sorted(LTE_PRB_TO_BANDWIDTH_HZ)}"
        ) from None


def bandwidth_to_decimation(bandwidth_hz: float) -> str:
    """Map an LTE channel bandwidth to its raw-mode decimation string.

    Raises ValueError for 15 MHz (no integer raw decimation exists) and for
    any bandwidth outside the six standard LTE channel bandwidths.
    """
    if bandwidth_hz == UNAVAILABLE_BANDWIDTH_HZ:
        raise ValueError(
            "15 MHz LTE (23.04 MS/s) has no integer raw-mode decimation of the "
            "61.44 MHz clock. Capture at 30.72 MS/s (the 20 MHz decimation, "
            "'1 / 2') and resample offline with "
            "'tools/resample_capture.py --target-rate 23.04e6' -- see "
            "docs/CAPTURE_INTERFACE.md §3."
        )
    try:
        return LTE_BANDWIDTH_HZ_TO_DECIMATION[bandwidth_hz]
    except KeyError:
        raise ValueError(
            f"{bandwidth_hz!r} Hz is not one of the standard LTE channel "
            f"bandwidths: {sorted(LTE_BANDWIDTH_HZ_TO_PRB)}"
        ) from None


# ---------------------------------------------------------------------------
# Occupied (transmission) bandwidth
# ---------------------------------------------------------------------------
#
# The *channel* bandwidth (1.4 ... 20 MHz) is the licensed slot; the
# *transmission bandwidth configuration* is what the carrier actually
# occupies, and it is always narrower. M15 Stage B fits carriers into measured
# occupied blocks, and the two must not be confused there: a 20 MHz LTE
# carrier occupies 18 MHz, so it fits inside an 18 MHz block.
#
# 3GPP TS 36.211 §6.2.3 Table 6.2.3-1: a downlink resource block is
# N_sc^RB = 12 subcarriers wide, and §6.12 / Table 6.12-1 give the downlink
# subcarrier spacing as delta_f = 15 kHz for normal cyclic prefix. So one PRB
# spans 180 kHz and the transmission bandwidth is N_RB * 180 kHz -- 18 MHz at
# N_RB = 100, which is the figure TS 36.101 §5.6 quotes as the transmission
# bandwidth configuration for a 20 MHz channel.
LTE_SUBCARRIERS_PER_PRB = 12          # N_sc^RB, TS 36.211 Table 6.2.3-1
LTE_SUBCARRIER_SPACING_HZ = 15_000    # delta_f, TS 36.211 §6.12
LTE_PRB_BANDWIDTH_HZ = LTE_SUBCARRIERS_PER_PRB * LTE_SUBCARRIER_SPACING_HZ

# Cell search + MIB geometry (docs/LTE_CELLSEARCH.md). TS 36.211 §6.6.4 maps
# the PBCH to the 72 subcarriers around DC (k = N_RB^DL * N_sc^RB / 2 - 36 + k',
# k' = 0..71), and §6.11.1.2 / §6.11.2.2 place PSS and SSS inside the same 72
# (62 carrying the sequence, 5 reserved at each edge). So a cell search and a
# MIB decode never need more than 72 * 15 kHz = 1.08 MHz around the carrier
# centre, whatever the channel bandwidth.
LTE_PBCH_SUBCARRIERS = 72
LTE_SYNC_PBCH_BANDWIDTH_HZ = LTE_PBCH_SUBCARRIERS * LTE_SUBCARRIER_SPACING_HZ

# The 6-PRB (1.4 MHz) sample rate from the table above. It is also srsRAN's
# SRSRAN_CS_SAMP_FREQ (lib/include/srsran/phy/ue/ue_cell_search.h), the only
# rate tools/lte_cellsearch_file accepts.
LTE_CELLSEARCH_SAMPLE_RATE_HZ = LTE_BANDWIDTH_HZ_TO_SAMPLE_RATE_HZ[1.4e6]


def occupied_bandwidth_hz(bandwidth_hz: float) -> float:
    """Transmission bandwidth configuration for an LTE channel bandwidth.

    ``N_RB * 180 kHz``, from the PRB geometry above. Raises for any bandwidth
    that is not one of the six standard channel bandwidths -- there is no
    sensible answer for a made-up width, and guessing one would put a
    hypothesis on a channel that does not exist.
    """
    try:
        n_rb = LTE_BANDWIDTH_HZ_TO_PRB[bandwidth_hz]
    except KeyError:
        raise ValueError(
            f"{bandwidth_hz!r} Hz is not one of the standard LTE channel "
            f"bandwidths: {sorted(LTE_BANDWIDTH_HZ_TO_PRB)}"
        ) from None
    return float(n_rb * LTE_PRB_BANDWIDTH_HZ)


# ---------------------------------------------------------------------------
# E-UTRA downlink band table
# ---------------------------------------------------------------------------

# Channel raster / EARFCN spacing. 3GPP TS 36.101 §5.7.3 gives
#     F_DL = F_DL_low + 0.1 * (N_DL - N_Offs-DL)   [MHz]
# so one EARFCN step is 0.1 MHz. This matches the 100 kHz channel raster of
# TS 36.101 §5.7.1 for every band populated below. (Later releases added bands
# with a 15 kHz raster; none of those are populated here — see (verified)).)
EARFCN_STEP_HZ = 100_000

# TS 36.331 `CellIdentity ::= BIT STRING (SIZE (28))`, the SIB1 field M5
# parses into `CellReport.cell_id`. Named here because M11 Stage E needed to
# contrast it with NR's 36 (`nr_constants.NR_CELL_IDENTITY_BITS`) and
# `cellscan/store.py::_split_cell_id()` carried the 28 as a bare numeral.
CELL_IDENTITY_BITS = 28


class DuplexMode(str, Enum):
    """Duplex mode of an E-UTRA operating band, per TS 36.101 Table 5.5-1.

    Recorded explicitly on every row because LTE_DL_BANDS now mixes both: the
    duplex mode is not inferable from the downlink columns alone (a TDD band's
    F_DL_low and F_UL_low coincide, but the uplink columns are not transcribed
    here), so it is transcribed rather than derived.
    """

    FDD = "FDD"
    TDD = "TDD"


@dataclass(frozen=True)
class LteDlBand:
    """One downlink row of 3GPP TS 36.101 Table 5.7.3-1.

    Uplink columns are deliberately omitted: cellscan decodes downlink only
    (CLAUDE.md §1), and unused spec data is unverified spec data.

    ``n_dl_max`` is the *last usable* EARFCN, so the highest channel centre is
    ``f_dl_low_hz + EARFCN_STEP_HZ * (n_dl_max - n_dl_min)``, one raster step
    below ``f_dl_high_hz``. TS 36.101 Table 5.7.3-1 NOTE 1 additionally warns
    that channel numbers placing a carrier's edge outside the operating band
    shall not be used; that is a per-bandwidth constraint and is not enforced
    by this table.

    ``duplex`` carries the TS 36.101 Table 5.5-1 duplex mode. For a TDD row the
    downlink columns describe the whole operating band, which is why several
    TDD bands overlap FDD downlinks and each other — see
    :func:`overlapping_dl_ranges`.
    """

    band: int
    f_dl_low_hz: int          # F_DL_low, TS 36.101 Table 5.7.3-1
    f_dl_high_hz: int         # F_DL_high, TS 36.101 Table 5.7.3-1
    n_offs_dl: int            # N_Offs-DL, TS 36.101 Table 5.7.3-1
    n_dl_min: int             # low end of the "Range of N_DL" column
    n_dl_max: int             # high end of the "Range of N_DL" column
    duplex: DuplexMode        # duplex mode, TS 36.101 Table 5.5-1

    def __post_init__(self) -> None:
        # Internal consistency of the transcribed row: the N_DL range must
        # count exactly one channel per 100 kHz of the operating band.
        span_hz = self.f_dl_high_hz - self.f_dl_low_hz
        channels = self.n_dl_max - self.n_dl_min + 1
        if span_hz != channels * EARFCN_STEP_HZ:
            raise ValueError(
                f"band {self.band}: {span_hz} Hz of downlink spectrum does not "
                f"match {channels} EARFCNs at {EARFCN_STEP_HZ} Hz spacing — "
                "transcription error against TS 36.101 Table 5.7.3-1"
            )
        # In Table 5.7.3-1 the range of N_DL starts at N_Offs-DL for every row,
        # FDD and TDD alike, which is what makes the §5.7.3 formula collapse to
        # F_DL_low at the bottom of the band.
        if self.n_dl_min != self.n_offs_dl:
            raise ValueError(
                f"band {self.band}: N_DL range starts at {self.n_dl_min} but "
                f"N_Offs-DL is {self.n_offs_dl}"
            )
        if not isinstance(self.duplex, DuplexMode):
            raise ValueError(
                f"band {self.band}: duplex must be a DuplexMode, got "
                f"{self.duplex!r}"
            )

    @property
    def f_dl_highest_channel_hz(self) -> int:
        """Centre frequency of ``n_dl_max`` — one raster step below F_DL_high."""
        return self.f_dl_low_hz + EARFCN_STEP_HZ * (self.n_dl_max - self.n_dl_min)


# Downlink rows of 3GPP TS 36.101 Table 5.7.3-1 ("E-UTRA channel numbers"),
# Release 17 (V17.x) — the row contents for these bands are unchanged from
# Rel-8 (bands 1-8, 20, 38, 41 are original E-UTRA bands) and from Rel-11,
# where band 28 was added; none has been re-planned since.
#
# ONLY the bands confirmed to be in local use are populated, per CLAUDE.md
# rule 1 and docs/LTE_DECODER.md §2. Every other band in Table 5.7.3-1 —
# 2, 4, 5, 6, 9-19, 21-27, 29-37, 39, 40, 42-53, 65-76, 85, 87, 88 and the
# rest — is (verified): transcribe from the document when a capture actually
# needs it. Do not fill these in from memory.
#
# N_Offs-DL is a running total across Table 5.7.3-1, contiguous *within* a run
# of bands but broken between runs (and between the FDD and TDD blocks). A
# value obtained by adding a neighbouring band's channel count is therefore a
# guess, not a derivation: every N_Offs-DL below is transcribed as its own
# value. If a row cannot be transcribed, mark it (verified)) — do not
# extrapolate it from the row above.
LTE_DL_BANDS: dict[int, LteDlBand] = {
    1: LteDlBand(                       # TS 36.101 Table 5.7.3-1, band 1 (2100)
        band=1,
        f_dl_low_hz=2_110_000_000,
        f_dl_high_hz=2_170_000_000,
        n_offs_dl=0,
        n_dl_min=0,
        n_dl_max=599,
        duplex=DuplexMode.FDD,
    ),
    3: LteDlBand(                       # TS 36.101 Table 5.7.3-1, band 3 (1800)
        band=3,
        f_dl_low_hz=1_805_000_000,
        f_dl_high_hz=1_880_000_000,
        n_offs_dl=1200,
        n_dl_min=1200,
        n_dl_max=1949,
        duplex=DuplexMode.FDD,
    ),
    7: LteDlBand(                       # TS 36.101 Table 5.7.3-1, band 7 (2600)
        band=7,
        f_dl_low_hz=2_620_000_000,
        f_dl_high_hz=2_690_000_000,
        n_offs_dl=2750,
        n_dl_min=2750,
        n_dl_max=3449,
        duplex=DuplexMode.FDD,
    ),
    8: LteDlBand(                       # TS 36.101 Table 5.7.3-1, band 8 (900)
        band=8,
        f_dl_low_hz=925_000_000,
        f_dl_high_hz=960_000_000,
        n_offs_dl=3450,
        n_dl_min=3450,
        n_dl_max=3799,
        duplex=DuplexMode.FDD,
    ),
    20: LteDlBand(                      # TS 36.101 Table 5.7.3-1, band 20 (800)
        band=20,
        f_dl_low_hz=791_000_000,
        f_dl_high_hz=821_000_000,
        n_offs_dl=6150,
        n_dl_min=6150,
        n_dl_max=6449,
        duplex=DuplexMode.FDD,
    ),
    28: LteDlBand(                      # TS 36.101 Table 5.7.3-1, band 28 (APT700)
        band=28,
        f_dl_low_hz=758_000_000,
        f_dl_high_hz=803_000_000,
        n_offs_dl=9210,
        n_dl_min=9210,
        n_dl_max=9659,
        duplex=DuplexMode.FDD,
    ),
    38: LteDlBand(                      # TS 36.101 Table 5.7.3-1, band 38 (2600 TDD)
        band=38,
        f_dl_low_hz=2_570_000_000,
        f_dl_high_hz=2_620_000_000,
        n_offs_dl=37750,
        n_dl_min=37750,
        n_dl_max=38249,
        duplex=DuplexMode.TDD,
    ),
    41: LteDlBand(                      # TS 36.101 Table 5.7.3-1, band 41 (2500 TDD)
        band=41,
        f_dl_low_hz=2_496_000_000,
        f_dl_high_hz=2_690_000_000,
        n_offs_dl=39650,
        n_dl_min=39650,
        n_dl_max=41589,
        duplex=DuplexMode.TDD,
    ),
}


# ---------------------------------------------------------------------------
# Downlink coverage overlaps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DlOverlap:
    """A contiguous run of raster points covered by more than one band.

    ``low_hz`` and ``high_hz`` are both channel centres and both inclusive:
    every EARFCN raster point from ``low_hz`` to ``high_hz`` is claimed by
    exactly the bands in ``bands``.
    """

    bands: tuple[int, ...]
    low_hz: int
    high_hz: int


def overlapping_dl_ranges() -> list[DlOverlap]:
    """Frequency ranges claimed by more than one row of LTE_DL_BANDS.

    Computed from the transcribed table, never hard-coded: adding or removing
    a band row changes the answer, and the band-resolution code in
    cellscan/model/arfcn.py refuses to guess exactly where this reports an
    overlap.

    The sweep only has to consider the points where coverage can change — each
    row's F_DL_low and the raster point just past its highest channel — because
    a band covers every raster point in between without a gap.
    """
    rows = [LTE_DL_BANDS[band] for band in sorted(LTE_DL_BANDS)]
    breakpoints = sorted(
        {r.f_dl_low_hz for r in rows}
        | {r.f_dl_highest_channel_hz + EARFCN_STEP_HZ for r in rows}
    )

    segments: list[tuple[tuple[int, ...], int, int]] = []
    for start, stop in zip(breakpoints, breakpoints[1:]):
        covering = tuple(
            r.band for r in rows if r.f_dl_low_hz <= start <= r.f_dl_highest_channel_hz
        )
        if len(covering) < 2:
            continue
        # Merge with the previous segment when the same bands carry across the
        # breakpoint, so one overlap is reported as one range.
        if segments and segments[-1][0] == covering and segments[-1][2] == start:
            bands, low, _ = segments.pop()
            segments.append((bands, low, stop))
        else:
            segments.append((covering, start, stop))

    return [
        DlOverlap(bands=bands, low_hz=low, high_hz=stop - EARFCN_STEP_HZ)
        for bands, low, stop in segments
    ]


# ---------------------------------------------------------------------------
# Primary synchronization signal -- 3GPP TS 36.211 V18.3.0 §6.11.1
# ---------------------------------------------------------------------------
#
# Added in M15 Stage C for the survey's LTE classifier. Every figure below was
# read out of 36211-j30_s06-s08.docx this session -- the prose from the
# extracted text and the two equations from their rendered WMF images, the
# same method docs/WCDMA_DECODER.md §7 used -- and cross-checked against
# srsRAN_4G's independent transcription in lib/src/phy/sync/pss.c.

# §6.11.1.1: "The sequence d(n) used for the primary synchronization signal is
# generated from a frequency-domain Zadoff-Chu sequence according to
#
#     d_u(n) = exp(-j*pi*u*n*(n+1)/63)        n = 0, 1, ..., 30
#     d_u(n) = exp(-j*pi*u*(n+1)*(n+2)/63)    n = 31, 32, ..., 61
#
# where the Zadoff-Chu root sequence index u is given by Table 6.11.1.1-1."
#
# So the sequence has 62 entries drawn from a length-63 root sequence with its
# middle element punctured -- the 63 is the ZC length and stays in the
# denominator, and the 62 is what is transmitted. Confusing the two is the
# obvious way to get this wrong, so both are named.
LTE_PSS_ZC_LENGTH = 63     # N_ZC, the denominator in TS 36.211 §6.11.1.1
LTE_PSS_LENGTH = 62        # entries of d_u(n), n = 0..61

# Table 6.11.1.1-1, transcribed verbatim: N_ID^(2) -> root index u.
LTE_PSS_ROOT_INDICES: dict[int, int] = {0: 25, 1: 29, 2: 34}

# §6.11: "There are 504 unique physical-layer cell identities ... a number in
# the range of 0 to 167, representing the physical-layer cell-identity group,
# and a number in the range of 0 to 2, representing the physical-layer
# identity within the group."
LTE_N_ID_2_VALUES = (0, 1, 2)

# §6.11 (same clause as above): 168 physical-layer cell-identity groups times
# the 3 identities within a group ("a number in the range of 0 to 167 ...
# and a number in the range of 0 to 2") gives the 504 unique PCIs the same
# sentence names. Valid PCI is therefore 0..LTE_PCI_COUNT-1. D48 (docs/
# ARCHITECTURE.md): used to reject an srsue "Found Cell:" line whose PCI
# (from PSS/SSS) is outside this range -- see cellscan/decoders/lte/parsers.py.
LTE_N_ID_1_COUNT = 168
LTE_PCI_COUNT = LTE_N_ID_1_COUNT * len(LTE_N_ID_2_VALUES)  # 504

# TS 36.331 §6.2.2, MasterInformationBlock: `dl-Bandwidth ENUMERATED {n6,
# n15, n25, n50, n75, n100}` -- the same six N_RB values as TS 36.101 Table
# 5.6-1 (LTE_BANDWIDTH_HZ_TO_PRB above). A decoded MIB's PRB field can only
# ever be one of these six values; srsRAN's own MIB unpack
# (lib/src/phy/phch/pbch.c:272-281) maps the two 3-bit codepoints this
# ENUMERATED cannot encode (6 and 7) to N_RB 125 and 150, which is how a
# false PBCH CRC pass shows up as an out-of-spec "Found Cell:" PRB (D48).
LTE_MIB_DL_BANDWIDTH_PRB: frozenset[int] = frozenset(LTE_BANDWIDTH_HZ_TO_PRB.values())

# TS 36.212 §5.3.1.1 Table 5.3.1.1-1: the PBCH CRC mask is selected by the
# eNodeB's number of transmit antenna ports, one of these three values (TS
# 36.211 §6.6 defines PBCH transmission for the same three port counts). A
# "Found Cell:" Ports field outside this set cannot be a real PBCH decode
# (D48).
LTE_PBCH_ANTENNA_PORT_COUNTS: tuple[int, ...] = (1, 2, 4)

# §6.11.1.2: "a_(k,l) = d(n), n = 0,...,61, k = n - 31 + N_RB^DL * N_sc^RB / 2".
# N_RB^DL * N_sc^RB / 2 is the DC subcarrier's index, so relative to DC the
# PSS occupies subcarriers n - 31 for n = 0..61, i.e. -31 .. +30 inclusive.
# The mapping is deliberately asymmetric and it does include the DC
# subcarrier -- 31 subcarriers below it, the DC subcarrier itself, and 30
# above. srsRAN's `srsran_pss_put_slot` writes at
# `nof_prb * SRSRAN_NRE / 2 - 31` and agrees.
LTE_PSS_FIRST_SUBCARRIER_OFFSET = -31

# §6.11.1.2: "For frame structure type 1, the primary synchronization signal
# shall be mapped to the last OFDM symbol in slots 0 and 10." Slots are 0.5 ms
# (§4, Table 4.1-1 via the 10 ms radio frame of 20 slots), so slots 0 and 10
# are 5 ms apart and the PSS repeats every 5 ms in FDD. Frame structure type 2
# (TDD) puts it in the third symbol of subframes 1 and 6 -- also 5 ms apart,
# so the periodicity is the same for both and a classifier does not have to
# know the duplex mode to fold at it.
LTE_PSS_PERIOD_S = 5.0e-3


# ---------------------------------------------------------------------------
# MIB / SIB1 field domains -- tools/lte_sib1_file (M21.1, docs/ARCHITECTURE.md D61)
# ---------------------------------------------------------------------------
#
# Added for cellscan/decoders/lte/sib1_tool.py, which validates every field of
# the tool's output against its specification domain (the same discipline D48
# applies to srsue's "Found Cell:" line). tools/lte_sib1_file/lte_sib1_file.cc
# mirrors the MIB-side values; tests/test_lte_sib1_tool.py cross-checks that
# the two copies agree.

# N_RB -> standard sample rate (Hz): the inverse view of the two tables above.
# The tool requires the file's rate to equal this (a cell's FFT size, hence its
# symbol timing, is a function of N_RB; docs/LTE_THIN_DECODER_STUDY_20261001.md
# section 6.1).
LTE_PRB_TO_SAMPLE_RATE_HZ: dict[int, float] = {
    prb: LTE_BANDWIDTH_HZ_TO_SAMPLE_RATE_HZ[bandwidth_hz]
    for bandwidth_hz, prb in LTE_BANDWIDTH_HZ_TO_PRB.items()
}

# TS 36.331 §6.2.2, MasterInformationBlock `phich-Config`:
# `phich-Duration ENUMERATED {normal, extended}` and
# `phich-Resource ENUMERATED {oneSixth, half, one, two}` (N_g = 1/6, 1/2, 1, 2;
# TS 36.211 §6.9). The strings are the ones srsRAN's PHY and the tool print.
LTE_MIB_PHICH_DURATIONS: tuple[str, ...] = ("normal", "extended")
LTE_MIB_PHICH_RESOURCES: tuple[str, ...] = ("1/6", "1/2", "1", "2")

# TS 36.331 §6.2.2 MasterInformationBlock: `systemFrameNumber BIT STRING
# (SIZE (8))` carries the 8 MSBs of the 10-bit SFN; the 2 LSBs come from the
# PBCH's 40 ms position (TS 36.211 §6.6, PBCH; srsRAN's `sfn_offset`). So SFN
# runs 0..1023. TODO(spec): clause numbers for the 40 ms position quoted from
# memory, not re-read this session.
LTE_SFN_MODULUS = 1024

# TS 36.331 §6.3.1 (SystemInformationBlockType1) and §6.3.4 (PLMN-Identity):
#   `TrackingAreaCode ::= BIT STRING (SIZE (16))`
#   `PLMN-IdentityList ::= SEQUENCE (SIZE (1..6)) OF PLMN-IdentityInfo`
#   `MCC ::= SEQUENCE (SIZE (3)) OF MCC-MNC-Digit`
#   `MNC ::= SEQUENCE (SIZE (2..3)) OF MCC-MNC-Digit`
#   `MCC-MNC-Digit ::= INTEGER (0..9)`
#   `FreqBandIndicator ::= INTEGER (1..64)` (values above 64 use the
#   multiBandInfoList-v9e0 extension, which the tool does not report).
LTE_TAC_BITS = 16
LTE_MAX_PLMN_ENTRIES = 6
LTE_MCC_DIGIT_COUNT = 3
LTE_MNC_DIGIT_COUNTS: tuple[int, ...] = (2, 3)
LTE_FREQ_BAND_INDICATOR_MIN = 1
LTE_FREQ_BAND_INDICATOR_MAX = 64

# TS 36.331 §6.3.1 / §6.3.2:
#   `cellBarred ENUMERATED {barred, notBarred}`
#   `intraFreqReselection ENUMERATED {allowed, notAllowed}`
#   `cellReservedForOperatorUse ENUMERATED {reserved, notReserved}`
# `TDD-Config`: `subframeAssignment ENUMERATED {sa0 ... sa6}` (7 UL/DL
# configurations) and `specialSubframePatterns ENUMERATED {ssp0 ... ssp8}`
# (9 patterns), TS 36.331 §6.3.2. TODO(spec): the TS 36.211 Table 4.2-x
# numbers for the UL/DL and special-subframe tables were not re-read this
# session; only the RRC ENUMERATED counts are relied on here.
LTE_CELL_BARRED_VALUES: tuple[str, ...] = ("barred", "notBarred")
LTE_INTRA_FREQ_RESELECTION_VALUES: tuple[str, ...] = ("allowed", "notAllowed")
LTE_CELL_RESERVED_FOR_OPERATOR_VALUES: tuple[str, ...] = ("reserved", "notReserved")
LTE_TDD_SUBFRAME_ASSIGNMENT_COUNT = 7
LTE_TDD_SPECIAL_SUBFRAME_PATTERN_COUNT = 9

# TS 36.300 §8.2: the macro eNB identifier is the 20 MSBs of the 28-bit
# cellIdentity and the cell identity within the eNB the low 8 bits
# (docs/PLUGIN_CONTRACT.md §3).
LTE_ENB_ID_BITS = 20
LTE_CELL_SECTOR_ID_BITS = CELL_IDENTITY_BITS - LTE_ENB_ID_BITS
