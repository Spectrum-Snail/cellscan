# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spec-sourced 5G NR FR1 constants — rasters and downlink band table.

Per CLAUDE.md rule 1 every constant below carries an inline comment naming the
spec, clause, and table it came from. The channel and synchronization rasters
(3GPP TS 38.101-1 §5.4.2 and §5.4.3) were transcribed and cross-checked against
two independent published renderings (nrexplained.com/raster and
sqimway.com/nr_raster.php) because no local copy of that specification is on
disk.

The per-band SS raster rows (3GPP TS 38.104 Table 5.4.3.3-1) are, since
2026-10-09, taken from the table the operator supplied, kept verbatim at
`docs/spec/TS38104_v17.6.0_Table_5.4.3.3-1.txt` (SS_RASTER_SOURCE below). That
file is operator-supplied pasted text of v17.6.0, **not** retrieved or verified
against the published PDF by this project; it is the citation of record for
those rows. It replaced the earlier two-rendering transcription, which had the
n40 row wrong (30 kHz Case C 5762-5989 where the table has 15 kHz Case A
5756-5995) and left n38 as TODO(spec) (docs/ARCHITECTURE.md D80).

M11 Stage 0 needs the two rasters and the band table and nothing else. SSB
structure, PSS/SSS sequences, PBCH and CORESET#0 belong to Stages A-E and are
deliberately absent (CLAUDE.md §2: no scaffolding for unauthorized work).

Why two rasters, and why this module exists before any detector
----------------------------------------------------------------
NR separates the *channel* raster (NR-ARFCN, §5.4.2) from the
*synchronization* raster (GSCN, §5.4.3). A carrier centre sits on the former;
the SSB sits on the latter, and the two are not the same grid. Below 3 GHz the
channel raster steps 5 kHz while the synchronization raster steps 1.2 MHz with
a 50 kHz vernier — sweeping the wrong one either misses every SSB or costs
~240x more hypotheses than necessary. M12 Stage A2 lost a full round of band 1
WCDMA captures to exactly this class of error (docs/ROADMAP.md M12 Stage A2:
a 50 kHz miss cost -21.7 dB of coherent correlation gain), which is why
docs/M11_NR5G_PLAN.md puts the raster in Stage 0, ahead of any detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from cellscan.capture.registry import configured_device_capabilities

_CAPS = configured_device_capabilities()

# ---------------------------------------------------------------------------
# Frequency ranges
# ---------------------------------------------------------------------------

# TS 38.101-1 §5.1 "General": FR1 is 410 MHz - 7125 MHz, FR2 is
# 24250 MHz - 71000 MHz. cellscan is FR1-only; see NR_DL_BANDS for why.
FR1_LOW_HZ = 410_000_000
FR1_HIGH_HZ = 7_125_000_000
FR2_LOW_HZ = 24_250_000_000
FR2_HIGH_HZ = 71_000_000_000

# Receiver tuning range. Device data, not a 3GPP value: it lives with the
# backend's capabilities (cellscan/capture/ota_capabilities.py, which carries
# the sourcing and the model-variant TODO).
DEVICE_TUNE_LOW_HZ = _CAPS.tune_low_hz if _CAPS is not None else None
DEVICE_TUNE_HIGH_HZ = _CAPS.tune_high_hz if _CAPS is not None else None


class Duplex(Enum):
    """Duplex mode of an operating band. Mirrors the LTE table's column."""

    FDD = "FDD"
    TDD = "TDD"


# ---------------------------------------------------------------------------
# Channel raster — NR-ARFCN, TS 38.101-1 §5.4.2
# ---------------------------------------------------------------------------
#
# TS 38.101-1 §5.4.2.1 "NR-ARFCN and channel raster":
#
#     F_REF = F_REF-Offs + delta_F_Global * (N_REF - N_REF-Offs)
#
# with the parameters given by Table 5.4.2.1-1. Unlike LTE's EARFCN, N_REF is
# **global**: the three rows below partition the whole 0-100 GHz span and no
# band offset enters the formula, so an NR-ARFCN identifies a frequency
# without knowing the band. (TS 38.101-1 Table 5.4.2.3-1 additionally
# restricts, per band, which N_REF a *carrier* may use via a coarser
# per-band channel raster of 15 or 100 kHz. That table is TODO(spec) and is
# not needed by M11: the SSB sweep uses the GSCN raster below, not this one.)


@dataclass(frozen=True)
class NrArfcnRange:
    """One row of TS 38.101-1 Table 5.4.2.1-1."""

    f_low_hz: int          # inclusive lower edge of the row's frequency span
    f_high_hz: int         # exclusive upper edge of the row's frequency span
    delta_f_global_hz: int  # delta_F_Global
    f_ref_offs_hz: int     # F_REF-Offs
    n_ref_offs: int        # N_REF-Offs
    n_ref_min: int         # low end of the "Range of N_REF" column
    n_ref_max: int         # high end of the "Range of N_REF" column

    def __post_init__(self) -> None:
        # The three transcribed columns over-determine each other: N_REF-Offs
        # must map to F_REF-Offs, and N_REF_max must land just below the row's
        # upper edge. A transcription slip shows up here rather than as a
        # plausible wrong channel number.
        if self.n_ref_offs != self.n_ref_min:
            raise ValueError(
                f"Table 5.4.2.1-1 row at {self.f_low_hz} Hz: N_REF-Offs "
                f"{self.n_ref_offs} != N_REF min {self.n_ref_min}"
            )
        # F_REF-Offs anchors the row at its lower edge. The 24250-100000 MHz
        # row is anchored 80 kHz above its edge (24250.08 MHz, in the table),
        # so this is a "inside the row" check rather than an equality.
        if not (self.f_low_hz <= self.f_ref_offs_hz < self.f_high_hz):
            raise ValueError(
                f"Table 5.4.2.1-1 row at {self.f_low_hz} Hz: F_REF-Offs "
                f"{self.f_ref_offs_hz} is outside the row"
            )
        top = self.f_ref_offs_hz + self.delta_f_global_hz * (
            self.n_ref_max - self.n_ref_offs
        )
        if not (self.f_high_hz - self.delta_f_global_hz <= top < self.f_high_hz):
            raise ValueError(
                f"Table 5.4.2.1-1 row at {self.f_low_hz} Hz: N_REF max "
                f"{self.n_ref_max} maps to {top} Hz, not one step below "
                f"{self.f_high_hz} Hz"
            )


# TS 38.101-1 Table 5.4.2.1-1 "NR-ARFCN parameters for the global frequency
# raster", transcribed verbatim. Ordered by frequency; the ranges abut and do
# not overlap.
NR_ARFCN_RANGES: tuple[NrArfcnRange, ...] = (
    NrArfcnRange(
        f_low_hz=0,
        f_high_hz=3_000_000_000,
        delta_f_global_hz=5_000,
        f_ref_offs_hz=0,
        n_ref_offs=0,
        n_ref_min=0,
        n_ref_max=599_999,
    ),
    NrArfcnRange(
        f_low_hz=3_000_000_000,
        f_high_hz=24_250_000_000,
        delta_f_global_hz=15_000,
        f_ref_offs_hz=3_000_000_000,
        n_ref_offs=600_000,
        n_ref_min=600_000,
        n_ref_max=2_016_666,
    ),
    NrArfcnRange(
        f_low_hz=24_250_000_000,
        f_high_hz=100_000_000_000,
        delta_f_global_hz=60_000,
        # 24250.08 MHz, not 24250 MHz -- the 80 kHz offset is in the table and
        # is the reason this row's F_REF-Offs is exempted from the
        # "equals the row's lower edge" check in __post_init__ below.
        f_ref_offs_hz=24_250_080_000,
        n_ref_offs=2_016_667,
        n_ref_min=2_016_667,
        n_ref_max=3_279_165,
    ),
)

NRARFCN_MIN = NR_ARFCN_RANGES[0].n_ref_min
NRARFCN_MAX = NR_ARFCN_RANGES[-1].n_ref_max


# ---------------------------------------------------------------------------
# Synchronization raster — GSCN, TS 38.101-1 §5.4.3
# ---------------------------------------------------------------------------
#
# TS 38.101-1 §5.4.3.1 "Synchronization raster and numbering", Table
# 5.4.3.1-1 "GSCN parameters for the global frequency raster".
#
#   0 - 3000 MHz:
#       SS_REF = N * 1200 kHz + M * 50 kHz,  N = 1..2499,  M in {1, 3, 5}
#       GSCN   = 3N + (M - 3) / 2                          GSCN 2..7498
#   3000 - 24250 MHz:
#       SS_REF = 3000 MHz + N * 1.44 MHz,    N = 0..14756
#       GSCN   = 7499 + N                                  GSCN 7499..22255
#   24250 - 100000 MHz:
#       SS_REF = 24250.08 MHz + N * 17.28 MHz, N = 0..4383
#       GSCN   = 22256 + N                                 GSCN 22256..26639
#
# The M term is what makes the sub-3 GHz raster awkward and is the part most
# often got wrong: within one N, M = 1/3/5 place three candidate SSB centres
# 50 kHz apart, and (M-3)/2 maps them to consecutive GSCN. So GSCN is dense
# and monotonic in frequency even though N is not the whole story.

GSCN_SUB3_N_STEP_HZ = 1_200_000   # the "N * 1200 kHz" term
GSCN_SUB3_M_STEP_HZ = 50_000      # the "M * 50 kHz" term
GSCN_SUB3_M_VALUES: tuple[int, ...] = (1, 3, 5)  # "M in {1, 3, 5}"


@dataclass(frozen=True)
class GscnRange:
    """One row of TS 38.101-1 Table 5.4.3.1-1."""

    f_low_hz: int
    f_high_hz: int
    gscn_min: int
    gscn_max: int


GSCN_RANGES: tuple[GscnRange, ...] = (
    GscnRange(0, 3_000_000_000, 2, 7_498),
    GscnRange(3_000_000_000, 24_250_000_000, 7_499, 22_255),
    GscnRange(24_250_000_000, 100_000_000_000, 22_256, 26_639),
)

# Above 3 GHz the raster is a plain arithmetic progression; these are the
# "N * 1.44 MHz" and "N * 17.28 MHz" steps and their frequency origins.
GSCN_3G_TO_24G_STEP_HZ = 1_440_000
GSCN_3G_TO_24G_ORIGIN_HZ = 3_000_000_000
GSCN_3G_TO_24G_GSCN_OFFSET = 7_499
GSCN_ABOVE_24G_STEP_HZ = 17_280_000
GSCN_ABOVE_24G_ORIGIN_HZ = 24_250_080_000
GSCN_ABOVE_24G_GSCN_OFFSET = 22_256

GSCN_MIN = GSCN_RANGES[0].gscn_min
GSCN_MAX = GSCN_RANGES[-1].gscn_max


# ---------------------------------------------------------------------------
# Applicable SS raster entries per band — TS 38.104 Table 5.4.3.3-1
# ---------------------------------------------------------------------------


# Citation of record for every GscnRasterEntry below. The file holds the
# operator-supplied pasted text of the table, verbatim (see its three-line
# header for the provenance limit).
SS_RASTER_SOURCE = (
    "3GPP TS 38.104 v17.6.0 Table 5.4.3.3-1 "
    "(docs/spec/TS38104_v17.6.0_Table_5.4.3.3-1.txt)"
)

# Step value an explicit-list entry carries: the cell is not a range, so no
# step applies. Distinct from every legitimate range step (>= 1).
GSCN_EXPLICIT_LIST_STEP = 0


@dataclass(frozen=True)
class GscnRasterEntry:
    """One cell of TS 38.104 Table 5.4.3.3-1: a `<First>-<Step size>-<Last>`
    range, or an explicit GSCN list given by a table NOTE.

    An explicit list (``explicit_gscns`` non-empty) is how the table gives n38's
    15 kHz row (NOTE 2), n34, n39, n46 and n96. For such an entry ``first`` and
    ``last`` are the list's minimum and maximum, ``step`` is
    GSCN_EXPLICIT_LIST_STEP, and :meth:`gscns` returns exactly the list --
    never the range between its ends.

    The table lists, per band and per SSB subcarrier spacing / SS block
    pattern, which GSCN a UE actually has to search. That set is a **strict
    subset** of "every GSCN whose frequency lands inside the band" — the SSB
    occupies 20 resource blocks, so entries too close to a band edge are
    dropped, and some bands additionally thin the raster with a step size
    above 1 (n41 steps by 3). See :func:`cellscan.model.arfcn.enumerate_gscn`
    for how the two sets relate and which one to sweep.
    """

    ssb_scs_khz: int   # SSB subcarrier spacing this row applies to
    ss_block_pattern: str  # "Case A"/"Case C"/... , TS 38.213 §4.1
    first: int
    step: int
    last: int
    explicit_gscns: tuple[int, ...] = ()

    @classmethod
    def from_list(
        cls, ssb_scs_khz: int, ss_block_pattern: str, gscns: tuple[int, ...]
    ) -> "GscnRasterEntry":
        """An entry whose table cell is an explicit GSCN list (a NOTE)."""
        ordered = tuple(gscns)
        if not ordered:
            raise ValueError("an explicit GSCN list must not be empty")
        return cls(
            ssb_scs_khz, ss_block_pattern, ordered[0],
            GSCN_EXPLICIT_LIST_STEP, ordered[-1], ordered,
        )

    def __post_init__(self) -> None:
        if self.explicit_gscns:
            if (
                self.step != GSCN_EXPLICIT_LIST_STEP
                or list(self.explicit_gscns) != sorted(set(self.explicit_gscns))
                or self.first != self.explicit_gscns[0]
                or self.last != self.explicit_gscns[-1]
            ):
                raise ValueError(
                    "explicit GSCN list must be strictly ascending, with "
                    "first/last equal to its ends and step "
                    f"{GSCN_EXPLICIT_LIST_STEP}: {self.explicit_gscns}"
                )
            return
        if self.step < 1:
            raise ValueError(f"GSCN step size must be >= 1, got {self.step}")
        if (self.last - self.first) % self.step:
            raise ValueError(
                f"GSCN range {self.first}-<{self.step}>-{self.last} is not a "
                "whole number of steps"
            )

    def gscns(self) -> list[int]:
        """Every GSCN this table cell denotes."""
        if self.explicit_gscns:
            return list(self.explicit_gscns)
        return list(range(self.first, self.last + 1, self.step))


@dataclass(frozen=True)
class NrDlBand:
    """One downlink NR operating band.

    ``f_dl_low_hz``/``f_dl_high_hz`` are the band's downlink *edges* from
    TS 38.101-1 Table 5.2-1 — the extremes of the spectrum the band occupies,
    not channel centres (contrast the UTRA table, whose edges are centres).

    ``ss_raster`` holds the TS 38.104 Table 5.4.3.3-1 rows for this band. An
    empty tuple means the row has not been transcribed and is TODO(spec); it
    does not mean the band has no synchronization raster.
    """

    band: int
    f_dl_low_hz: int
    f_dl_high_hz: int
    duplex: Duplex
    ss_raster: tuple[GscnRasterEntry, ...]

    @property
    def name(self) -> str:
        return f"n{self.band}"


# TS 38.104 v17.6.0 Table 5.4.3.3-1 NOTE 2: the applicable SS raster entries
# for n38's 15 kHz Case A row are exactly these ten GSCN
# (docs/spec/TS38104_v17.6.0_Table_5.4.3.3-1.txt).
N38_NOTE2_GSCNS: tuple[int, ...] = (
    6432, 6443, 6457, 6468, 6479, 6493, 6507, 6518, 6532, 6543,
)

# NR downlink bands, TS 38.101-1 Table 5.2-1 (band edges and duplex mode) with
# the SS raster rows of TS 38.104 v17.6.0 Table 5.4.3.3-1 (SS_RASTER_SOURCE).
# Every SS raster row below was compared with the supplied table on 2026-10-09;
# the rows for n1, n3, n7, n8, n20, n28, n41 and n78 already matched it (the
# earlier citations named the table without a release), and n38 and n40 were
# corrected (D80).
#
# WHICH BANDS ARE HERE, AND WHY THE REST ARE NOT
# ----------------------------------------------
# Two filters were applied, in this order:
#
# 1. **Hardware reach.** Every FR2 band (24250-71000 MHz, TS 38.101-2) is
#    excluded outright: the OTA backend's receiver tops out at 6 GHz on the "-6" variants and
#    18 GHz on the "-18" variants, and FR2's floor is above both. This
#    exclusion does not depend on resolving the TODO(operator) above. The FR1
#    bands sitting at 5925-7125 MHz (n96, n102, n104) are excluded for the
#    same reason on a 6 GHz unit; they are the *only* bands whose inclusion
#    turns on the model suffix, and they are TODO(spec) regardless.
#
# 2. **Transcription confidence.** Of the FR1 bands the hardware can reach,
#    only those transcribed below are populated. The rest are TODO(spec) and
#    raise rather than being approximated, exactly as LTE_DL_BANDS does with
#    the untranscribed rows of TS 36.101 Table 5.7.3-1. The ten bands chosen
#    are the ones already present in this project's spectrum work: n1, n3,
#    n7, n8, n20 and n28 are the NR re-designations of the LTE bands in
#    the LTE model; n38/n40/n41 are TDD bands, and
#    n78 is the primary European 5G mid-band. A band absent here is a "go and
#    transcribe the row" condition, never a silent approximation.
NR_DL_BANDS: dict[int, NrDlBand] = {
    1: NrDlBand(
        band=1,
        f_dl_low_hz=2_110_000_000,
        f_dl_high_hz=2_170_000_000,
        duplex=Duplex.FDD,
        ss_raster=(GscnRasterEntry(15, "Case A", 5279, 1, 5419),),
    ),
    3: NrDlBand(
        band=3,
        f_dl_low_hz=1_805_000_000,
        f_dl_high_hz=1_880_000_000,
        duplex=Duplex.FDD,
        ss_raster=(GscnRasterEntry(15, "Case A", 4517, 1, 4693),),
    ),
    7: NrDlBand(
        band=7,
        f_dl_low_hz=2_620_000_000,
        f_dl_high_hz=2_690_000_000,
        duplex=Duplex.FDD,
        ss_raster=(GscnRasterEntry(15, "Case A", 6554, 1, 6718),),
    ),
    8: NrDlBand(
        band=8,
        f_dl_low_hz=925_000_000,
        f_dl_high_hz=960_000_000,
        duplex=Duplex.FDD,
        ss_raster=(GscnRasterEntry(15, "Case A", 2318, 1, 2395),),
    ),
    20: NrDlBand(
        band=20,
        f_dl_low_hz=791_000_000,
        f_dl_high_hz=821_000_000,
        duplex=Duplex.FDD,
        ss_raster=(GscnRasterEntry(15, "Case A", 1982, 1, 2047),),
    ),
    28: NrDlBand(
        band=28,
        f_dl_low_hz=758_000_000,
        f_dl_high_hz=803_000_000,
        duplex=Duplex.FDD,
        ss_raster=(GscnRasterEntry(15, "Case A", 1901, 1, 2002),),
    ),
    # n38: two rows (15 kHz Case A on the ten GSCN of NOTE 2, an explicit
    # list, not a range; 30 kHz Case C 6437 <1> 6538). Source:
    # 3GPP TS 38.104 v17.6.0 Table 5.4.3.3-1
    # (docs/spec/TS38104_v17.6.0_Table_5.4.3.3-1.txt). This resolves the
    # earlier TODO(spec): the disagreement it recorded (6432-6543 against
    # 6437-6538) is accounted for by the table, whose NOTE 2 list ends at 6432
    # and 6543 and whose 30 kHz Case C range is 6437-6538.
    38: NrDlBand(
        band=38,
        f_dl_low_hz=2_570_000_000,
        f_dl_high_hz=2_620_000_000,
        duplex=Duplex.TDD,
        ss_raster=(
            GscnRasterEntry.from_list(15, "Case A", N38_NOTE2_GSCNS),
            GscnRasterEntry(30, "Case C", 6437, 1, 6538),
        ),
    ),
    # n40: 15 kHz Case A 5756 <1> 5995 -- TS 38.104 v17.6.0 Table 5.4.3.3-1
    # (docs/spec/TS38104_v17.6.0_Table_5.4.3.3-1.txt). Corrected 2026-10-09:
    # this row was 30 kHz Case C 5762 <1> 5989 before (D80).
    40: NrDlBand(
        band=40,
        f_dl_low_hz=2_300_000_000,
        f_dl_high_hz=2_400_000_000,
        duplex=Duplex.TDD,
        ss_raster=(GscnRasterEntry(15, "Case A", 5756, 1, 5995),),
    ),
    41: NrDlBand(
        band=41,
        f_dl_low_hz=2_496_000_000,
        f_dl_high_hz=2_690_000_000,
        duplex=Duplex.TDD,
        ss_raster=(
            GscnRasterEntry(15, "Case A", 6246, 3, 6717),
            GscnRasterEntry(30, "Case C", 6252, 3, 6714),
        ),
    ),
    78: NrDlBand(
        band=78,
        f_dl_low_hz=3_300_000_000,
        f_dl_high_hz=3_800_000_000,
        duplex=Duplex.TDD,
        ss_raster=(GscnRasterEntry(30, "Case C", 7711, 1, 8051),),
    ),
}


def bands_within_device_range() -> list[int]:
    """Transcribed bands the OTA backend's receiver can tune end to end.

    Every populated row satisfies this today; the function exists so that
    adding a band outside the tuning range is caught by a test rather than by
    a capture that cannot be taken.
    """
    return [
        band
        for band, row in sorted(NR_DL_BANDS.items())
        if DEVICE_TUNE_LOW_HZ <= row.f_dl_low_hz
        and row.f_dl_high_hz <= DEVICE_TUNE_HIGH_HZ
    ]


# ---------------------------------------------------------------------------
# SS/PBCH block structure — TS 38.211 §7.4.3.1, Table 7.4.3.1-1
# ---------------------------------------------------------------------------
#
# Added in M11 Stage A. Everything below describes the *block*; the sequences
# that go into it are generated in cellscan/decoders/nr/sync_signals.py.
#
# Sourcing, per the §1.2 discipline already used in this module: no copy of
# TS 38.211 is on disk, so every value here was taken from this project's own
# reading of the clause and independently confirmed against the transcription
# in `external/srsRAN_4G/lib/src/phy/sync/` (`pss_nr.h`, `phy_common_nr.h`,
# `ssb.c`), which quotes the spec text of Table 7.4.3.1-1 verbatim in its
# comments. Where the two disagreed nothing would be recorded — they did not
# disagree on any value below. See docs/NR_DECODER.md §2.1.

# TS 38.211 Table 7.4.3.1-1: the SS/PBCH block is 4 OFDM symbols by
# 240 subcarriers (20 resource blocks).
SSB_N_SYMBOLS = 4
SSB_N_SUBCARRIERS = 240

# TS 38.211 §7.4.2.2.1: the PSS is a length-127 BPSK m-sequence.
PSS_LENGTH = 127

# TS 38.211 §7.4.2.2.1: three cyclic shifts, 43 apart, give N_ID^(2) in
# {0, 1, 2}. 43 = ceil(127 / 3), i.e. the shifts are as far apart as a
# length-127 sequence allows for three of them.
PSS_CYCLIC_SHIFT_STEP = 43
N_ID_2_VALUES = (0, 1, 2)

# TS 38.211 §7.4.2.2.1, the m-sequence generator:
#     x(i + 7) = (x(i + 4) + x(i)) mod 2
# i.e. the primitive polynomial x^7 + x^4 + 1 over GF(2). Recorded as the
# tap positions of the Fibonacci recursion, counted from the oldest state.
PSS_LFSR_TAPS = (0, 4)
PSS_LFSR_ORDER = 7

# TS 38.211 §7.4.2.2.1 initial condition, given in the spec as
#     [x(6) x(5) x(4) x(3) x(2) x(1) x(0)] = [1 1 1 0 1 1 0]
# and recorded here in ascending index order x(0)..x(6) so that it can be
# indexed directly. Reversing this by accident is the single easiest way to
# get the sequence's absolute phase wrong while keeping every correlation
# property intact — any non-zero seed of a primitive LFSR produces a cyclic
# shift of the *same* m-sequence — so it is tested against an independently
# generated reference in tests/test_nr_sync_signals.py rather than only
# against the module's own output.
PSS_LFSR_INIT_X0_FIRST = (0, 1, 1, 0, 1, 1, 1)

# TS 38.211 Table 7.4.3.1-1: PSS occupies symbol 0, subcarriers 56..182 of
# the block; SSS occupies symbol 2 over the same subcarriers. SSS generation
# is Stage B and is deliberately absent (CLAUDE.md §2), but the mapping
# constant is recorded here because the PSS detector's frequency-domain
# hypothesis depends on the PSS sitting *centred* in the block: subcarriers
# 56..182 have midpoint 119, against the block's own centre at 120, so the
# PSS is offset half a subcarrier low relative to SS_REF.
PSS_SYMBOL_INDEX = 0
SSS_SYMBOL_INDEX = 2
PSS_FIRST_SUBCARRIER = 56

# TS 38.213 §4.1: the SSB transmission periodicity a UE assumes during
# initial cell search is 20 ms. The set below is every periodicity the
# network may signal (TS 38.331 `ssb-periodicityServingCell`), used by the
# Stage A detector's fold-period sweep — the NR analogue of the WCDMA
# 2560-chip fold sweep in docs/WCDMA_DECODER.md §2.3, which exists so that
# the assumed periodicity cannot confirm itself.
SSB_PERIODICITIES_MS = (5, 10, 20, 40, 80, 160)
SSB_DEFAULT_PERIODICITY_MS = 20

# TS 38.213 §4.1: an SSB burst is confined to the first half-frame (5 ms) of
# the period in which it is transmitted.
SSB_HALF_FRAME_MS = 5

# TS 38.211 Table 7.4.3.1-1, Cases A, B and C — the only FR1 cases. Each
# entry is (base first-symbol indexes, symbol stride, n values). Cases D and
# E are FR2 (120 and 240 kHz SCS) and are excluded for the same hardware
# reason FR2 bands are excluded from NR_DL_BANDS.
#
#   Case A — 15 kHz SCS: {2, 8} + 14n; n = 0,1 at or below 3 GHz,
#            n = 0,1,2,3 within FR1 above 3 GHz.
#   Case B — 30 kHz SCS: {4, 8, 16, 20} + 28n; n = 0 at or below 3 GHz,
#            n = 0,1 within FR1 above 3 GHz.
#   Case C — 30 kHz SCS: {2, 8} + 14n; n = 0,1 at or below 3 GHz (2.3 GHz
#            for unpaired spectrum), n = 0,1,2,3 above it.
SSB_CASE_A = {"scs_khz": 15, "base": (2, 8), "stride": 14}
SSB_CASE_B = {"scs_khz": 30, "base": (4, 8, 16, 20), "stride": 28}
SSB_CASE_C = {"scs_khz": 30, "base": (2, 8), "stride": 14}

# SSB candidate-count (Lmax) boundaries, the quantities `ssb_file_test` /
# `tools/nr_ssb_windows_file` actually depend on when `-d tdd|fdd` is changed
# (M32, docs/ARCHITECTURE.md D77). Cited from the pinned srsRAN source in this
# repository, `external/srsRAN_4G/lib/src/phy/sync/ssb.c`, whose comments
# quote TS 38.213 §4.1 / TS 38.211 Table 7.4.3.1-1 (the same rows transcribed
# in the comment above); the specification text itself is not on disk.
#   ssb_first_symbol_caseC(), ssb.c:234-236: n = 0,1 (Lmax 4) when
#     (duplex == FDD and centre <= 3 GHz) or (duplex == TDD and centre <= 2.3
#     GHz); n = 0..3 (Lmax 8) otherwise.
#   ssb_first_symbol_caseA(), ssb.c:177-195: n = 0,1 (Lmax 4) at or below 3 GHz,
#     n = 0..3 (Lmax 8) above it.
# The duplex flag is read nowhere else in the SSB search (ssb.c: only the
# line 234 comparison and a log string), so two hypotheses with equal
# (SCS, Lmax) are the same search.
SSB_LMAX_SHORT = 4   # two n values x two base symbols
SSB_LMAX_LONG = 8    # four n values x two base symbols
SSB_CASE_C_FDD_SHORT_MAX_HZ = 3_000_000_000   # ssb.c:234 (FDD, "3e9")
SSB_CASE_C_TDD_SHORT_MAX_HZ = 2_300_000_000   # ssb.c:235 (TDD, "2.3e9")
SSB_CASE_A_SHORT_MAX_HZ = 3_000_000_000       # ssb.c:186 caseA (">3e9" gives 4 n values)


def ssb_case_c_lmax(duplex: str, centre_freq_hz: float) -> int:
    """Lmax `srsran_ssb_set_cfg` derives for the Case C pattern (the pattern
    `tools/nr_ssb_windows_file` and `ssb_file_test` always configure, for both
    SCS values) from the duplex flag and the `-f` centre frequency."""
    if duplex == "fdd":
        short = centre_freq_hz <= SSB_CASE_C_FDD_SHORT_MAX_HZ
    elif duplex == "tdd":
        short = centre_freq_hz <= SSB_CASE_C_TDD_SHORT_MAX_HZ
    else:
        raise ValueError(f"duplex must be 'fdd' or 'tdd', got {duplex!r}")
    return SSB_LMAX_SHORT if short else SSB_LMAX_LONG


def ssb_case_a_lmax(centre_freq_hz: float) -> int:
    """Lmax of the Case A pattern (15 kHz SCS) at this centre frequency."""
    return SSB_LMAX_SHORT if centre_freq_hz <= SSB_CASE_A_SHORT_MAX_HZ else SSB_LMAX_LONG


# -- SS block pattern as the search is configured (docs/ARCHITECTURE.md D81) --
# The band rows above carry the pattern as the TS 38.104 v17.6.0 Table
# 5.4.3.3-1 string ("Case A" / "Case C"; docs/spec/TS38104_v17.6.0_Table_5.4.3.3-1.txt).
# `tools/nr_ssb_windows_file -p` takes the letter and sets srsRAN's own
# `srsran_ssb_cfg_t.pattern` (`srsran_ssb_pattern_t`, phy_common_nr.h:355-360:
# A = 0 "FR1, 15 kHz SCS", B, C "FR1, 30 kHz SCS"). Case B is not in any
# in-scope band row (Table 5.4.3.3-1 lists A and C only for the in-scope bands)
# and the search does not support it.
# The pattern's own rule -- first symbols {2, 8} + 14n, n = 0,1 at or below
# 3 GHz and n = 0..3 above (Case A) -- is quoted in srsRAN's comment at
# `ssb.c:177-179` from TS 38.213 clause 4.1 / TS 38.211 Table 7.4.3.1-1.
# TODO(spec): clause 4.1 of TS 38.213 is not in the repository; the Case A
# rule rests on that srsRAN comment and on srsRAN's encoder and decoder
# agreeing with each other, not on an independent reading of the clause.
SS_BLOCK_PATTERN_CASE_A = "Case A"
SS_BLOCK_PATTERN_CASE_C = "Case C"
SS_BLOCK_PATTERN_LETTER = {SS_BLOCK_PATTERN_CASE_A: "A", SS_BLOCK_PATTERN_CASE_C: "C"}
SS_BLOCK_PATTERN_SEARCHABLE = tuple(SS_BLOCK_PATTERN_LETTER)
# The pattern the stock `ssb_file_test` and, by default, the native tool configure
# (`ssb_file_test.c:32`, `nr_ssb_windows_file.c`).
SS_BLOCK_PATTERN_TOOL_DEFAULT = SS_BLOCK_PATTERN_CASE_C
# The pattern a bare SCS implies when no band row is known (an `extra_centres`
# candidate or a decode with no hypothesis): the 15 kHz FR1 pattern is Case A
# (phy_common_nr.h:355) and the 30 kHz in-scope pattern is Case C (every
# in-scope 30 kHz row of NR_DL_BANDS).
SS_BLOCK_PATTERN_FOR_SCS = {15: SS_BLOCK_PATTERN_CASE_A, 30: SS_BLOCK_PATTERN_CASE_C}


def ss_block_lmax(pattern: str, duplex: str, centre_freq_hz: float) -> int:
    """Lmax `srsran_ssb_set_cfg` derives for (pattern, duplex flag, `-f`).
    Case A ignores the duplex flag (`ssb_first_symbol_caseA`, ssb.c:177-195)."""
    if pattern == SS_BLOCK_PATTERN_CASE_A:
        return ssb_case_a_lmax(centre_freq_hz)
    if pattern == SS_BLOCK_PATTERN_CASE_C:
        return ssb_case_c_lmax(duplex, centre_freq_hz)
    raise ValueError(f"unsupported SS block pattern {pattern!r}; expected one of {SS_BLOCK_PATTERN_SEARCHABLE}")


def stock_duplex_flag_for(pattern: str, label_duplex: str, centre_freq_hz: float) -> str | None:
    """The `-d` value to give the stock `ssb_file_test` (which always
    configures Case C) so that its Lmax equals the one `pattern` has at this
    centre, or ``None`` if neither flag does. For Case C itself the hypothesis's
    own duplex label is returned (today's behaviour). When both flags
    reproduce the target Lmax the label is kept. Case A at or below 3 GHz
    needs `fdd` (Lmax 4); above 3 GHz Case A and Case C are both Lmax 8 for
    either flag. Candidate first symbols are {2, 8} + 14n in Case A and
    Case C alike (ssb.c:177-195, 207-245)."""
    if pattern == SS_BLOCK_PATTERN_CASE_C:
        return label_duplex
    target = ss_block_lmax(pattern, label_duplex, centre_freq_hz)
    for flag in (label_duplex, "tdd", "fdd"):
        if ssb_case_c_lmax(flag, centre_freq_hz) == target:
            return flag
    return None


# ---------------------------------------------------------------------------
# SSS — TS 38.211 §7.4.2.3.1  (M11 Stage B)
# ---------------------------------------------------------------------------
#
# Sourced under the same discipline as the PSS constants above: this
# project's own reading of the clause, checked value by value against
# `external/srsRAN_4G/lib/src/phy/sync/sss_nr.c`, which carries an
# independent transcription. Nothing below is recorded where the two
# disagreed; they did not disagree. See docs/NR_DECODER.md §3.1.
#
# The clause, quoted:
#
#     d_SSS(n) = [1 - 2 x0((n + m0) mod 127)] * [1 - 2 x1((n + m1) mod 127)]
#     m0 = 15 * floor(N_ID^(1) / 112) + 5 * N_ID^(2)
#     m1 = N_ID^(1) mod 112
#     0 <= n < 127
#
#     x0(i + 7) = (x0(i + 4) + x0(i)) mod 2
#     x1(i + 7) = (x1(i + 1) + x1(i)) mod 2
#     [x0(6) x0(5) x0(4) x0(3) x0(2) x0(1) x0(0)] = [0 0 0 0 0 0 1]
#     [x1(6) x1(5) x1(4) x1(3) x1(2) x1(1) x1(0)] = [0 0 0 0 0 0 1]

SSS_LENGTH = 127

# TS 38.211 §7.4.2.1: N_ID^(1) in {0, ..., 335}, N_ID^(2) in {0, 1, 2}, and
#     N_ID^cell = 3 * N_ID^(1) + N_ID^(2)
# so PCI runs 0..1007 — *not* LTE's 0..503 (TS 36.211 §6.11, 168 groups of
# three). This is the range widening recorded in docs/NR_DECODER.md §3.4.
N_ID_1_COUNT = 336
NR_PCI_COUNT = N_ID_1_COUNT * len(N_ID_2_VALUES)  # 1008
NR_PCI_MAX = NR_PCI_COUNT - 1  # 1007

# The two m-sequence generators of §7.4.2.3.1, as Fibonacci tap positions
# counted from the oldest state. x0 uses x^7 + x^4 + 1 — the *same*
# polynomial as the PSS — and x1 uses x^7 + x + 1.
#
# The two are NOT reciprocals of each other (the reciprocal of x^7 + x^4 + 1
# is x^7 + x^3 + 1, which is the polynomial the PSS module's Galois
# cross-check uses). They are a **preferred pair**: x1 is x0 decimated by
# 57 = 2^6 - 2^3 + 1, up to a cyclic shift. That is the property that makes
# the SSS a Gold code with a three-valued cross-correlation floor of
# 2^((7+1)/2) + 1 = 17, and it is asserted directly in tests/test_nr_sss.py
# rather than recorded as a claim here.
SSS_X0_LFSR_TAPS = (0, 4)
SSS_X1_LFSR_TAPS = (0, 1)

# Both initial conditions are [x(6)..x(0)] = [0 0 0 0 0 0 1], recorded here
# in ascending index order x(0)..x(6) as PSS_LFSR_INIT_X0_FIRST is. Note this
# is NOT the PSS's initial condition: the PSS seeds [1 1 1 0 1 1 0] and the
# SSS seeds a single 1 in x(0), so even though x0 and the PSS share a
# polynomial they are at different phases of the same m-sequence.
SSS_LFSR_INIT_X0_FIRST = (1, 0, 0, 0, 0, 0, 0)
SSS_LFSR_INIT_X1_FIRST = (1, 0, 0, 0, 0, 0, 0)

# The shift formulas' literal coefficients. 112 = ceil(336 / 3) partitions
# the 336 values of N_ID^(1) into three m0 blocks of 112; within a block m1
# runs over all 112 values, so (m0, m1) is a bijection onto N_ID^(1) for a
# fixed N_ID^(2), which is what makes all 336 sequences distinct.
SSS_M0_BLOCK = 112
SSS_M0_STEP_N_ID_1 = 15
SSS_M0_STEP_N_ID_2 = 5

# TS 38.211 Table 7.4.3.1-1: SSS occupies symbol 2 of the block over
# subcarriers 56..182 — the same subcarriers as the PSS in symbol 0. That
# co-location is what makes a PSS-derived channel estimate usable on the
# SSS without any frequency interpolation (docs/NR_DECODER.md §3.2).
SSS_FIRST_SUBCARRIER = 56

# ---------------------------------------------------------------------------
# OFDM symbol timing — TS 38.211 §5.3.1
# ---------------------------------------------------------------------------
#
#     N_u    = 2048 * kappa * 2^-mu          (useful symbol, samples of T_c)
#     N_CP   =  144 * kappa * 2^-mu          (normal cyclic prefix)
#              + 16 * kappa   for l = 0 and l = 7 * 2^mu
#     kappa  = 64,  T_c = 1 / (480000 * 4096) s
#
# Both N_u and the normal N_CP carry the same 2^-mu, so their *ratio* is
# independent of the subcarrier spacing. Recorded as that ratio, exactly,
# because it is what the Stage B detector needs: given the PSS symbol's
# arrival, the SSS symbol body starts two symbol periods later.
CP_NORMAL_OVER_USEFUL = 144 / 2048  # = 0.0703125 exactly, a dyadic rational

# The extra 16*kappa is attached only to l = 0 and l = 7 * 2^mu. No FR1 SSB
# candidate first-symbol position puts any of the block's four symbols on
# either of those — asserted in tests/test_nr_sync_signals.py rather than
# assumed — so the Stage B detector uses the normal CP unconditionally and
# this constant exists to make that claim checkable.
CP_EXTRA_LONG_SYMBOLS_PER_HALF_SUBFRAME = (0, 7)

# ---------------------------------------------------------------------------
# MIB field geometry — TS 38.331 §6.2.2, the MIB information element
# ---------------------------------------------------------------------------
#
# No copy of TS 38.331 is on disk, so §1.2's discipline applies: recorded only
# where two independent transcriptions agree. The second is srsRAN_4G's own
# bit-by-bit pack/unpack of the same IE
# (external/srsRAN_4G/lib/src/phy/phch/pbch_msg_nr.c
# srsran_pbch_msg_nr_mib_pack(), whose comments name each field and its width),
# which is a genuinely independent reading of the clause by other people. Every
# width below is identical in both, and the two orderings agree field for
# field.
#
#   MIB ::= SEQUENCE {
#       systemFrameNumber          BIT STRING (SIZE (6))   -- 6 MSBs; the 4
#                                                          -- LSBs ride in the
#                                                          -- PBCH transport
#                                                          -- block's own bits
#       subCarrierSpacingCommon    ENUMERATED {scs15or60, scs30or120}
#       ssb-SubcarrierOffset       INTEGER (0..15)
#       dmrs-TypeA-Position        ENUMERATED {pos2, pos3}
#       pdcch-ConfigSIB1           PDCCH-ConfigSIB1
#       cellBarred                 ENUMERATED {barred, notBarred}
#       intraFreqReselection       ENUMERATED {allowed, notAllowed}
#       spare                      BIT STRING (SIZE (1))
#   }
MIB_SFN_BITS = 10
MIB_SFN_MSB_BITS = 6          # carried in the MIB IE itself
MIB_SFN_LSB_BITS = 4          # carried in the PBCH payload, not the MIB IE
MIB_SFN_MAX = (1 << MIB_SFN_BITS) - 1  # 1023

# TS 38.331: ssb-SubcarrierOffset is a 4-bit IE. In FR1 k_SSB is 5 bits, and
# the missing MSB is one of the PBCH transport block's extra bits (TS 38.213
# §4.1), which is why srsRAN reports `ssb_offset = k_ssb_msb << 4 | ssb-
# SubcarrierOffset` and prints the *assembled* 5-bit value. Both are kept
# separately by the parser: the 4-bit number is the IE, the 5-bit number is
# k_SSB, and conflating them would misreport one of the two.
MIB_SSB_SUBCARRIER_OFFSET_BITS = 4
MIB_SSB_SUBCARRIER_OFFSET_MAX = (1 << MIB_SSB_SUBCARRIER_OFFSET_BITS) - 1  # 15
K_SSB_FR1_BITS = 5
K_SSB_FR1_MAX = (1 << K_SSB_FR1_BITS) - 1  # 31

# TS 38.213 §13: pdcch-ConfigSIB1 is 8 bits, the 4 MSBs selecting a
# CORESET#0 configuration and the 4 LSBs a searchSpace#0 configuration --
# *when the SSB has a Type0-PDCCH CSS set at all*. **Corrected 2026-10-11:**
# this comment used to say a whole-field value of 0 meant "no CORESET#0 ...
# the one value that decides whether Stage E (SIB1) is reachable". That was
# wrong. Whether the SSB has a Type0-PDCCH CSS set is decided by k_SSB (the
# constants below), not by pdcch-ConfigSIB1 being zero or non-zero; see
# docs/NR_DECODER.md §7 and docs/ARCHITECTURE.md D82.
PDCCH_CONFIG_SIB1_BITS = 8
CORESET_ZERO_INDEX_BITS = 4
SEARCH_SPACE_ZERO_INDEX_BITS = 4

# ---------------------------------------------------------------------------
# k_SSB decides whether an SSB has a Type0-PDCCH CSS set (added 2026-10-11).
#
# PROVENANCE LIMIT: the TS 38.213 clause 13 text is NOT in this repository.
# The rule below is the orchestrator's recall of TS 38.213 clause 13 and
# Table 13-16, corroborated by one web rendering
# (https://itecspec.com/3gpp/38.213/s/13), NOT operator-supplied text and NOT
# verified against the published specification.
# TODO(spec): obtain the TS 38.213 clause 13 text (and Table 13-16) and
# record it under docs/spec/ before treating these values as verified.
#
# The rule: from the MIB the UE determines that a CORESET for the Type0-PDCCH
# CSS set is present if k_SSB <= 23 (FR1) / <= 11 (FR2), and not present if
# k_SSB > 23 (FR1) / > 11 (FR2). When it is not present, pdcch-ConfigSIB1 is
# NOT a CORESET#0 / searchSpace#0 index pair:
#   * FR1 k_SSB 24..29: it points (Table 13-16) at the GSCN offset of another
#     SSB that does have a Type0-PDCCH CSS set;
#   * FR1 k_SSB 30: reserved;
#   * FR1 k_SSB 31: no SS/PBCH block with an associated Type0-PDCCH CSS set
#     exists in the GSCN range [N_ref - N_start, N_ref + N_end], where N_start
#     and N_end are the controlResourceSetZero and searchSpaceZero values.
K_SSB_TYPE0_PDCCH_MAX_FR1 = 23
K_SSB_TYPE0_PDCCH_MAX_FR2 = 11
K_SSB_OTHER_SSB_FIRST_FR1 = 24
K_SSB_OTHER_SSB_LAST_FR1 = 29
K_SSB_RESERVED_FR1 = 30
K_SSB_NO_TYPE0_PDCCH_IN_GSCN_RANGE_FR1 = 31

# The `type0_pdcch` status vocabulary reported in CellReport.extra and the
# NR confirmation record.
TYPE0_PDCCH_PRESENT = "present"
TYPE0_PDCCH_OTHER_SSB_OFFSET = "other_ssb_offset"
TYPE0_PDCCH_RESERVED = "reserved"
TYPE0_PDCCH_NONE_IN_GSCN_RANGE = "none_in_gscn_range"


@dataclass(frozen=True)
class Coreset0Row:
    """One row of TS 38.213 Table 13-4 / 13-4A ({30, 30} kHz SS/PBCH block and
    PDCCH SCS)."""

    index: int
    multiplexing_pattern: int
    n_rb: int
    n_symb: int
    offset_rb: int


# TS 38.213 Table 13-4: CORESET for Type0-PDCCH search space set when
# {SS/PBCH block, PDCCH} SCS is {30, 30} kHz, frequency bands with minimum
# channel bandwidth 5 MHz or 10 MHz. Operator-supplied pasted text, release
# not stated, recorded verbatim in docs/spec/TS38213_Table_13-4.txt; not
# retrieved or verified against the published PDF by this project.
# TODO(spec): confirm the release and verify against the published table.
_T13_4_ROWS = (
    (0, 1, 24, 2, 0), (1, 1, 24, 2, 1), (2, 1, 24, 2, 2), (3, 1, 24, 2, 3),
    (4, 1, 24, 2, 4), (5, 1, 24, 3, 0), (6, 1, 24, 3, 1), (7, 1, 24, 3, 2),
    (8, 1, 24, 3, 3), (9, 1, 24, 3, 4), (10, 1, 48, 1, 12),
    (11, 1, 48, 1, 14), (12, 1, 48, 1, 16), (13, 1, 48, 2, 12),
    (14, 1, 48, 2, 14), (15, 1, 48, 2, 16),
)
TS38213_TABLE_13_4: tuple[Coreset0Row, ...] = tuple(
    Coreset0Row(*row) for row in _T13_4_ROWS
)

# TS 38.213 Table 13-4A: same, for bands operated with shared spectrum channel
# access. Rows 8-15 are Reserved (None). Same provenance as Table 13-4.
_T13_4A_ROWS = (
    (0, 1, 48, 1, 0), (1, 1, 48, 1, 1), (2, 1, 48, 1, 2), (3, 1, 48, 1, 3),
    (4, 1, 48, 2, 0), (5, 1, 48, 2, 1), (6, 1, 48, 2, 2), (7, 1, 48, 2, 3),
)
TS38213_TABLE_13_4A: tuple[Coreset0Row | None, ...] = tuple(
    Coreset0Row(*row) for row in _T13_4A_ROWS
) + (None,) * 8


def coreset0_30_30(index: int, shared_spectrum: bool = False) -> Coreset0Row | None:
    """Table 13-4 (or 13-4A when `shared_spectrum`) row for a 4-bit
    controlResourceSetZero `index`; `None` for a Reserved row (13-4A rows
    8-15). Raises ValueError for an index outside 0..15."""
    if not 0 <= index <= 15:
        raise ValueError(f"controlResourceSetZero index {index} outside 0..15")
    table = TS38213_TABLE_13_4A if shared_spectrum else TS38213_TABLE_13_4
    return table[index]


# TS 38.331: subCarrierSpacingCommon is one bit selecting scs15or60 or
# scs30or120; in FR1 that resolves to 15 or 30 kHz.
SUBCARRIER_SPACING_COMMON_FR1_KHZ = (15, 30)


# ---------------------------------------------------------------------------
# SIB1 cell-identity field geometry — TS 38.331 §6.3.2 (SIB1,
# CellAccessRelatedInfo, PLMN-IdentityInfo) and TS 23.003 §19.6, the widths
# M11 Stage E needs to turn a decoded SIB1 into a CellReport.
#
# §1.2's sourcing discipline again: no copy of TS 38.331 or TS 23.003 is on
# disk, so each width below is recorded only where this project's reading of
# the clause and a second, independent implementation agree. The second is
# srsRAN_4G's generated ASN.1 for the same release
# (external/srsRAN_4G/lib/include/srsran/asn1/rrc_nr.h: `cell_id` is
# `fixed_bitstring<36>`, `tracking_area_code` is `fixed_bitstring<24>`), which
# is a machine transcription of the published module rather than a human
# recollection of it. Every width agrees.
#
#   PLMN-IdentityInfo ::= SEQUENCE {
#       plmn-IdentityList   SEQUENCE (SIZE (1..maxPLMN)) OF PLMN-Identity,
#       trackingAreaCode    TrackingAreaCode      OPTIONAL,
#       ranac               RAN-AreaCode          OPTIONAL,
#       cellIdentity        CellIdentity,
#       cellReservedForOperatorUse  ENUMERATED {reserved, notReserved},
#       ...
#   }
#   CellIdentity     ::= BIT STRING (SIZE (36))
#   TrackingAreaCode ::= BIT STRING (SIZE (24))

# The NR Cell Identity (NCI). **36 bits, not LTE's 28** (TS 36.331's
# CellIdentity is BIT STRING (SIZE (28))). Nine hex digits, so
# `docs/PLUGIN_CONTRACT.md` §3's NR row renders it as e.g. "0x001234501".
NR_CELL_IDENTITY_BITS = 36
NR_CELL_IDENTITY_MAX = (1 << NR_CELL_IDENTITY_BITS) - 1
NR_CELL_IDENTITY_HEX_DIGITS = NR_CELL_IDENTITY_BITS // 4  # 9

# **The NCI is not decomposable from SIB1 alone.** TS 23.003 §19.6 splits it
# into a gNB Identifier of 22..32 bits and a Cell Identifier filling the rest,
# but `gNB-ID-Length` is an operator configuration carried over NGAP and in
# OAM -- it is *not* broadcast in SIB1 or anywhere else on the downlink. LTE's
# 20/8 split is fixed by TS 36.300 for a macro eNB and can therefore be
# applied to any decoded cellIdentity; NR's cannot. This is the whole reason
# `cellscan/store.py::_split_cell_id()` returns (None, None) for "nr5g":
# splitting would require assuming a length, and CLAUDE.md rule 8 forbids the
# guess. The bounds are recorded so a future caller that *is* told the length
# out of band can range-check it.
NR_GNB_ID_MIN_BITS = 22
NR_GNB_ID_MAX_BITS = 32

# TS 38.331 TrackingAreaCode. **24 bits, against LTE's 16** (TS 36.331
# `trackingAreaCode BIT STRING (SIZE (16))`), so an NR TAC can exceed 65535
# and the shared `CellReport.tac_lac` column must not be validated against
# LTE's range.
NR_TRACKING_AREA_CODE_BITS = 24
NR_TRACKING_AREA_CODE_MAX = (1 << NR_TRACKING_AREA_CODE_BITS) - 1

# TS 38.331 PLMN-Identity: `mcc` is 3 digits and OPTIONAL, `mnc` is 2 or 3
# digits and mandatory. `mcc` may be absent only for a PLMN that inherits the
# MCC of the preceding entry in the same list, so **the first entry having no
# MCC is malformed**, and a decoder that reports a PLMN from it would be
# reporting an operator it did not read. That is the shape a byte-misaligned
# UPER decode takes here in practice -- see docs/NR_DECODER.md §6.5.
PLMN_MCC_DIGITS = 3
PLMN_MNC_DIGITS = (2, 3)


# ---------------------------------------------------------------------------
# SIB1 capture geometry (M14, docs/ARCHITECTURE.md D83, added 2026-10-11).
#
# `tools/nr_sib1_file` needs the whole Type0-PDCCH CORESET#0 inside the
# capture, not just the SS/PBCH block. NrPlugin(sib1=True) therefore declares
# 30.72 MS/s instead of the MIB-only 15.36 MS/s. The tool accepts a CORESET
# only if it lies within +/-48 % of the capture bandwidth
# (tools/nr_sib1_file/README.md "Sample rates"; NR_SIB1_TOOL_FIT_FRACTION), i.e.
# +/-0.48 * 30.72 MHz = +/-14.75 MHz of a capture centred on the SSB.
#
# Worst-case extent of every CORESET#0 row, relative to the SSB centre. The
# SSB's lowest subcarrier is at -120 * SCS_ssb; the CORESET starts offset_rb
# resource blocks (of the PDCCH SCS) below the common RB overlapping the SSB's
# first RB (up to one further RB for the unaligned grid, counted below) and is
# n_rb resource blocks wide:
#   {SSB 15, PDCCH 15} 96 RB, offset 38 (srsRAN coreset_zero_15_15 index 12-14;
#       lib/src/phy/common/phy_common_nr.c, TS 38.213 Table 13-1):
#       width 96*180 kHz = 17.28 MHz; low edge -1.8 - 38*0.18 - 0.18 = -8.82 MHz,
#       high edge +8.46 MHz.
#   {SSB 15, PDCCH 30} 48 RB, offset 20 (coreset_zero_15_30, Table 13-2):
#       width 48*360 kHz = 17.28 MHz; low -1.8 - 20*0.36 - 0.36 = -9.36 MHz,
#       high +7.92 MHz.
#   {SSB 30, PDCCH 15} 96 RB, offset 28 (coreset_zero_30_15, Table 13-3):
#       width 17.28 MHz; low -3.6 - 28*0.18 - 0.18 = -8.82 MHz, high +8.46 MHz.
#   {SSB 30, PDCCH 30} 48 RB, offset up to 16 (Table 13-4 rows 12 and 15):
#       width 17.28 MHz; low -3.6 - 16*0.36 - 0.36 = -9.72 MHz, high +7.56 MHz.
# Every extreme (|edge| <= 9.72 MHz) is inside 14.75 MHz, so no row of any of
# the four tables fails the tool's +/-48 % rule at 30.72 MS/s and
# `coreset_outside_capture` is not expected for a capture centred on the SSB.
# The tool also needs rate/PDCCH-SCS in {128 .. 4096}: 30.72e6/30e3 = 1024 and
# 30.72e6/15e3 = 2048 are both on its list. (TS 38.213 Tables 13-1..13-4,
# srsRAN's tables, and the tool README; the 15 kHz rows are srsRAN's, the
# {30,30} rows are the operator-supplied Table 13-4 text, TODO(spec) as above.)
NR_SIB1_CAPTURE_RATE_HZ = 30_720_000.0
NR_SIB1_TOOL_FIT_FRACTION = 0.48

# Shared-spectrum Table 13-4A is deliberately never selected: no in-scope band
# (n1, n3, n7, n8, n20, n28, n38, n40, n41, n78) is a shared-spectrum-access
# band. `coreset0_30_30(..., shared_spectrum=False)` is the only call made.

# ---------------------------------------------------------------------------
# nr_sib1_file invocation parameters used by NrPlugin(sib1=True) (M14, D83).
# Project parameters from measurements, NOT 3GPP values.
#
# The default DMRS correlation gate can discard marginal candidates. Disable
# it and require repeated CRC-checked occasions to limit chance acceptance.
NR_SIB1_TOOL_CORR_THR = -1
# Track timing to compensate receiver sample-clock drift over long captures.
NR_SIB1_TOOL_TIMING_TRACK = True
# Frames swept from the start of the file. The tool's own default (32 frames,
# 320 ms) covers only two occasions at a 160 ms SIB1 repetition and a sixteenth
# of the plugin's 5 s dwell; the acceptance rule below needs repeated occasions.
# 2100 frames (21 s) exceeds every dwell this project uses; the tool stops at
# end of file (`slots_skipped_eof`). A project parameter, not a 3GPP value; the
# The limit is a project parameter, not a 3GPP value.
NR_SIB1_TOOL_MAX_FRAMES = 2100
# Never passed from the plugin: --assume-mib, --force-dci, --force-phase,
# --occasion-profile and the other forced or profile modes. They are
# diagnostic only (a synthetic control reproduced a WRONG payload under a
# wrong-RV hypothesis; the TB CRC is 16 bits for small blocks).

# An identity is filled only when accepted SIB1 transport blocks giving the
# SAME identity were seen in at least this many occasions in total (sum of the
# tool's `occurrences` over the agreeing accepted blocks). With the correlation
# gate off, a chance DCI plus a chance PDSCH pass is possible and the TB CRC
# is only 16 bits for blocks of up to 3824 bits (24 bits above). Orchestrator
# decision 2026-10-11; a project parameter.
NR_SIB1_MIN_OCCURRENCES = 2
