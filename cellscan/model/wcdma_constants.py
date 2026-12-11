# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spec-sourced WCDMA/UMTS FDD constants.

Per CLAUDE.md rule 1, every constant carries an inline comment naming the
spec, release, and clause it came from. Values were transcribed from
3GPP TS 25.213 V19.0.0 (2025-09) and 3GPP TS 25.211, not from recall.

M12 Stage A needs only the physical-layer timing grid and the primary
synchronisation code's length. Scrambling-code and SSC constants belong to
Stages B and C and are deliberately absent (CLAUDE.md §2: no scaffolding
for work that is not authorized yet).
"""

from __future__ import annotations

from dataclasses import dataclass

# TS 25.213 V19.0.0 §5.3.1 "Modulating chip rate": "The modulating chip
# rate is 3.84 Mcps." Quoted verbatim from the spec text, not derived.
CHIP_RATE_CPS = 3_840_000.0

# TS 25.211 §7 (frame structure). A radio frame is 10 ms and is divided
# into 15 slots. At 3.84 Mcps that is 38400 chips per frame and 2560 chips
# per slot; both are stated directly in TS 25.211 as well as being the
# arithmetic consequence of the chip rate.
SLOTS_PER_FRAME = 15
CHIPS_PER_SLOT = 2560
CHIPS_PER_FRAME = CHIPS_PER_SLOT * SLOTS_PER_FRAME  # 38400
RADIO_FRAME_S = 0.010

# TS 25.213 V19.0.0 §5.2.3.1: the PSC is a length-256 generalised
# hierarchical Golay sequence, built from a length-16 sequence `a`
# repeated 16 times under a length-16 sign pattern.
PSC_LENGTH_CHIPS = 256

# TS 25.211 §5.3.3.5 "Synchronisation Channel (SCH)": the primary SCH is
# transmitted over the first 256 chips of each slot. This is what makes
# the PSC correlation peak train slot-periodic.
SCH_CHIPS_PER_SLOT = PSC_LENGTH_CHIPS

# Nominal FDD channel raster and channel bandwidth. TS 25.101 §5.4.4 gives
# the UARFCN raster as 200 kHz; the 5 MHz nominal channel carries a root
# raised cosine spectrum with roll-off 0.22 (TS 25.101 §6.8.1), giving an
# occupied bandwidth of 3.84 * 1.22 = 4.6848 MHz.
CHANNEL_RASTER_HZ = 200_000.0
NOMINAL_CHANNEL_BANDWIDTH_HZ = 5_000_000.0
RRC_ROLLOFF = 0.22  # TS 25.101 §6.8.1, "chip impulse response" alpha
OCCUPIED_BANDWIDTH_HZ = CHIP_RATE_CPS * (1.0 + RRC_ROLLOFF)  # 4.6848 MHz

# Sample rates that are exact integer multiples of the chip rate *and*
# exact integer decimations of the receiver's 61.44 MHz raw clock
# (docs/CAPTURE_INTERFACE.md §3). 61.44 / 8 = 7.68 = 2 chips/sample;
# 61.44 / 16 = 3.84 = 1 chip/sample. Unlike GSM there is no resampling
# problem at all.
SAMPLES_PER_CHIP_AT_7M68 = 2
SAMPLES_PER_CHIP_AT_3M84 = 1


# ---------------------------------------------------------------------------
# UTRA FDD downlink band table
# ---------------------------------------------------------------------------

# 3GPP TS 25.101 V19.0.0 (2025-07) §5.4.2 "Channel raster": "The channel
# raster is 200 kHz, for all bands which means that the centre frequency must
# be an integer multiple of 200 kHz." The clause continues: "In addition a
# number of additional centre frequencies are specified according to table
# 5.1A, which means that the centre frequencies for these channels are shifted
# 100 kHz relative to the general raster."
#
# Those additional 100 kHz-shifted channels are the reason UARFCN_STEP_HZ is
# not the whole story for every band. They exist for bands II, IV, V, VI, VII,
# X, XII, XIII, XIV, XIX, XXV, XXVI and XXXII. **Bands I and VIII have none** --
# Table 5.2's "Additional" column reads "-" for both -- so for the only two
# bands transcribed here the raster is strictly 200 kHz with no exceptions.
# Any band added below that *does* have additional channels must carry them
# explicitly; do not assume the general raster covers it.
UARFCN_STEP_HZ = 200_000

# TS 25.101 §5.4.3 "Channel number":
#     Downlink: N_D = 5 * (F_DL - F_DL_Offset)   [F_DL in MHz]
# i.e. five UARFCNs per MHz, which is the 200 kHz raster restated.
UARFCN_PER_MHZ = 5

# TS 25.101 §5.4.1 "Channel spacing": "The nominal channel spacing is 5 MHz,
# but this can be adjusted to optimise performance in a particular deployment
# scenario." The raster, not the spacing, is what constrains a centre
# frequency -- which is exactly the distinction M12 Stage A2 turns on.
NOMINAL_CHANNEL_SPACING_HZ = 5_000_000.0


@dataclass(frozen=True)
class UtraDlBand:
    """One downlink row of TS 25.101 Table 5.1, with Table 5.2's N_D range.

    Two tables are needed because neither is sufficient alone: Table 5.1 gives
    the formula offset and the carrier frequency range in MHz, Table 5.2 gives
    the UARFCN range the UE must support. They are transcribed together and
    ``__post_init__`` checks that they agree through the §5.4.3 formula --
    a transcription error in either shows up as a mismatch rather than as a
    plausible wrong channel number.

    ``f_dl_offset_hz`` may be negative (bands XII, XIII, XIV, XX in Table 5.1),
    so it is stored signed. Uplink columns are deliberately omitted: cellscan
    decodes downlink only (CLAUDE.md §1).

    ``has_additional_channels`` records whether TS 25.101 Table 5.1A defines
    100 kHz-shifted channels for this band. It is False for both bands
    transcribed here and is present so that a future band with additional
    channels cannot be added without the fact being stated.
    """

    band: int
    f_dl_offset_hz: int       # F_DL_Offset, TS 25.101 Table 5.1
    f_dl_low_hz: int          # F_DL_low, TS 25.101 Table 5.1
    f_dl_high_hz: int         # F_DL_high, TS 25.101 Table 5.1
    n_dl_min: int             # low end of the DL "General" column, Table 5.2
    n_dl_max: int             # high end of the DL "General" column, Table 5.2
    has_additional_channels: bool  # TS 25.101 Table 5.1A

    def __post_init__(self) -> None:
        # The two transcribed tables must agree through §5.4.3's formula at
        # both ends of the band. This is the whole point of transcribing both.
        for hz, expected in (
            (self.f_dl_low_hz, self.n_dl_min),
            (self.f_dl_high_hz, self.n_dl_max),
        ):
            got = (hz - self.f_dl_offset_hz) // (1_000_000 // UARFCN_PER_MHZ)
            if got != expected:
                raise ValueError(
                    f"band {self.band}: TS 25.101 §5.4.3 maps {hz} Hz to UARFCN "
                    f"{got}, but Table 5.2 says {expected} — transcription error"
                )
        # §5.4.2: every general-raster centre is an integer multiple of 200 kHz,
        # which requires the band edges themselves to be.
        for hz in (self.f_dl_low_hz, self.f_dl_high_hz):
            if hz % UARFCN_STEP_HZ:
                raise ValueError(
                    f"band {self.band}: {hz} Hz is not a multiple of the "
                    f"{UARFCN_STEP_HZ} Hz channel raster (TS 25.101 §5.4.2)"
                )


# Downlink rows of 3GPP TS 25.101 V19.0.0 §5.4.3 Table 5.1 ("UARFCN definition
# (general)") and §5.4.4 Table 5.2 ("UTRA Absolute Radio Frequency Channel
# Number"), downloaded from the 3GPP archive on 2026-08-22 and read directly.
# Nothing here is recalled.
#
# ONLY UMTS-B1 and UMTS-B8 are populated, per CLAUDE.md rule 1. Bands II-VII,
# IX-XIV, XIX-XXII, XXV, XXVI and XXXII are TODO(spec): transcribe from the
# document when a capture actually needs one. Do not fill them in from memory,
# and note that several of them (III/IX, I/X, II/XXV) have overlapping or
# identical downlink ranges — band X's DL range is *exactly* band I's — so
# adding them makes band= genuinely load-bearing here, the same way M1b made
# it load-bearing for LTE.
UTRA_DL_BANDS: dict[int, UtraDlBand] = {
    1: UtraDlBand(                      # TS 25.101 Table 5.1/5.2, Band I (2100)
        band=1,
        f_dl_offset_hz=0,
        f_dl_low_hz=2_112_400_000,
        f_dl_high_hz=2_167_600_000,
        n_dl_min=10562,
        n_dl_max=10838,
        has_additional_channels=False,  # Table 5.2 DL "Additional" column: "-"
    ),
    8: UtraDlBand(                      # TS 25.101 Table 5.1/5.2, Band VIII (900)
        band=8,
        f_dl_offset_hz=340_000_000,
        f_dl_low_hz=927_400_000,
        f_dl_high_hz=957_600_000,
        n_dl_min=2937,
        n_dl_max=3088,
        has_additional_channels=False,  # Table 5.2 DL "Additional" column: "-"
    ),
}


# ---------------------------------------------------------------------------
# M12 Stage B: secondary synchronisation codes and the code-group table
# ---------------------------------------------------------------------------

# TS 25.213 V19.0.0 §5.2.3.1: "The 16 secondary synchronization codes (SSCs),
# {Cssc,1,...,Cssc,16}, are complex-valued with identical real and imaginary
# components, and are constructed from position wise multiplication of a
# Hadamard sequence and a sequence z". Each is length 256, the same length as
# the PSC, and is transmitted in parallel with it over the first 256 chips of
# every slot (TS 25.211 §5.3.3.5).
SSC_LENGTH_CHIPS = 256
N_SSC = 16

# TS 25.213 V19.0.0 §5.2.2: "The set of primary scrambling codes is further
# divided into 64 scrambling code groups, each consisting of 8 primary
# scrambling codes. The j:th scrambling code group consists of primary
# scrambling codes 16*8*j+16*k, where j=0..63 and k=0..7."
#
# Stage B determines j. Stage C picks k out of the resulting 8 candidates,
# which is where PRIMARY_SCRAMBLING_CODES_PER_GROUP is used; it is recorded
# here because it is the same clause and transcribing one half of a sentence
# would be worse than transcribing both.
N_CODE_GROUPS = 64
PRIMARY_SCRAMBLING_CODES_PER_GROUP = 8

# TS 25.213 V19.0.0 §5.2.3.2 Table 4, "Allocation of SSCs for secondary SCH".
#
# Transcribed cell by cell out of the table in the source document
# (25213-j00.docx, word/document.xml, the 34th <w:tbl>), not typed from a
# rendering and not recalled. Row i is scrambling code group i; the 15
# entries are slots #0 through #14 in transmission order; entry v means
# "SSC Cssc,v is transmitted in that slot", 1-based exactly as the spec
# numbers the SSCs. The spec's own words: "the entry '7' means that SSC
# Cssc,7 shall be used for the corresponding scrambling code group and slot."
#
# The table carries a strong structural invariant which the same clause
# states and which `tests/test_wcdma_ssc.py` checks over all 960 possibilities:
# "The 64 secondary SCH sequences are constructed such that their cyclic-
# shifts are unique, i.e., a non-zero cyclic shift less than 15 of any of the
# 64 sequences is not equivalent to some cyclic shift of any other of the 64
# sequences. Also, a non-zero cyclic shift less than 15 of any of the
# sequences is not equivalent to itself with any other cyclic shift less than
# 15." That property is what lets one 15-slot observation resolve the code
# group and the frame boundary at once, and it doubles as a transcription
# check: a single mistyped entry would almost certainly collide.
SSC_CODE_GROUPS: tuple[tuple[int, ...], ...] = (
    ( 1,  1,  2,  8,  9, 10, 15,  8, 10, 16,  2,  7, 15,  7, 16),  # group 0
    ( 1,  1,  5, 16,  7,  3, 14, 16,  3, 10,  5, 12, 14, 12, 10),  # group 1
    ( 1,  2,  1, 15,  5,  5, 12, 16,  6, 11,  2, 16, 11, 15, 12),  # group 2
    ( 1,  2,  3,  1,  8,  6,  5,  2,  5,  8,  4,  4,  6,  3,  7),  # group 3
    ( 1,  2, 16,  6,  6, 11, 15,  5, 12,  1, 15, 12, 16, 11,  2),  # group 4
    ( 1,  3,  4,  7,  4,  1,  5,  5,  3,  6,  2,  8,  7,  6,  8),  # group 5
    ( 1,  4, 11,  3,  4, 10,  9,  2, 11,  2, 10, 12, 12,  9,  3),  # group 6
    ( 1,  5,  6,  6, 14,  9, 10,  2, 13,  9,  2,  5, 14,  1, 13),  # group 7
    ( 1,  6, 10, 10,  4, 11,  7, 13, 16, 11, 13,  6,  4,  1, 16),  # group 8
    ( 1,  6, 13,  2, 14,  2,  6,  5,  5, 13, 10,  9,  1, 14, 10),  # group 9
    ( 1,  7,  8,  5,  7,  2,  4,  3,  8,  3,  2,  6,  6,  4,  5),  # group 10
    ( 1,  7, 10,  9, 16,  7,  9, 15,  1,  8, 16,  8, 15,  2,  2),  # group 11
    ( 1,  8, 12,  9,  9,  4, 13, 16,  5,  1, 13,  5, 12,  4,  8),  # group 12
    ( 1,  8, 14, 10, 14,  1, 15, 15,  8,  5, 11,  4, 10,  5,  4),  # group 13
    ( 1,  9,  2, 15, 15, 16, 10,  7,  8,  1, 10,  8,  2, 16,  9),  # group 14
    ( 1,  9, 15,  6, 16,  2, 13, 14, 10, 11,  7,  4,  5, 12,  3),  # group 15
    ( 1, 10,  9, 11, 15,  7,  6,  4, 16,  5,  2, 12, 13,  3, 14),  # group 16
    ( 1, 11, 14,  4, 13,  2,  9, 10, 12, 16,  8,  5,  3, 15,  6),  # group 17
    ( 1, 12, 12, 13, 14,  7,  2,  8, 14,  2,  1, 13, 11,  8, 11),  # group 18
    ( 1, 12, 15,  5,  4, 14,  3, 16,  7,  8,  6,  2, 10, 11, 13),  # group 19
    ( 1, 15,  4,  3,  7,  6, 10, 13, 12,  5, 14, 16,  8,  2, 11),  # group 20
    ( 1, 16,  3, 12, 11,  9, 13,  5,  8,  2, 14,  7,  4, 10, 15),  # group 21
    ( 2,  2,  5, 10, 16, 11,  3, 10, 11,  8,  5, 13,  3, 13,  8),  # group 22
    ( 2,  2, 12,  3, 15,  5,  8,  3,  5, 14, 12,  9,  8,  9, 14),  # group 23
    ( 2,  3,  6, 16, 12, 16,  3, 13, 13,  6,  7,  9,  2, 12,  7),  # group 24
    ( 2,  3,  8,  2,  9, 15, 14,  3, 14,  9,  5,  5, 15,  8, 12),  # group 25
    ( 2,  4,  7,  9,  5,  4,  9, 11,  2, 14,  5, 14, 11, 16, 16),  # group 26
    ( 2,  4, 13, 12, 12,  7, 15, 10,  5,  2, 15,  5, 13,  7,  4),  # group 27
    ( 2,  5,  9,  9,  3, 12,  8, 14, 15, 12, 14,  5,  3,  2, 15),  # group 28
    ( 2,  5, 11,  7,  2, 11,  9,  4, 16,  7, 16,  9, 14, 14,  4),  # group 29
    ( 2,  6,  2, 13,  3,  3, 12,  9,  7, 16,  6,  9, 16, 13, 12),  # group 30
    ( 2,  6,  9,  7,  7, 16, 13,  3, 12,  2, 13, 12,  9, 16,  6),  # group 31
    ( 2,  7, 12, 15,  2, 12,  4, 10, 13, 15, 13,  4,  5,  5, 10),  # group 32
    ( 2,  7, 14, 16,  5,  9,  2,  9, 16, 11, 11,  5,  7,  4, 14),  # group 33
    ( 2,  8,  5, 12,  5,  2, 14, 14,  8, 15,  3,  9, 12, 15,  9),  # group 34
    ( 2,  9, 13,  4,  2, 13,  8, 11,  6,  4,  6,  8, 15, 15, 11),  # group 35
    ( 2, 10,  3,  2, 13, 16,  8, 10,  8, 13, 11, 11, 16,  3,  5),  # group 36
    ( 2, 11, 15,  3, 11,  6, 14, 10, 15, 10,  6,  7,  7, 14,  3),  # group 37
    ( 2, 16,  4,  5, 16, 14,  7, 11,  4, 11, 14,  9,  9,  7,  5),  # group 38
    ( 3,  3,  4,  6, 11, 12, 13,  6, 12, 14,  4,  5, 13,  5, 14),  # group 39
    ( 3,  3,  6,  5, 16,  9, 15,  5,  9, 10,  6,  4, 15,  4, 10),  # group 40
    ( 3,  4,  5, 14,  4,  6, 12, 13,  5, 13,  6, 11, 11, 12, 14),  # group 41
    ( 3,  4,  9, 16, 10,  4, 16, 15,  3,  5, 10,  5, 15,  6,  6),  # group 42
    ( 3,  4, 16, 10,  5, 10,  4,  9,  9, 16, 15,  6,  3,  5, 15),  # group 43
    ( 3,  5, 12, 11, 14,  5, 11, 13,  3,  6, 14,  6, 13,  4,  4),  # group 44
    ( 3,  6,  4, 10,  6,  5,  9, 15,  4, 15,  5, 16, 16,  9, 10),  # group 45
    ( 3,  7,  8,  8, 16, 11, 12,  4, 15, 11,  4,  7, 16,  3, 15),  # group 46
    ( 3,  7, 16, 11,  4, 15,  3, 15, 11, 12, 12,  4,  7,  8, 16),  # group 47
    ( 3,  8,  7, 15,  4,  8, 15, 12,  3, 16,  4, 16, 12, 11, 11),  # group 48
    ( 3,  8, 15,  4, 16,  4,  8,  7,  7, 15, 12, 11,  3, 16, 12),  # group 49
    ( 3, 10, 10, 15, 16,  5,  4,  6, 16,  4,  3, 15,  9,  6,  9),  # group 50
    ( 3, 13, 11,  5,  4, 12,  4, 11,  6,  6,  5,  3, 14, 13, 12),  # group 51
    ( 3, 14,  7,  9, 14, 10, 13,  8,  7,  8, 10,  4,  4, 13,  9),  # group 52
    ( 5,  5,  8, 14, 16, 13,  6, 14, 13,  7,  8, 15,  6, 15,  7),  # group 53
    ( 5,  6, 11,  7, 10,  8,  5,  8,  7, 12, 12, 10,  6,  9, 11),  # group 54
    ( 5,  6, 13,  8, 13,  5,  7,  7,  6, 16, 14, 15,  8, 16, 15),  # group 55
    ( 5,  7,  9, 10,  7, 11,  6, 12,  9, 12, 11,  8,  8,  6, 10),  # group 56
    ( 5,  9,  6,  8, 10,  9,  8, 12,  5, 11, 10, 11, 12,  7,  7),  # group 57
    ( 5, 10, 10, 12,  8, 11,  9,  7,  8,  9,  5, 12,  6,  7,  6),  # group 58
    ( 5, 10, 12,  6,  5, 12,  8,  9,  7,  6,  7,  8, 11, 11,  9),  # group 59
    ( 5, 13, 15, 15, 14,  8,  6,  7, 16,  8,  7, 13, 14,  5, 16),  # group 60
    ( 9, 10, 13, 10, 11, 15, 15,  9, 16, 12, 14, 13, 16, 14, 11),  # group 61
    ( 9, 11, 12, 15, 12,  9, 13, 13, 11, 14, 10, 16, 15, 14, 16),  # group 62
    ( 9, 12, 10, 15, 13, 14,  9, 14, 15, 11, 11, 13, 12, 16, 10),  # group 63
)


# ---------------------------------------------------------------------------
# M12 Stage C: scrambling codes and CPICH
# ---------------------------------------------------------------------------

# TS 25.213 V19.0.0 §5.2.2: the two m-sequences are "generated by means of
# two generator polynomials of degree 18", so each has period 2^18 - 1 and
# a total of 2^18 - 1 = 262143 Gold codes exist. The spec states the count
# in the same clause: "A total of 218-1 = 262,143 scrambling codes, numbered
# 0...262,142 can be generated."
SCRAMBLING_CODE_DEGREE = 18
SCRAMBLING_CODE_PERIOD = 2**SCRAMBLING_CODE_DEGREE - 1  # 262143

# TS 25.213 V19.0.0 §5.2.2: "Sdl,n(i) = Zn(i) + j Zn((i+131072) modulo
# (218-1))". 131072 is 2^17 and is quoted from the spec as a literal rather
# than derived, since nothing in the clause says it must be a power of two.
SCRAMBLING_Q_BRANCH_OFFSET = 131_072

# TS 25.213 V19.0.0 §5.2.2: "The primary scrambling codes consist of
# scrambling codes n=16*i where i=0...511."
N_PRIMARY_SCRAMBLING_CODES = 512
PRIMARY_SCRAMBLING_CODE_STRIDE = 16

# TS 25.213 V19.0.0 §5.2.1: "The channelisation code for the Primary CPICH
# is fixed to Cch,256,0 and the channelisation code for the Primary CCPCH is
# fixed to Cch,256,1." Cch,256,0 is the all-ones OVSF code: Figure 4's code
# tree, read from the source document (word/media/image16.wmf), gives
# Cch,1,0 = (1), Cch,2,0 = (1,1), Cch,4,0 = (1,1,1,1) -- the index-0 branch
# is the all-ones extension at every level.
CPICH_SPREADING_FACTOR = 256
CPICH_CHANNELISATION_CODE_INDEX = 0

# TS 25.211 V19.0.0 §5.3.3.1: "The CPICH is a fixed rate (30 kbps, SF=256)
# downlink physical channel". 2560 / 256 = 10 symbols per slot, and symbol
# boundaries coincide with slot boundaries.
CPICH_SYMBOLS_PER_SLOT = CHIPS_PER_SLOT // CPICH_SPREADING_FACTOR  # 10

# TS 25.211 V19.0.0 §5.3.3.5 / Figure 15: "The Primary CCPCH is not
# transmitted during the first 256 chips of each slot. Instead, Primary SCH
# and Secondary SCH are transmitted during this period." The CPICH *is*
# transmitted throughout, but the unscrambled SCH lands on top of it for
# exactly the first symbol of every slot, so that symbol is excluded from
# CPICH energy accumulation -- see cellscan/decoders/wcdma/cpich.py.
SCH_SYMBOL_INDEX_IN_SLOT = 0


# ---------------------------------------------------------------------------
# BCH transport channel: coding chain constants (M13 Stage A)
# ---------------------------------------------------------------------------
#
# TS 25.212 V19.0.0 §4.2.13.6 constrains a BCH CCTrCH -- one TrCH (I=1), one
# transport block per TTI (M1=1), one physical channel (P=1) -- but for the
# transport format itself it says only that "all transport format attributes
# have predefined values which are provided in [11]". Reference [11] is
# TS 25.302, so the block size, the TTI, the coding rate and the CRC size
# below are transcribed from **TS 25.302 V19.0.0 Annex A Table A.1**, not
# from TS 25.212. Everything else here is TS 25.212 §4.2 or TS 25.211 §5.3.3.

# TS 25.302 V19.0.0 Annex A Table A.1, "Transport Block Size", BCH column:
# 246. The same table's "Transport Block Set Size" is also 246, consistent
# with TS 25.212 §4.2.13.6's M1 = 1.
BCH_TRANSPORT_BLOCK_BITS = 246

# TS 25.302 V19.0.0 Annex A Table A.1, "CRC size", BCH column: 16.
BCH_CRC_BITS = 16

# TS 25.212 V19.0.0 §4.2.1.1: "gCRC16(D) = D16 + D12 + D5 + 1". Stored as the
# generator's low 16 coefficients (the D16 term is implicit in a 16-bit
# shift register), i.e. D12 + D5 + 1 = 0x1021. This is the CRC-CCITT
# polynomial; with a zero initial register, no reflection and no final XOR it
# is the CRC-16/XMODEM parameterisation, which gives an external test vector
# (see tests/test_wcdma_bch_codec.py).
CRC16_POLYNOMIAL_LOW = 0x1021

# TS 25.302 V19.0.0 Annex A Table A.1, "Transmission Time Interval",
# semi-static part, BCH column: 20 ms. TS 25.211 §7 gives a 10 ms radio
# frame, so F_i = 2 radio frames per TTI in TS 25.212 §4.2.6's notation.
BCH_TTI_MS = 20
BCH_TTI_RADIO_FRAMES = BCH_TTI_MS // 10  # F_i = 2

# TS 25.212 V19.0.0 §4.2.3.1 and Table 1: BCH uses convolutional coding at
# rate 1/2. "Convolutional codes with constraint length 9 ... are defined",
# and Figure 3(a) labels the rate 1/2 taps G0 = 561 (octal), G1 = 753
# (octal). The generators are 9 bits wide; the most significant bit is the
# tap on the coder input (the current bit) and the least significant bit is
# the tap on the last of the 8 delay elements, which is the reading of
# Figure 3(a)'s tap positions -- G0's five ones fall on the input and delays
# 2, 3, 4 and 8, matching the four adders drawn on the Output 0 line.
CONV_CONSTRAINT_LENGTH = 9
CONV_MEMORY = CONV_CONSTRAINT_LENGTH - 1  # 8 delay elements, 256 states
CONV_RATE_1_2_GENERATORS = (0o561, 0o753)

# TS 25.212 V19.0.0 §4.2.3.1: "8 tail bits with binary value 0 shall be added
# to the end of the code block before encoding." The code block at that point
# is the transport block *with* its CRC (Figure 2A: CRC attachment precedes
# code block segmentation, which precedes channel coding), so the tail is
# appended after the CRC, not before it. "The initial value of the shift
# register of the coder shall be 'all 0'", so the trellis both starts and
# ends in state 0.
CONV_TAIL_BITS = 8

# TS 25.212 V19.0.0 §4.2.3: "convolutional coding with rate 1/2:
# Yi = 2*Ki + 16", where Ki is the code block size. The +16 is the rate 1/2
# cost of the 8 tail bits.
BCH_CODE_BLOCK_BITS = BCH_TRANSPORT_BLOCK_BITS + BCH_CRC_BITS      # K = 262
BCH_CODED_BITS = 2 * BCH_CODE_BLOCK_BITS + 2 * CONV_TAIL_BITS      # Y = 540

# TS 25.212 V19.0.0 §4.2.5.2 Table 4, "Inter-column permutation patterns for
# 1st interleaving for downlink": for a 20 ms TTI, C1 = 2 and the pattern is
# <0,1>. The column permutation is therefore the identity -- the interleaving
# is still real, it is the write-rows/read-columns block transpose, but no
# column reordering happens on top of it. NOTE: §4.2.5.1 is *Void* in
# Release 19; the interleaver operation is §4.2.5.2.
FIRST_INTERLEAVER_COLUMNS_20MS = 2
FIRST_INTERLEAVER_PERMUTATION_20MS = (0, 1)

# TS 25.212 V19.0.0 §4.2.11: "Assign C2 = 30 to be the number of columns of
# the matrix", with the inter-column permutation pattern of Table 7.
SECOND_INTERLEAVER_COLUMNS = 30
SECOND_INTERLEAVER_PERMUTATION = (
    0, 20, 10, 5, 15, 25, 3, 13, 23, 8, 18, 28, 1, 11, 21,
    6, 16, 26, 4, 14, 24, 19, 9, 29, 12, 2, 7, 22, 27, 17,
)

# TS 25.211 V19.0.0 §5.3.3.3 Figure 15 "Frame structure for Primary Common
# Control Physical Channel": each 2560-chip slot carries 256 chips of
# transmitter-off (SCH) followed by a data field of "Ndata1 = 18 bits".
# Fifteen slots per radio frame gives 270 bits per radio frame, which is
# exactly BCH_CODED_BITS / F_i -- the arithmetic that makes rate matching a
# no-op for BCH (TS 25.212 §4.2.7.2.1.1, dN_i,max = 0).
PCCPCH_BITS_PER_SLOT = 18
PCCPCH_BITS_PER_FRAME = PCCPCH_BITS_PER_SLOT * SLOTS_PER_FRAME  # 270

# TS 25.213 V19.0.0 §5.2.1: "the channelisation code for the Primary CCPCH is
# fixed to Cch,256,1". Recorded here with the rest of the P-CCPCH constants;
# it is Stage C that will use it.
PCCPCH_SPREADING_FACTOR = 256
PCCPCH_CHANNELISATION_CODE_INDEX = 1


# ---------------------------------------------------------------------------
# M13 Stage C: P-CCPCH extraction
# ---------------------------------------------------------------------------

# TS 25.213 V19.0.0 §4.3.1 Figure 4, "Code-tree for generation of Orthogonal
# Variable Spreading Factor (OVSF) codes", read from the source document
# (25213-j00.docx, word/media/image16.wmf) rather than recalled. The figure
# gives Cch,1,0 = (1); Cch,2,0 = (1,1); Cch,2,1 = (1,-1); Cch,4,0 = (1,1,1,1);
# Cch,4,1 = (1,1,-1,-1); Cch,4,2 = (1,-1,1,-1); Cch,4,3 = (1,-1,-1,1).
#
# Those seven values pin the recursion completely and unambiguously:
#     Cch,2n,2k   = (Cch,n,k,  Cch,n,k)
#     Cch,2n,2k+1 = (Cch,n,k, -Cch,n,k)
# which is what `cellscan/decoders/wcdma/pccpch.py::ovsf_code` implements and
# what `tests/test_wcdma_pccpch.py` checks against all seven figure entries.
#
# Applied to index 1 at SF 256: 1 = 2*0 + 1, so the parent is Cch,128,0, the
# all-ones code, and **Cch,256,1 = (+1 x 128, -1 x 128)**. It is not a
# fast-changing code; it is one sign flip at the halfway chip.
OVSF_ROOT_CODE = (1,)

# TS 25.211 V19.0.0 §5.3.3.3 Figure 15, "Frame structure for Primary Common
# Control Physical Channel", read from the source document (25211-j00.docx,
# word/media/image25.wmf). The figure's own labels: "256 chips (Tx OFF)",
# "Ndata1 = 18 bits", "Tslot = 2560 chips, 20 bits", "1 radio frame:
# Tf = 10 ms". So the P-CCPCH occupies chips 256..2559 of every slot -- nine
# SF-256 symbols -- and PCCPCH_BITS_PER_SLOT above (18) is that figure's
# Ndata1 verbatim rather than an inference from 20 - 2.
PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT = SCH_CHIPS_PER_SLOT  # 256, TS 25.211 §5.3.3.3
PCCPCH_FIRST_SYMBOL_INDEX_IN_SLOT = (
    PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT // PCCPCH_SPREADING_FACTOR
)  # 1 -- the blanked region is exactly one SF-256 symbol, not a fraction of one
PCCPCH_SYMBOLS_PER_SLOT = (
    CHIPS_PER_SLOT - PCCPCH_SCH_BLANKED_CHIPS_PER_SLOT
) // PCCPCH_SPREADING_FACTOR  # 9
PCCPCH_SYMBOLS_PER_FRAME = PCCPCH_SYMBOLS_PER_SLOT * SLOTS_PER_FRAME  # 135

# TS 25.213 V19.0.0 §5.1.1.1 "QPSK": "the binary value '0' is mapped to the
# real value +1, the binary value '1' is mapped to the real value -1 and
# 'DTX' is mapped to the real value 0. ... Each pair of two consecutive
# real-valued symbols is first converted from serial to parallel and mapped
# to an I and Q branch. The definition of the modulation mapper is such that
# even and odd numbered symbols are mapped to the I and Q branch
# respectively. For all QPSK channels except the indicator channels using
# signatures, symbol number zero is defined as the first symbol in each frame
# or sub-frame."
#
# So on P-CCPCH the pairing is (b0,b1) -> I,Q of QPSK symbol 0, and the pair
# grid is anchored to the **radio frame**, not to the slot. 18 bits per slot
# is an even number, so the two anchorings happen to coincide here; that is a
# coincidence of this channel and is not relied on.
BITS_PER_QPSK_SYMBOL = 2

# TS 25.211 V19.0.0 §5.3.3.1 Figure 14, "Modulation pattern for Common Pilot
# Channel (CPICH)", read from the source document (25211-j00.docx,
# word/media/image24.wmf). Antenna 1 is all zeros throughout, so its symbol is
# constant. Antenna 2's bit pairs, read off the figure from the drawn frame
# boundary forward, are
#     00 11 11 00 00 11 11 00 00 11 | 11 00 00 11 11 ...
# i.e. a period-4 pattern in the CPICH symbol index counted **from the frame
# boundary**: symbols 0 and 3 modulo 4 carry "00", symbols 1 and 2 modulo 4
# carry "11". The figure also shows the pattern restarting at the frame
# boundary rather than running continuously -- 150 symbols per frame is not a
# multiple of 4, and slot #14's trailing symbols in the figure only line up
# with the period-4 rule if the index is taken modulo the frame.
#
# Because both bits of a pair are equal, every antenna-2 CPICH symbol is
# +(1+j) or -(1+j): the pattern is a real +/-1 sign sequence multiplying the
# same constant antenna 1 carries. That is what makes the two antennas'
# channels separable by an ordinary two-column least squares over any window
# holding both signs -- see cellscan/decoders/wcdma/pccpch.py.
CPICH_SYMBOLS_PER_FRAME = CPICH_SYMBOLS_PER_SLOT * SLOTS_PER_FRAME  # 150
CPICH_ANTENNA2_PATTERN_PERIOD_SYMBOLS = 4
CPICH_ANTENNA2_SIGNS = (+1, -1, -1, +1)  # symbol index mod 4, from frame start

# TS 25.211 V19.0.0 §5.3.1.1.1 Figure 8, "Generic block diagram of the STTD
# encoder for QPSK", read from the source document (25211-j00.docx,
# word/media/image11.wmf). For QPSK the encoder operates on 4 input digits
# b0 b1 b2 b3. Antenna 1 transmits <b0, b1, b2, b3>; antenna 2 transmits
# <NOT b2, b3, b0, NOT b1>, where the same clause defines the overbar as
# "if b = 0 then NOT b = 1, if b = 1 then NOT b = 0, otherwise NOT b = b".
#
# Under §5.1.1.1's mapper this is the Alamouti pair: with S0 = m(b0)+j*m(b1)
# and S1 = m(b2)+j*m(b3), antenna 2 sends (-conj(S1), +conj(S0)).
STTD_BLOCK_BITS = 4
STTD_BLOCK_SYMBOLS = STTD_BLOCK_BITS // BITS_PER_QPSK_SYMBOL  # 2

# TS 25.211 V19.0.0 §5.3.3.3.1 "Primary CCPCH structure with STTD encoding":
# "The last two data bits in even numbered slots are STTD encoded together
# with the first two data bits in the following slot, except for slot #14
# where the two last data bits are not STTD encoded and instead transmitted
# with equal power from both the antennas, see figure 16."
#
# 18 bits per slot is not a multiple of 4, so STTD blocks straddle slot
# boundaries; the clause is exactly the statement that the blocks tile the
# frame's 270 bits from bit 0, giving 67 blocks of 4 and a 2-bit remainder.
# Figure 16, read from word/media/image26.wmf, draws precisely that: blocks
# crossing the slot #0 / slot #1 boundary, and "No STTD encoding" pointing at
# the last two bits of slot #14.
STTD_UNENCODED_TAIL_BITS = PCCPCH_BITS_PER_FRAME % STTD_BLOCK_BITS  # 2
STTD_BLOCKS_PER_FRAME = PCCPCH_BITS_PER_FRAME // STTD_BLOCK_BITS  # 67

# TS 25.211 V19.0.0 §5.3.3.5 "Synchronisation Channel (SCH)": "The primary
# and secondary synchronization codes are modulated by the symbol a shown in
# figure 18, which indicates the presence/absence of STTD encoding on the
# P-CCPCH and is given by the following table: P-CCPCH STTD encoded | a = +1
# | P-CCPCH not STTD encoded | a = -1."
SCH_MODULATION_A_STTD = +1
SCH_MODULATION_A_NO_STTD = -1
