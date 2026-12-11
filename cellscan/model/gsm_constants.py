# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spec-sourced GSM constants: the ARFCN <-> frequency raster and the RR
System Information message types this decoder cares about.

Per CLAUDE.md rule 1, every constant carries an inline comment naming its
source. The conversion arithmetic that consumes the band table lives in
cellscan/model/gsm_arfcn.py; the numbers themselves live here.
"""

from __future__ import annotations

from dataclasses import dataclass

# ARFCN -> uplink/downlink frequency, 3GPP TS 45.005 §2, Table 2.
#
# Each row anchors at its band's own lowest ARFCN, with the uplink frequency
# at that ARFCN quoted directly from the spec (not derived from a formula
# with a fictional ARFCN 0) -- e.g. P-GSM-900's row reads "ARFCN 1 is
# 890.2 MHz uplink", which is the number TS 45.005 itself gives, rather than
# "890.0 + 0.2*n" which only holds if n is allowed to run from 0.
#
# uplink(n) = uplink_at_arfcn_low_hz + chan_spacing_hz * (n - arfcn_low)
# downlink(n) = uplink(n) + duplex_spacing_hz
#
# GSM_ARFCN_BANDS covers exactly the bands the local catalogue asserts
# (GSM-900, DCS-1800); other TS 45.005 bands
# (GSM 850, PCS 1900, GSM 450/480, GSM-R, ...) are not transcribed and are
# out of scope until the catalogue asserts one.
#
# P-GSM 900 is ARFCN 1-124. E-GSM 900 extends the same duplex spacing over
# ARFCN 0 and ARFCN 975-1023 (three non-contiguous ARFCNs below the P-GSM
# range in frequency, despite ARFCN 0 being numerically below 975-1023).


@dataclass(frozen=True)
class GsmArfcnBand:
    name: str  # e.g. "P-GSM-900", "E-GSM-900", "DCS-1800"
    arfcn_low: int
    arfcn_high: int
    uplink_at_arfcn_low_hz: float  # spec-quoted uplink freq at arfcn_low
    chan_spacing_hz: float  # TS 45.005 §2: 200 kHz for every band cellscan covers
    duplex_spacing_hz: float


CHANNEL_SPACING_HZ = 200_000.0  # TS 45.005 §2, "Channel spacing"

GSM_ARFCN_BANDS: tuple[GsmArfcnBand, ...] = (
    # P-GSM 900: ARFCN 1 = 890.2 MHz uplink / 935.2 MHz downlink; ARFCN 124 =
    # 914.8 / 959.8 MHz. TS 45.005 §2, Table 2.
    GsmArfcnBand("P-GSM-900", 1, 124, 890.2e6, CHANNEL_SPACING_HZ, 45.0e6),
    # E-GSM 900 extension: ARFCN 975 = 880.2 MHz uplink / 925.2 MHz downlink;
    # ARFCN 1023 = 889.8 / 934.8 MHz. TS 45.005 §2, Table 2.
    GsmArfcnBand("E-GSM-900", 975, 1023, 880.2e6, CHANNEL_SPACING_HZ, 45.0e6),
    # E-GSM 900, ARFCN 0: 890.0 MHz uplink / 935.0 MHz downlink -- a single
    # ARFCN sitting between the two ranges above, kept as its own row rather
    # than folded into either (neither range's linear formula reaches it).
    GsmArfcnBand("E-GSM-900", 0, 0, 890.0e6, CHANNEL_SPACING_HZ, 45.0e6),
    # DCS-1800: ARFCN 512 = 1710.2 MHz uplink / 1805.2 MHz downlink; ARFCN
    # 885 = 1784.8 / 1879.8 MHz. TS 45.005 §2, Table 2.
    GsmArfcnBand("DCS-1800", 512, 885, 1710.2e6, CHANNEL_SPACING_HZ, 95.0e6),
)

# RR message types, 3GPP TS 44.018 (formerly 04.08) Table 10.4/44.018
# ("RR message type"). Only the System Information types this decoder's
# parser recognizes are transcribed.
RR_MESSAGE_TYPE_SYSTEM_INFORMATION_1 = 0x19
RR_MESSAGE_TYPE_SYSTEM_INFORMATION_2 = 0x1A
RR_MESSAGE_TYPE_SYSTEM_INFORMATION_3 = 0x1B  # TS 44.018 §9.1.35 -- MCC/MNC/LAC/CI
RR_MESSAGE_TYPE_SYSTEM_INFORMATION_4 = 0x1C
RR_MESSAGE_TYPE_PAGING_REQUEST_TYPE_1 = 0x21

# RR protocol discriminator, TS 24.007 §11.2.3.1.1 Table 11.2 -- confirms a
# frame is an RR-layer message before its message-type byte is trusted.
RR_PROTOCOL_DISCRIMINATOR = 0x06


# ---------------------------------------------------------------------------
# Frequency correction burst -- 3GPP TS 45.002 V19.0.0 §5.2.4, TS 45.004
# V19.0.0 §2.1, and TS 45.002 §4.3.1 / Table 3 in clause 7
# ---------------------------------------------------------------------------
#
# Added in M15 Stage C for the survey's GSM classifier, which is a pure-tone
# detector and needs exactly three numbers: where the tone is, how long it
# lasts, and how often it comes round. All three were read out of
# 45002-j00.doc and 45004-j00.docx this session, not recalled.

# TS 45.004 §2.1: "The modulating symbol rate is the normal symbol rate which
# is defined as 1/T = 1 625/6 ksymb/s ... which corresponds to 1 625/6 kbit/s
# (i.e. 270.833 kbit/s)". Kept as the exact rational, because the FCCH offset
# below is one twenty-fourth of the same 1625 and rounding here would move it.
GSM_BIT_RATE_BPS = 1_625_000.0 / 6.0

# TS 45.002 §5.2.4, the NOTE under the frequency correction burst table,
# quoted verbatim: "This burst is equivalent to unmodulated carrier with a
# +1 625/24 kHz frequency offset, above the nominal carrier frequency or for
# COMPACT, a -1 625/24 kHz frequency offset, below the nominal carrier
# frequency."
#
# 1625/24 kHz = 67 708.333... Hz. It is not a coincidence that this is a
# quarter of the bit rate: all 148 bits of the burst are zero, GMSK's
# modulation index is h = 1/2 (TS 45.004 §2.5), so the phase advances by a
# constant +pi/2 per bit period and a constant phase slope is a tone.
FCCH_OFFSET_HZ = 1_625_000.0 / 24.0

# TS 45.002 §5.2.4: the burst is BN0..BN147 -- 3 tail bits, 142 fixed bits,
# 3 tail bits -- and every one of those 148 bits is defined to be 0, so the
# whole burst is the tone. TS 45.004 §2.2 figure 1 nonetheless says "the
# useful part lasts for 147 modulating bits", the modulator's phase outside
# the useful part being explicitly unspecified, so the matched filter is
# built on 147 and not 148. The difference is 3.7 us.
FCCH_USEFUL_BITS = 147
FCCH_BURST_DURATION_S = FCCH_USEFUL_BITS / GSM_BIT_RATE_BPS

# TS 45.002 §4.3.1: "A timeslot shall have a duration of 3/5 200 seconds
# (~577 us). Eight timeslots shall form a TDMA frame (~4,62 ms in duration)."
# The exact value, 8 * 3/5200 = 3/650 s, is used rather than the spec's own
# rounded 4.62 ms: over the 51-frame multiframe the rounding is worth 30 us.
GSM_TDMA_FRAME_S = 8.0 * 3.0 / 5_200.0

# TS 45.002 clause 7's channel-organisation table, the FCCH row read
# verbatim: "FCCH D 0 C0 FB 51 B0(0),B1(10),B2(20),B3(30),B4(40)" -- downlink,
# timeslot 0 of the BCCH carrier, frequency correction burst, repeat length
# 51 frames, in frames 0, 10, 20, 30 and 40 of the multiframe.
FCCH_MULTIFRAME_FRAMES = 51
FCCH_FRAME_NUMBERS = (0, 10, 20, 30, 40)

# So four of the five gaps are 10 frames and the fifth (frame 40 of one
# multiframe to frame 0 of the next) is 11.
FCCH_REPEAT_S = 10.0 * GSM_TDMA_FRAME_S
