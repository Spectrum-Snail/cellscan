# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test-local packer for GSM L3 System Information frames (pure Python).

Builds the 23-octet frames that ``grgsm_decode -v`` prints (see
``cellscan/decoders/gsm/parsers.py``'s module docstring) so public tests and
fixtures can carry a synthetic, invented identity instead of a recording of a
real network.  Not imported by ``cellscan/``; no dependency.

Layout (3GPP TS 44.018, the L3 message preceded by the L2 pseudo-length octet
of TS 44.006 section 3.5, padded to 23 octets with the 0x2b filler):

  octet 0      L2 pseudo-length: (n << 2) | 1, n = octets after this one that
               are not rest octets
  octet 1      skip indicator (high nibble, 0) | protocol discriminator
               (RR = 0x6)
  octet 2      message type: SI3 = 0x1b (section 9.1.35), SI4 = 0x1c
               (section 9.1.36)

System Information Type 3 body (section 9.1.35):
  octets 3-4   Cell Identity, 16 bits, big-endian (section 10.5.1.1)
  octets 5-9   Location Area Identification (section 10.5.1.3 / TS 24.008
               section 10.5.1.3): MCC digit 2|1, (MNC digit 3 or 0xF)|MCC digit
               3, MNC digit 2|1, then LAC high, LAC low
  octets 10-12 Control Channel Description (section 10.5.2.11)
  octet 13     Cell Options (BCCH) (section 10.5.2.3)
  octets 14-15 Cell Selection Parameters (section 10.5.2.4)
  octets 16-18 RACH Control Parameters (section 10.5.2.29)
  octets 19-22 SI3 Rest Octets (section 10.5.2.34)

System Information Type 4 body (section 9.1.36): LAI (octets 3-7), Cell
Selection Parameters (8-9), RACH Control Parameters (10-12), rest octets.

The configuration fields after the identity are invented neutral values, not
a copy of any network; the individual bit fields inside them are not packed
here, so a decoder of those fields would read meaningless values
(TODO(spec): pack Control Channel Description, Cell Options and the rest
fields field by field if a test ever needs them).  Only Cell Identity and the
LAI carry meaning for cellscan.
"""

from __future__ import annotations

FRAME_LEN = 23  # DATA_BYTES in gr-gsm's control_channels_decoder_impl.cc
FILLER = 0x2B  # TS 44.006 section 5.2 spare padding octet
PD_RR = 0x06  # skip indicator 0 | protocol discriminator RR (TS 44.018 section 10.2)
MSG_TYPE_SI3 = 0x1B  # TS 44.018 section 9.1.35, table 10.4
MSG_TYPE_SI4 = 0x1C  # TS 44.018 section 9.1.36, table 10.4
MNC_DIGIT3_ABSENT = 0xF  # TS 24.008 section 10.5.1.3: filler for a 2-digit MNC

# Invented neutral configuration octets (see module docstring).
_SI3_CONFIG = bytes(13)  # Control Channel Description (3) + Cell Options (1)
# + Cell Selection Parameters (2) + RACH Control Parameters (3) + rest (4);
# the rest octets are overwritten with filler by pack_si3().
_SI3_REST_OCTETS = 4
_SI4_CONFIG = bytes(5)  # Cell Selection Parameters (2) + RACH Control Parameters (3)


def _digits(value: str, lengths: tuple[int, ...], what: str) -> list[int]:
    if not value.isdigit() or len(value) not in lengths:
        raise ValueError(f"{what} must be {'/'.join(map(str, lengths))} decimal digits, got {value!r}")
    return [int(c) for c in value]


def pack_lai(mcc: str, mnc: str, lac: int) -> bytes:
    """Location Area Identification, 5 octets (TS 24.008 section 10.5.1.3)."""
    m = _digits(mcc, (3,), "MCC")
    n = _digits(mnc, (2, 3), "MNC")
    if not 0 <= lac <= 0xFFFF:
        raise ValueError(f"LAC out of 16-bit range: {lac}")
    mnc3 = n[2] if len(n) == 3 else MNC_DIGIT3_ABSENT
    return bytes(
        [
            (m[1] << 4) | m[0],
            (mnc3 << 4) | m[2],
            (n[1] << 4) | n[0],
            lac >> 8,
            lac & 0xFF,
        ]
    )


def _pseudo_length(octets_after_it: int) -> int:
    return (octets_after_it << 2) | 1  # TS 44.006 section 3.5


def _pad(frame: bytes) -> bytes:
    if len(frame) > FRAME_LEN:
        raise ValueError("frame longer than 23 octets")
    return frame + bytes([FILLER]) * (FRAME_LEN - len(frame))


def pack_si3(mcc: str, mnc: str, lac: int, cell_identity: int) -> bytes:
    """System Information Type 3 as a 23-octet gr-gsm frame."""
    if not 0 <= cell_identity <= 0xFFFF:
        raise ValueError(f"cell identity out of 16-bit range: {cell_identity}")
    config = _SI3_CONFIG[: len(_SI3_CONFIG) - _SI3_REST_OCTETS]
    body = (
        bytes([PD_RR, MSG_TYPE_SI3])
        + cell_identity.to_bytes(2, "big")
        + pack_lai(mcc, mnc, lac)
        + config
    )
    frame = bytes([_pseudo_length(len(body))]) + body
    return _pad(frame)  # rest octets: filler


def pack_si4(mcc: str, mnc: str, lac: int) -> bytes:
    """System Information Type 4 (LAI, no optional CBCH fields) as a gr-gsm frame."""
    body = bytes([PD_RR, MSG_TYPE_SI4]) + pack_lai(mcc, mnc, lac) + _SI4_CONFIG
    return _pad(bytes([_pseudo_length(len(body))]) + body)


def format_line(frame_nr: int, fn_count: int, frame: bytes) -> str:
    """One ``message_printer`` line: ``"<frame_nr> <fn_count>:  xx xx ..."``."""
    return f"{frame_nr} {fn_count}:  " + " ".join(f"{b:02x}" for b in frame)
