# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests of tests/gsm_si_packer.py against the TS 44.018 octet layout.

The expected octets are written out by hand from the clauses, not derived
with the parser under test, so the packer and the parser check each other.
"""

from __future__ import annotations

import pytest

from cellscan.decoders.gsm.parsers import (
    ParsedSystemInformation3,
    parse_frames,
    parse_system_information_3,
)
from tests.gsm_si_packer import FRAME_LEN, format_line, pack_lai, pack_si3, pack_si4


def test_lai_two_digit_mnc_octets():
    # TS 24.008 10.5.1.3: MCC 001 -> 0|0, F|1 ; MNC 01 -> 1|0 ; LAC 0x0102
    assert pack_lai("001", "01", 0x0102) == bytes([0x00, 0xF1, 0x10, 0x01, 0x02])


def test_lai_three_digit_mnc_uses_the_third_digit_nibble():
    # MCC 123 -> 2|1, 3 ; MNC 456 -> mnc3 in the high nibble of octet 2
    assert pack_lai("123", "456", 0xABCD) == bytes([0x21, 0x63, 0x54, 0xAB, 0xCD])


def test_si3_octet_positions():
    frame = pack_si3("001", "01", lac=0x0101, cell_identity=0x0102)
    assert len(frame) == FRAME_LEN
    assert frame[0] == 0x49  # pseudo-length: 18 non-rest octets follow, (18 << 2) | 1
    assert frame[1] == 0x06  # skip indicator 0, RR
    assert frame[2] == 0x1B  # SI3
    assert frame[3:5] == bytes([0x01, 0x02])  # Cell Identity, 10.5.1.1
    assert frame[5:10] == bytes([0x00, 0xF1, 0x10, 0x01, 0x01])  # LAI, 10.5.1.3
    assert frame[19:] == bytes([0x2B] * 4)  # rest octets are filler


def test_si4_octet_positions():
    frame = pack_si4("001", "01", lac=0x0101)
    assert len(frame) == FRAME_LEN
    assert frame[0] == 0x31 and frame[1] == 0x06 and frame[2] == 0x1C
    assert frame[3:8] == bytes([0x00, 0xF1, 0x10, 0x01, 0x01])  # LAI first in SI4


def test_parser_round_trip():
    frame = pack_si3("001", "01", lac=0x0101, cell_identity=0x0102)
    assert parse_system_information_3(frame) == ParsedSystemInformation3(
        cell_identity=0x0102, mcc="001", mnc="01", lac=0x0101
    )
    assert parse_system_information_3(pack_si4("001", "01", 1)) is None


def test_printed_line_parses_back_to_the_frame():
    frame = pack_si3("001", "01", 0x0101, 0x0102)
    assert parse_frames(format_line(984608, 1519694, frame)) == [frame]


@pytest.mark.parametrize(
    "args",
    [("01", "01", 1, 1), ("001", "1", 1, 1), ("001", "01", 0x10000, 1), ("001", "01", 1, -1)],
)
def test_invalid_inputs_rejected(args):
    with pytest.raises(ValueError):
        pack_si3(*args)
