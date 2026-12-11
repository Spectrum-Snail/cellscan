# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage B: segment extraction and reassembly, TS 25.331 §8.1.1.1.3-4.

Synthetic segments only -- no hardware, no capture, no IQ.
"""

from __future__ import annotations

import random

from cellscan.decoders.wcdma.sib_reassembler import Segment, extract_segments, reassemble


def _bits_from_int(value: int, n_bits: int) -> tuple[bytes, int]:
    n_bytes = (n_bits + 7) // 8
    return (value << (n_bytes * 8 - n_bits)).to_bytes(n_bytes, "big"), n_bits


def _make_segments(sib_type: str, seg_count: int, payload_bits: list[tuple[int, int]]) -> list[Segment]:
    """Build a clean, in-order segment list for a synthetic multi-segment SIB.

    ``payload_bits`` is one ``(value, n_bits)`` pair per segment, each
    representing that segment's slice of the (fictional) SIB content.
    """
    assert len(payload_bits) == seg_count
    segments = []
    for i, (value, n_bits) in enumerate(payload_bits):
        segments.append(
            Segment(
                sib_type=sib_type,
                index=i,
                seg_count=seg_count if i == 0 else None,
                data=_bits_from_int(value, n_bits),
                is_last=(i == seg_count - 1),
            )
        )
    return segments


def test_single_complete_segment_reassembles():
    segments = [Segment("systemInformationBlockType1", 0, 1, _bits_from_int(0xABCD, 16), True)]
    result = reassemble(segments)
    assert result is not None
    sib_type, data = result
    assert sib_type == "systemInformationBlockType1"
    assert data == bytes([0xAB, 0xCD])


def test_multi_segment_reassembles_in_ascending_order():
    segments = _make_segments("systemInformationBlockType3", 3, [(0b101, 3), (0b11001100, 8), (0b0110, 4)])
    result = reassemble(segments)
    assert result is not None
    sib_type, data = result
    assert sib_type == "systemInformationBlockType3"
    # 101 11001100 0110 = 15 bits -> padded to 16: 1011100110001100
    assert data == bytes([0b10111001, 0b10001100])


def test_out_of_order_segments_still_reassemble_when_complete():
    ordered = _make_segments("systemInformationBlockType1", 4, [(1, 4), (2, 4), (3, 4), (4, 4)])
    shuffled = ordered[:]
    random.Random(20260824).shuffle(shuffled)
    assert shuffled != ordered  # the shuffle actually changed the order
    assert reassemble(shuffled) == reassemble(ordered)


def test_missing_segment_produces_null_not_partial():
    segments = _make_segments("systemInformationBlockType1", 3, [(1, 4), (2, 4), (3, 4)])
    incomplete = [s for s in segments if s.index != 1]  # drop the middle segment
    assert reassemble(incomplete) is None


def test_missing_first_segment_produces_null():
    segments = _make_segments("systemInformationBlockType1", 3, [(1, 4), (2, 4), (3, 4)])
    incomplete = [s for s in segments if s.index != 0]
    assert reassemble(incomplete) is None


def test_missing_last_segment_produces_null():
    segments = _make_segments("systemInformationBlockType1", 3, [(1, 4), (2, 4), (3, 4)])
    incomplete = [s for s in segments if s.index != 2]
    assert reassemble(incomplete) is None


def test_duplicate_segment_produces_null():
    segments = _make_segments("systemInformationBlockType1", 3, [(1, 4), (2, 4), (3, 4)])
    duplicated = segments + [segments[1]]
    assert reassemble(duplicated) is None


def test_mismatched_sib_type_produces_null():
    segments = _make_segments("systemInformationBlockType1", 2, [(1, 4), (2, 4)])
    segments[1] = Segment("systemInformationBlockType3", 1, None, segments[1].data, True)
    assert reassemble(segments) is None


def test_conflicting_seg_count_produces_null():
    segments = _make_segments("systemInformationBlockType1", 2, [(1, 4), (2, 4)])
    segments[0] = Segment(segments[0].sib_type, 0, 5, segments[0].data, False)
    assert reassemble(segments) is None


def test_no_segment_claiming_last_produces_null():
    segments = _make_segments("systemInformationBlockType1", 2, [(1, 4), (2, 4)])
    segments[1] = Segment(segments[1].sib_type, segments[1].index, segments[1].seg_count, segments[1].data, False)
    assert reassemble(segments) is None


def test_empty_segment_list_produces_null():
    assert reassemble([]) is None


def test_index_beyond_seg_count_produces_null():
    segments = _make_segments("systemInformationBlockType1", 2, [(1, 4), (2, 4)])
    segments[1] = Segment(segments[1].sib_type, 5, None, segments[1].data, True)
    assert reassemble(segments) is None


# ---------------------------------------------------------------------------
# extract_segments: every SystemInformation-BCH payload branch
# ---------------------------------------------------------------------------


def _fixed(n_bits: int = 222) -> tuple[bytes, int]:
    return _bits_from_int(0, n_bits)


def _var(n_bits: int = 10) -> tuple[bytes, int]:
    return _bits_from_int(0, n_bits)


def test_extract_no_segment_is_empty():
    assert extract_segments(("noSegment", None)) == []


def test_extract_first_segment():
    payload = ("firstSegment", {"sib-Type": "systemInformationBlockType1", "seg-Count": 3, "sib-Data-fixed": _fixed(222)})
    segments = extract_segments(payload)
    assert len(segments) == 1
    assert segments[0].index == 0 and segments[0].seg_count == 3 and not segments[0].is_last


def test_extract_subsequent_segment():
    payload = ("subsequentSegment", {"sib-Type": "systemInformationBlockType1", "segmentIndex": 2, "sib-Data-fixed": _fixed(222)})
    segments = extract_segments(payload)
    assert segments[0].index == 2 and segments[0].seg_count is None and not segments[0].is_last


def test_extract_last_segment_short():
    payload = ("lastSegmentShort", {"sib-Type": "systemInformationBlockType1", "segmentIndex": 4, "sib-Data-variable": _var()})
    segments = extract_segments(payload)
    assert segments[0].index == 4 and segments[0].is_last


def test_extract_last_and_first_two_segments():
    payload = (
        "lastAndFirst",
        {
            "lastSegmentShort": {"sib-Type": "systemInformationBlockType1", "segmentIndex": 2, "sib-Data-variable": _var()},
            "firstSegment": {"sib-Type": "systemInformationBlockType3", "seg-Count": 2, "sib-Data-variable": _var()},
        },
    )
    segments = extract_segments(payload)
    assert len(segments) == 2
    assert segments[0].sib_type == "systemInformationBlockType1" and segments[0].is_last
    assert segments[1].sib_type == "systemInformationBlockType3" and segments[1].index == 0


def test_extract_complete_sib_list():
    payload = (
        "completeSIB-List",
        [
            {"sib-Type": "systemInformationBlockType1", "sib-Data-variable": _var()},
            {"sib-Type": "systemInformationBlockType3", "sib-Data-variable": _var()},
        ],
    )
    segments = extract_segments(payload)
    assert [s.sib_type for s in segments] == ["systemInformationBlockType1", "systemInformationBlockType3"]
    assert all(s.is_last and s.seg_count == 1 for s in segments)


def test_extract_complete_sib_fixed_variant_uses_226_bits():
    payload = ("completeSIB", {"sib-Type": "masterInformationBlock", "sib-Data-fixed": _fixed(226)})
    segments = extract_segments(payload)
    assert segments[0].data[1] == 226


def test_extract_spare_branches_are_empty():
    assert extract_segments(("spare1", None)) == []
