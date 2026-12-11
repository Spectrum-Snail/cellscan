# SPDX-License-Identifier: AGPL-3.0-or-later
"""SIB segmentation and reassembly, TS 25.331 §8.1.1.1.3-4 (M13 Stage B).

A ``SystemInformation-BCH`` payload (one decoded BCH transport block, after
:mod:`cellscan.decoders.wcdma.rrc_asn1` decodes the segmentation envelope)
carries zero or more *segments* of a master information block, scheduling
block or system information block. This module extracts those segments and
reassembles the ones that belong together into the concatenated bit string
Stage B's ``rrc_asn1.decode_sib_payload`` (or a later stage's live decoder)
can hand to the UPER decoder.

**The governing rule, quoted from §8.1.1.1.4:** "The UE shall discard system
information blocks of which segments were missing, of which segments were
received out of sequence and/or for which duplicate segments were
received." This module enforces that as a hard invariant --
:func:`reassemble` returns ``None`` rather than a partial result for any of
those three cases. There is no way to opt out of it: presenting a partial
decode as complete is exactly the failure CLAUDE.md rule 8 exists to
prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BitString = tuple[bytes, int]  # cellscan's (data, n_bits) BIT STRING encoding


@dataclass(frozen=True)
class Segment:
    """One segment of a SIB, extracted from a ``SystemInformation-BCH`` payload.

    ``index`` is 0 for a first segment or a standalone complete SIB, and the
    spec's 1-based ``segmentIndex`` for a subsequent/last segment --
    normalised to 0-based here so ascending-with-no-gaps is a plain
    ``range(seg_count)`` check. ``seg_count`` is only known from a first
    segment's header (or is 1, for a standalone complete SIB); it is
    ``None`` on a bare subsequent/last segment, which is exactly why a
    reassembly can't start anywhere but the first segment.
    """

    sib_type: str
    index: int
    seg_count: int | None
    data: BitString
    is_last: bool


def _bits_len(bit_string: BitString) -> int:
    return bit_string[1]


def extract_segments(payload: tuple[str, Any]) -> list[Segment]:
    """Extract every :class:`Segment` present in one decoded BCH payload.

    ``payload`` is the ``(branch, value)`` tuple the decoder returns for
    ``SystemInformation-BCH``'s ``payload`` CHOICE. UTRAN may combine
    several segments -- of possibly different SIB types -- in a single BCH
    transport block (§8.1.1.1.3's eleven allowed combinations), so this
    always returns a list, most often of length 0 or 1.
    """
    branch, value = payload

    def first(v: dict[str, Any]) -> Segment:
        return Segment(v["sib-Type"], 0, v["seg-Count"], v["sib-Data-fixed"], False)

    def first_short(v: dict[str, Any]) -> Segment:
        return Segment(v["sib-Type"], 0, v["seg-Count"], v["sib-Data-variable"], False)

    def subsequent(v: dict[str, Any]) -> Segment:
        return Segment(v["sib-Type"], v["segmentIndex"], None, v["sib-Data-fixed"], False)

    def last(v: dict[str, Any]) -> Segment:
        return Segment(v["sib-Type"], v["segmentIndex"], None, v["sib-Data-fixed"], True)

    def last_short(v: dict[str, Any]) -> Segment:
        return Segment(v["sib-Type"], v["segmentIndex"], None, v["sib-Data-variable"], True)

    def complete(v: dict[str, Any]) -> Segment:
        return Segment(v["sib-Type"], 0, 1, v["sib-Data-fixed"], True)

    def complete_short(v: dict[str, Any]) -> Segment:
        return Segment(v["sib-Type"], 0, 1, v["sib-Data-variable"], True)

    def complete_list(items: list[dict[str, Any]]) -> list[Segment]:
        return [complete_short(item) for item in items]

    if branch == "noSegment":
        return []
    if branch == "firstSegment":
        return [first(value)]
    if branch == "subsequentSegment":
        return [subsequent(value)]
    if branch == "lastSegmentShort":
        return [last_short(value)]
    if branch == "lastAndFirst":
        return [last_short(value["lastSegmentShort"]), first_short(value["firstSegment"])]
    if branch == "lastAndComplete":
        return [last_short(value["lastSegmentShort"]), *complete_list(value["completeSIB-List"])]
    if branch == "lastAndCompleteAndFirst":
        return [
            last_short(value["lastSegmentShort"]),
            *complete_list(value["completeSIB-List"]),
            first_short(value["firstSegment"]),
        ]
    if branch == "completeSIB-List":
        return complete_list(value)
    if branch == "completeAndFirst":
        return [*complete_list(value["completeSIB-List"]), first_short(value["firstSegment"])]
    if branch == "completeSIB":
        return [complete(value)]
    if branch == "lastSegment":
        return [last(value)]
    if branch.startswith("spare"):
        return []
    raise ValueError(f"unrecognised SystemInformation-BCH payload branch: {branch!r}")


def _concatenate_bits(parts: list[BitString]) -> bytes:
    """Concatenate BIT STRINGs at the bit level, then pad to a byte boundary.

    UPER decoding of the reassembled SIB only ever consumes as many bits as
    its own type needs and ignores whatever padding trails it (TS 25.331
    §12.1's padding-bits rule, and Stage A's fixed/variable split already
    established that only the *last* segment may be short) -- so the
    trailing zero bits this adds to reach a byte boundary are always safe.
    """
    bit_count = sum(n for _, n in parts)
    buffer = 0
    for data, n_bits in parts:
        value = int.from_bytes(data, "big") >> (len(data) * 8 - n_bits) if n_bits else 0
        buffer = (buffer << n_bits) | value
    pad = (-bit_count) % 8
    buffer <<= pad
    total_bytes = (bit_count + pad) // 8
    return buffer.to_bytes(total_bytes, "big")


def reassemble(segments: list[Segment]) -> tuple[str, bytes] | None:
    """Reassemble one SIB's segments into ``(sib_type, concatenated_bytes)``.

    ``segments`` need not be pre-sorted or de-duplicated -- that is exactly
    what this function checks. Returns ``None``, per §8.1.1.1.4, if:

    - there are no segments, or the first segment (index 0) is missing;
    - any index in ``range(seg_count)`` is missing (a gap);
    - any index appears more than once (a duplicate);
    - the segments carry more than one distinct ``sib_type``;
    - the segment claiming to be last is not actually the highest index, or
      no segment claims to be last;
    - fewer or more segments were supplied than ``seg_count`` declares.

    A caller that already knows it has an incomplete set (e.g. still
    waiting on later BCH transport blocks) should simply not call this yet
    -- it is not this function's job to distinguish "incomplete so far" from
    "corrupt," both return ``None`` alike, because CLAUDE.md rule 8 forbids
    ever presenting the difference as a decoded result either way.
    """
    if not segments:
        return None

    sib_types = {s.sib_type for s in segments}
    if len(sib_types) != 1:
        return None
    sib_type = sib_types.pop()

    seg_counts = {s.seg_count for s in segments if s.seg_count is not None}
    if len(seg_counts) != 1:
        return None
    seg_count = seg_counts.pop()

    by_index: dict[int, Segment] = {}
    for segment in segments:
        if segment.index in by_index:
            return None  # duplicate
        by_index[segment.index] = segment

    if set(by_index) != set(range(seg_count)):
        return None  # gap, or an index >= seg_count

    last_claims = [i for i, s in by_index.items() if s.is_last]
    if last_claims != [seg_count - 1]:
        return None  # no segment claims last, or the wrong one does

    ordered = [by_index[i].data for i in range(seg_count)]
    return sib_type, _concatenate_bits(ordered)
