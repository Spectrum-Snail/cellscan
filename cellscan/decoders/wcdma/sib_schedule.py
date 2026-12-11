# SPDX-License-Identifier: AGPL-3.0-or-later
"""The MIB's SIB scheduling table, turned into SFN positions (M13 Stage E).

Stage D decoded a MIB whose `sibSb-ReferenceList` names every other system
information block and says where to find it. This module is the arithmetic
that turns each of those entries into the list of system frame numbers its
segments occupy, and nothing else: no signal processing, no ASN.1 decoding,
no reassembly.

**Every value below is TS 25.331 V19.0.0 (2025-09), quoted at the clause.**

§8.1.1.1.5 "Scheduling of system information" defines four parameters per
system information block and one relation:

    -  the number of segments (SEG_COUNT);
    -  the repetition period (SIB_REP). The same value applies to all
       segments;
    -  the position (phase) of the first segment within one cycle of the
       Cell System Frame Number (SIB_POS(0)) [...];
    -  the offset of the subsequent segments in ascending index order
       (SIB_OFF(i), i = 1, 2, ... SEG_COUNT-1)

    The position of the subsequent segments is calculated using the
    following: SIB_POS(i) = SIB_POS(i-1) + SIB_OFF(i).

    The scheduling is based on the Cell System Frame Number (SFN). The SFN
    of a frame at which a particular segment, i [...] occurs, fulfils the
    following relation:  SFN mod SIB_REP = SIB_POS(i)

Three encodings have to be undone to get from the decoded ASN.1 to those
numbers, and all three are easy to get wrong in the quiet direction:

1. **SIB_REP is the CHOICE tag, not a value.** `sib-Pos` is a CHOICE whose
   alternative names are `rep4` ... `rep4096`; the spec's own ASN.1 comment
   reads "The element name indicates the repetition period and the value
   (multiplied by two) indicates the position of the first segment."
2. **SIB_POS is twice the encoded integer**, by that same comment, which is
   consistent with §10.3.8.16's tabular form: "SIB_POS -- Integer
   (0 ..Rep-2 by step of 2)". So an entry decoding as `('rep64', 6)` is
   SIB_REP 64, SIB_POS(0) **12** -- not 6.
3. **SIB_OFF is an ENUMERATED, `so2`..`so32`**, whose label is the value in
   frames ("Integer(2..32 by step of 2)"). Its list is OPTIONAL and its
   documented default (§10.3.8.16) is "that all segments are consecutive,
   i.e. that the SIB_OFF = 2 for all segments", with a documented exception
   for segments straddling a MIB position -- see :func:`segment_positions`.

The MIB's own schedule is not in the table (it would have to describe
itself). TS 25.331 table 8.1.1 fixes it: SIB_POS = 0, SIB_REP = 8 (FDD),
SIB_OFF = 2 -- which is the pattern Stage D's 51 live MIBs independently
landed on (docs/WCDMA_DECODER.md §10.3 item 3).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger("cellscan.decoders.wcdma.sib_schedule")

__all__ = [
    "DEFAULT_SIB_OFF",
    "DEFAULT_SIB_OFF_ACROSS_MIB",
    "MIB_SIB_POS",
    "MIB_SIB_REP",
    "SIB_TYPE_BY_SCHEDULING_TAG",
    "SibSchedule",
    "schedule_for",
    "schedules_from_mib",
    "segment_positions",
]

MIB_SIB_REP = 8
"""TS 25.331 table 8.1.1, Master information block row: "SIB_REP = 8 (FDD)"."""

MIB_SIB_POS = 0
"""TS 25.331 table 8.1.1, Master information block row: "SIB_POS = 0"."""

DEFAULT_SIB_OFF = 2
"""TS 25.331 §10.3.8.16, "SIB_POS offset info" default value: "all segments
are consecutive, i.e., that the SIB_OFF = 2 for all segments"  -  except
across a MIB position, see :data:`DEFAULT_SIB_OFF_ACROSS_MIB`."""

DEFAULT_SIB_OFF_ACROSS_MIB = 4
"""

    The default value is that all segments are consecutive, i.e., that the
    SIB_OFF = 2 for all segments **except when MIB segment/complete MIB is
    scheduled to be transmitted in between segments from same SIB. In that
    case, SIB_OFF=4 in between segments which are scheduled to be
    transmitted at SFNprime = 8*n-2 and 8*n+2**, and SIB_OFF=2 for the rest
    of the segments.

"""

SIB_TYPE_BY_SCHEDULING_TAG = {
    # `SIBSb-TypeAndTag`'s CHOICE tags name a SIB the way the scheduling
    # table does; `SIB-Type`'s ENUMERATED names the same SIB the way a
    # segmentation header does. They are different spellings of the same
    # thing and the join between a schedule and the segments it predicts
    # runs through this map. Listing a SIB here says only that a schedule
    # for it can be turned into SFN positions -- Stage E collects SIB1 and
    # SIB3 and decodes nothing else. The entries beyond those two earn their
    # place by making `sib_collect.off_schedule_segments` a real check: a
    # tag with no mapping would be reported as "off schedule" merely for
    # being unmapped, which is a check that cannot fail for the right
    # reason. A tag genuinely absent from this map is still reported
    # loudly rather than assumed to be somewhere sensible.
    "sysInfoType1": "systemInformationBlockType1",
    "sysInfoType2": "systemInformationBlockType2",
    "sysInfoType3": "systemInformationBlockType3",
    "sysInfoType4": "systemInformationBlockType4",
    "sysInfoType5": "systemInformationBlockType5",
    "sysInfoType6": "systemInformationBlockType6",
    "sysInfoType7": "systemInformationBlockType7",
    "sysInfoType11": "systemInformationBlockType11",
    "sysInfoType12": "systemInformationBlockType12",
    "sysInfoType13": "systemInformationBlockType13",
    "sysInfoType14": "systemInformationBlockType14",
    "sysInfoType15": "systemInformationBlockType15",
    "sysInfoType16": "systemInformationBlockType16",
    "sysInfoType17": "systemInformationBlockType17",
    "sysInfoType18": "systemInformationBlockType18",
    "sysInfoTypeSB1": "schedulingBlock1",
    "sysInfoTypeSB2": "schedulingBlock2",
}


@dataclass(frozen=True)
class SibSchedule:
    """One row of the MIB's scheduling table, decoded into frame numbers."""

    scheduling_tag: str
    """The `SIBSb-TypeAndTag` CHOICE tag, e.g. `"sysInfoType3"`."""
    sib_type: str | None
    """The matching `SIB-Type` ENUMERATED value a segmentation header
    carries, or ``None`` for a SIB this module has no mapping for."""
    value_tag: object
    """Whatever the tag's CHOICE carried -- a `PLMN-ValueTag` for SIB1, a
    `CellValueTag` for most others, `None` for the NULL branches. Carried
    through untouched because a change in it invalidates stored segments
    (§8.1.1.1.4) and Stage E reports it rather than acting on it."""

    seg_count: int
    sib_rep: int
    sib_pos: int
    """SIB_POS(0), in frames -- already doubled out of the encoded value."""
    sib_off: tuple[int, ...]
    """SIB_OFF(1..SEG_COUNT-1), in frames, defaults applied."""

    @property
    def positions(self) -> tuple[int, ...]:
        """SIB_POS(i) for i = 0 .. SEG_COUNT-1."""
        return segment_positions(self.sib_pos, self.seg_count, self.sib_off)

    def segment_sfns(self, cycle: int) -> tuple[int, ...]:
        """The SFN of each segment in repetition cycle `cycle`.

        §8.1.1.1.5's relation `SFN mod SIB_REP = SIB_POS(i)` fixes the
        position within a cycle; the cycle index selects which repetition.
        """
        return tuple(cycle * self.sib_rep + pos for pos in self.positions)

    def cycle_of(self, sfn: int) -> int:
        return sfn // self.sib_rep


def segment_positions(
    sib_pos: int, seg_count: int, sib_off: tuple[int, ...]
) -> tuple[int, ...]:
    """§8.1.1.1.5's recurrence: SIB_POS(i) = SIB_POS(i-1) + SIB_OFF(i).

    `sib_off` may be shorter than `seg_count - 1`, in which case the
    documented default of 2 fills the rest. It is **not** silently truncated
    when longer: a list longer than the segment count means the entry was
    not understood, and this raises rather than picking a prefix.
    """
    if seg_count < 1:
        raise ValueError(f"SEG_COUNT must be at least 1, got {seg_count}")
    if len(sib_off) > seg_count - 1:
        raise ValueError(
            f"SIB_POS offset info has {len(sib_off)} entries for "
            f"SEG_COUNT {seg_count}; at most {seg_count - 1} are meaningful"
        )
    positions = [sib_pos]
    for i in range(1, seg_count):
        if i - 1 < len(sib_off):
            offset = sib_off[i - 1]
        else:
            offset = _default_sib_off(positions[-1])
        positions.append(positions[-1] + offset)
    return tuple(positions)


def _default_sib_off(previous_position: int) -> int:
    """§10.3.8.16's default offset from a segment at `previous_position`.

    2 normally; 4 where the next consecutive position would be the MIB's
    (SFN mod 8 = 0, table 8.1.1). See :data:`DEFAULT_SIB_OFF_ACROSS_MIB`.
    """
    if (previous_position + DEFAULT_SIB_OFF) % MIB_SIB_REP == MIB_SIB_POS:
        return DEFAULT_SIB_OFF_ACROSS_MIB
    return DEFAULT_SIB_OFF


def _sib_off_value(entry: str) -> int:
    """`"so2"` -> 2. The ENUMERATED label *is* the value, in frames."""
    if not entry.startswith("so") or not entry[2:].isdigit():
        raise ValueError(f"unrecognised SibOFF value: {entry!r}")
    return int(entry[2:])


def _sib_rep_and_pos(sib_pos_choice: tuple[str, int]) -> tuple[int, int]:
    """`("rep64", 6)` -> `(64, 12)`. See the module docstring, points 1 and 2."""
    tag, value = sib_pos_choice
    if not tag.startswith("rep") or not tag[3:].isdigit():
        raise ValueError(f"unrecognised sib-Pos alternative: {tag!r}")
    return int(tag[3:]), 2 * int(value)


def schedule_for(reference: dict) -> SibSchedule:
    """One `SchedulingInformationSIBSb` dict -> a :class:`SibSchedule`."""
    tag, value_tag = reference["sibSb-Type"]
    scheduling = reference["scheduling"]["scheduling"]
    sib_rep, sib_pos = _sib_rep_and_pos(scheduling["sib-Pos"])
    # `segCount` carries DEFAULT 1 in the ASN.1, so a decoder is entitled to
    # omit it; §10.3.8.17 gives the same default. Treat absence as 1 rather
    # than as an error.
    seg_count = int(scheduling.get("segCount", 1))
    offsets = tuple(
        _sib_off_value(entry) for entry in scheduling.get("sib-PosOffsetInfo", ())
    )
    schedule = SibSchedule(
        scheduling_tag=tag,
        sib_type=SIB_TYPE_BY_SCHEDULING_TAG.get(tag),
        value_tag=value_tag,
        seg_count=seg_count,
        sib_rep=sib_rep,
        sib_pos=sib_pos,
        sib_off=offsets,
    )
    if any(pos >= sib_rep for pos in schedule.positions):
        # §8.1.1.1.5: "the value of SIB_POS(i) [...] must be less than
        # SIB_REP for all segments". A table that violates it was misread or
        # is malformed; either way, saying so beats predicting a position
        # that cannot occur.
        raise ValueError(
            f"{tag}: SIB_POS {schedule.positions} not all below SIB_REP {sib_rep}"
        )
    return schedule


def schedules_from_mib(mib: dict) -> list[SibSchedule]:
    """Every row of a decoded MIB's `sibSb-ReferenceList`, in table order."""
    return [schedule_for(reference) for reference in mib["sibSb-ReferenceList"]]
