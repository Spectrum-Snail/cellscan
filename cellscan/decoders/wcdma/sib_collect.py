# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collecting SIB segments across TTIs and reassembling them (M13 Stage E).

Stage D (`bch_system_info.py`) decodes **one** 20 ms TTI at a time and looks
only for a master information block, because the MIB is never segmented in
practice and repeats every 8 frames. SIB1 and SIB3 are neither: they occupy a
position in a repetition cycle that the MIB's own scheduling table specifies
(`sib_schedule.py`), they may be segmented across several TTIs, and a
missing segment means the whole system information block is discarded rather
than partially reported (TS 25.331 §8.1.1.1.4). This module is the part of
Stage E that sits between those two facts.

The pipeline, and which module owns each step:

    Stage C + timing.py   ->  frames_soft, timing-tracked over ~3 s
    tti_decodes()         ->  one decode per TTI: CRC, SFN, segments
    sfn_alignment()       ->  which TTI carries which system frame number
    collect_sib()         ->  segments of one SIB, per repetition cycle
    sib_reassembler       ->  the §8.1.1.1.4 discard rule, unchanged
    rrc_asn1              ->  the named fields

**Three rules this module does not bend.**

1. **SFN comes off the wire, from `sfn-Prime`.** It is not inferred from
   segment ordering, from the MIB's 8-frame repetition, or from the position
   of anything in the capture. TS 25.331 §10.2.48 defines the field as
   "Integer(0..4094 by step of 2)" with "SFN=SFNprime (for first 10ms frame
   of 20ms TTI), SFN=SFNprime+1 (for last 10ms frame)", and the Annex ASN.1
   halves it for the wire ("Actual value SFN-Prime = 2 * IE value"), so the
   decoded integer doubles back into an SFN. Every CRC-passing TTI carries
   one, so the mapping is over-determined and :func:`sfn_alignment` reports
   how many TTIs agreed rather than trusting one.
2. **A segment that is missing is missing.** A repetition cycle short of one
   segment yields ``None`` for that cycle -- never a partial payload, never
   a decode of what did arrive. The reassembler already enforces this and
   this module does not work around it.
3. **Nothing here votes.** Where two cycles yield different content, both are
   reported; where a cycle's segments disagree, the reassembler returns
   ``None``. Consensus is something the caller reads off the report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cellscan.decoders.wcdma import rrc_asn1, sib_reassembler
from cellscan.decoders.wcdma.bch_codec import decode_bch
from cellscan.decoders.wcdma.bch_system_info import (
    MIB_SIB_TYPE,
    transport_block_to_bytes,
)
from cellscan.decoders.wcdma.sib_reassembler import Segment
from cellscan.decoders.wcdma.sib_schedule import SibSchedule, schedules_from_mib
from cellscan.model.wcdma_constants import BCH_TTI_RADIO_FRAMES

logger = logging.getLogger("cellscan.decoders.wcdma.sib_collect")

__all__ = [
    "SIB1_TYPE",
    "SIB3_TYPE",
    "SfnAlignment",
    "SibOccurrence",
    "TtiDecode",
    "IdentityReport",
    "cell_identity_from_occurrence",
    "collect_sib",
    "lac_from_occurrence",
    "identity_from_decodes",
    "off_schedule_segments",
    "sfn_alignment",
    "tti_decodes",
]

SIB1_TYPE = "systemInformationBlockType1"
SIB3_TYPE = "systemInformationBlockType3"


@dataclass(frozen=True)
class TtiDecode:
    """One 20 ms TTI, decoded as far as its segmentation headers.

    Stage D's `BchAttempt` stops at the MIB; this keeps the segments, which
    is the whole difference between reading a MIB and reading a SIB.
    """

    tti_index: int
    crc_ok: bool
    sfn_prime: int | None = None
    payload_branch: str | None = None
    segments: tuple[Segment, ...] = ()
    mib: dict[str, Any] | None = None
    error: str | None = None

    @property
    def sfn(self) -> int | None:
        """The SFN of this TTI's **first** radio frame.

        TS 25.331 §10.2.48: "SFN=SFNprime (for first 10ms frame of 20ms
        TTI)", and the ASN.1's "Actual value SFN-Prime = 2 * IE value"
        undoes the halving the wire format applies.
        """
        return None if self.sfn_prime is None else 2 * self.sfn_prime

    def segments_of(self, sib_type: str) -> tuple[Segment, ...]:
        return tuple(s for s in self.segments if s.sib_type == sib_type)


def decode_tti(tti_soft: np.ndarray, tti_index: int = 0) -> TtiDecode:
    """Soft bits for one TTI, shape (2, 270), to a :class:`TtiDecode`.

    The MIB is decoded when one is present because it is free at this point
    and carries the scheduling table Stage E needs; every other SIB type is
    left as raw segments for :func:`collect_sib` to assemble.
    """
    transport_block, crc_ok = decode_bch(tti_soft)
    if not crc_ok:
        return TtiDecode(tti_index, False)

    try:
        message = rrc_asn1.decode_bcch_bch_message(
            transport_block_to_bytes(transport_block)
        )
    except Exception as exc:  # malformed UPER can raise several decoder exceptions
        return TtiDecode(tti_index, True, error=f"{type(exc).__name__}: {exc}")

    bch = message["message"]
    sfn_prime = bch.get("sfn-Prime")
    branch = bch["payload"][0]
    try:
        segments = tuple(sib_reassembler.extract_segments(bch["payload"]))
    except ValueError as exc:
        return TtiDecode(
            tti_index, True, sfn_prime=sfn_prime, payload_branch=branch,
            error=f"ValueError: {exc}",
        )

    mib = None
    mib_segments = [s for s in segments if s.sib_type == MIB_SIB_TYPE]
    if mib_segments:
        reassembled = sib_reassembler.reassemble(mib_segments)
        if reassembled is not None:
            try:
                mib = rrc_asn1.decode_mib(reassembled[1])
            except Exception as exc:
                logger.debug("TTI %d: MIB present but undecodable: %s", tti_index, exc)

    return TtiDecode(
        tti_index, True, sfn_prime=sfn_prime, payload_branch=branch,
        segments=segments, mib=mib,
    )


def tti_decodes(frames_soft: np.ndarray, tti_hypothesis: int) -> list[TtiDecode]:
    """Decode every TTI of one pairing across a whole tracked window.

    `tti_hypothesis` is the index of the radio frame the 20 ms TTI grid
    starts on -- Stage D adjudicates it by CRC and Stage E is handed the
    answer rather than re-deciding it.
    """
    frames = np.asarray(frames_soft, dtype=np.float64)
    usable = (frames.shape[0] - tti_hypothesis) // BCH_TTI_RADIO_FRAMES
    out: list[TtiDecode] = []
    for k in range(usable):
        start = tti_hypothesis + k * BCH_TTI_RADIO_FRAMES
        out.append(decode_tti(frames[start : start + BCH_TTI_RADIO_FRAMES], k))
    return out


@dataclass(frozen=True)
class SfnAlignment:
    """Which system frame number each TTI of the window carries.

    `sfn_at(0)` is the SFN of the first TTI's first radio frame; TTIs are
    20 ms and SFN counts 10 ms frames, so consecutive TTIs differ by 2.
    """

    sfn_at_tti_zero: int
    n_agree: int
    """CRC-passing TTIs whose own `sfn-Prime` matches this alignment."""
    n_disagree: int
    """CRC-passing TTIs whose `sfn-Prime` does not. Non-zero is a finding --
    an SFN wrap, or a window that spans two cells -- and is reported, never
    averaged away."""
    wrapped: bool
    """Whether the window crosses the SFN cycle (0..4095) boundary."""

    def sfn_at(self, tti_index: int) -> int:
        return (self.sfn_at_tti_zero + 2 * tti_index) % SFN_CYCLE_FRAMES

    def tti_of_sfn(self, sfn: int) -> int:
        """Inverse of :meth:`sfn_at`; may be negative or past the window."""
        return ((sfn - self.sfn_at_tti_zero) % SFN_CYCLE_FRAMES) // 2


SFN_CYCLE_FRAMES = 4096
"""TS 25.331 §10.2.48: SFNprime is Integer(0..4094 by step of 2), so SFN runs
0..4095 and wraps. At 10 ms a frame that is a 40.96 s cycle."""


def sfn_alignment(decodes: list[TtiDecode]) -> SfnAlignment | None:
    """Fix the TTI-to-SFN mapping from the `sfn-Prime` fields on the wire.

    Every CRC-passing TTI carries its own SFN, so the mapping is
    over-determined: each one implies `sfn_at_tti_zero = sfn - 2*index`, and
    a healthy window has them all implying the same value. The modal value
    wins and the count of dissenters is reported rather than hidden --
    returning ``None`` only when nothing carried an SFN at all.

    A single corrupt-but-CRC-passing block would be a dissenter, not a
    corruption of the answer, which is why the mode is taken over the whole
    window instead of anchoring on the first TTI that decoded.
    """
    implied: dict[int, int] = {}
    for decode in decodes:
        sfn = decode.sfn
        if sfn is None:
            continue
        base = (sfn - 2 * decode.tti_index) % SFN_CYCLE_FRAMES
        implied[base] = implied.get(base, 0) + 1
    if not implied:
        return None
    base, agree = max(implied.items(), key=lambda kv: kv[1])
    disagree = sum(implied.values()) - agree
    last = max((d.tti_index for d in decodes), default=0)
    wrapped = base + 2 * last >= SFN_CYCLE_FRAMES
    return SfnAlignment(base, agree, disagree, wrapped)


@dataclass
class SibOccurrence:
    """One repetition cycle of one SIB: what was expected, what arrived."""

    sib_type: str
    cycle: int
    expected_sfns: tuple[int, ...]
    found_sfns: tuple[int, ...]
    missing_sfns: tuple[int, ...]
    """Scheduled positions whose TTI did not yield a segment of this type --
    a failed CRC, a TTI outside the capture, or a TTI carrying something
    else. Any entry here forces `payload` to ``None``."""
    payload: bytes | None = None
    decoded: dict[str, Any] | None = None
    error: str | None = None

    @property
    def complete(self) -> bool:
        return self.payload is not None


def collect_sib(
    decodes: list[TtiDecode],
    alignment: SfnAlignment,
    schedule: SibSchedule,
    decode_payload: bool = True,
) -> list[SibOccurrence]:
    """Every repetition cycle of one scheduled SIB visible in the window.

    For each cycle the scheduling table predicts a set of SFNs
    (§8.1.1.1.5's `SFN mod SIB_REP = SIB_POS(i)`); this looks in exactly
    those TTIs, takes the segments of the right SIB type, and hands the set
    to the reassembler. Segments found at positions the schedule does not
    predict are **not** used -- they are counted by
    :func:`off_schedule_segments` as a consistency check on the whole chain,
    which is the more interesting thing to do with them.
    """
    if schedule.sib_type is None:
        raise ValueError(f"no SIB-Type mapping for {schedule.scheduling_tag!r}")

    by_tti = {d.tti_index: d for d in decodes}
    indices = sorted(by_tti)
    if not indices:
        return []
    first_sfn = alignment.sfn_at(indices[0])
    last_sfn = alignment.sfn_at_tti_zero + 2 * indices[-1]

    out: list[SibOccurrence] = []
    first_cycle = (alignment.sfn_at_tti_zero + 2 * indices[0]) // schedule.sib_rep
    last_cycle = last_sfn // schedule.sib_rep
    for cycle in range(first_cycle, last_cycle + 1):
        expected = schedule.segment_sfns(cycle)
        segments: list[Segment] = []
        found: list[int] = []
        missing: list[int] = []
        for sfn in expected:
            tti = by_tti.get(alignment.tti_of_sfn(sfn % SFN_CYCLE_FRAMES))
            here = () if tti is None else tti.segments_of(schedule.sib_type)
            if here:
                segments.extend(here)
                found.append(sfn)
            else:
                missing.append(sfn)

        occurrence = SibOccurrence(
            sib_type=schedule.sib_type,
            cycle=cycle,
            expected_sfns=expected,
            found_sfns=tuple(found),
            missing_sfns=tuple(missing),
        )
        if not segments:
            occurrence.error = "no segment of this SIB type at any scheduled position"
            out.append(occurrence)
            continue
        if missing:
            # §8.1.1.1.4: "The UE shall discard system information blocks of
            # which segments were missing". Not a partial, not a best effort.
            occurrence.error = f"{len(missing)} of {len(expected)} segments missing"
            out.append(occurrence)
            continue

        reassembled = sib_reassembler.reassemble(segments)
        if reassembled is None:
            occurrence.error = "segments present but rejected by the §8.1.1.1.4 rule"
            out.append(occurrence)
            continue

        _sib_type, payload = reassembled
        occurrence.payload = payload
        if decode_payload:
            try:
                occurrence.decoded = rrc_asn1.decode_sib_payload(
                    schedule.sib_type, payload
                )
            except KeyError:
                occurrence.error = "no ASN.1 decoder for this SIB type"
            except Exception as exc:
                occurrence.error = f"{type(exc).__name__}: {exc}"
        out.append(occurrence)

    logger.debug(
        "%s: %d cycles, %d complete",
        schedule.sib_type, len(out), sum(1 for o in out if o.complete),
    )
    return out


def off_schedule_segments(
    decodes: list[TtiDecode], alignment: SfnAlignment, schedules: list[SibSchedule]
) -> dict[str, list[int]]:
    """SFNs where a segment appeared that its own schedule does not predict.

    This is the SIB-level version of the check Stage D ran on the MIB
    (docs/WCDMA_DECODER.md §10.3 item 3): the decoder knows nothing about
    where a SIB is supposed to appear, so segments landing exactly where an
    independently-decoded scheduling table predicts is evidence neither half
    could have manufactured. An empty result is the expected one; a
    non-empty result is a finding, not an error to suppress.
    """
    positions = {
        s.sib_type: (s.sib_rep, set(s.positions)) for s in schedules if s.sib_type
    }
    out: dict[str, list[int]] = {}
    for decode in decodes:
        if not decode.segments:
            continue
        sfn = alignment.sfn_at(decode.tti_index)
        for segment in decode.segments:
            if segment.sib_type == MIB_SIB_TYPE:
                continue
            entry = positions.get(segment.sib_type)
            if entry is None:
                out.setdefault(segment.sib_type, []).append(sfn)
                continue
            rep, allowed = entry
            if sfn % rep not in allowed:
                out.setdefault(segment.sib_type, []).append(sfn)
    return out


def lac_from_occurrence(occurrence: SibOccurrence) -> int | None:
    """The Location Area Code from a complete SIB1 occurrence, or ``None``."""
    if occurrence.sib_type != SIB1_TYPE or occurrence.decoded is None:
        return None
    return rrc_asn1.lac_from_sib1(occurrence.decoded)


def cell_identity_from_occurrence(occurrence: SibOccurrence) -> int | None:
    """The 28-bit Cell Identity from a complete SIB3 occurrence, or ``None``."""
    if occurrence.sib_type != SIB3_TYPE or occurrence.decoded is None:
        return None
    try:
        return rrc_asn1.cell_identity_from_sib3(occurrence.decoded)
    except (KeyError, ValueError):
        return None


@dataclass
class IdentityReport:
    """The full identity set for one cell, and the evidence for each field."""

    plmn: tuple[str, str] | None = None
    lac: int | None = None
    cell_identity: int | None = None
    cn_domain: dict[str, Any] = field(default_factory=dict)
    """SIB1's CS and PS domain NAS system information elements (TS 24.008
    §10.5.1.12.2 and §10.5.1.12.3), decoded. Not identity -- corroboration
    that the opaque octet strings beside the LAC read sane."""
    schedules: list[SibSchedule] = field(default_factory=list)
    sib1: list[SibOccurrence] = field(default_factory=list)
    sib3: list[SibOccurrence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return None not in (self.plmn, self.lac, self.cell_identity)


def identity_from_decodes(decodes: list[TtiDecode]) -> IdentityReport:
    """PLMN, LAC and Cell Identity from one cell's decoded TTIs.

    A field that could not be recovered stays ``None`` and the reason lands
    in `notes`. Nothing is defaulted and nothing is guessed.
    """
    report = IdentityReport()

    mibs = [d.mib for d in decodes if d.mib is not None]
    if not mibs:
        report.notes.append("no MIB decoded in this window")
        return report
    plmns = {rrc_asn1.plmn_from_mib(mib) for mib in mibs}
    plmns.discard(None)
    if len(plmns) == 1:
        report.plmn = plmns.pop()
    elif plmns:
        report.notes.append(f"MIBs disagree on PLMN: {sorted(plmns)}")

    alignment = sfn_alignment(decodes)
    if alignment is None:
        report.notes.append("no sfn-Prime on any CRC-passing TTI")
        return report

    # The scheduling table is read from the MIB that decoded most recently
    # in the window, but every MIB in a window normally carries the same
    # one; a disagreement is recorded.
    tables = {
        tuple(
            (s.scheduling_tag, s.sib_rep, s.sib_pos, s.seg_count)
            for s in schedules_from_mib(mib)
        )
        for mib in mibs
    }
    if len(tables) > 1:
        report.notes.append(f"{len(tables)} distinct scheduling tables in one window")
    report.schedules = schedules_from_mib(mibs[-1])

    for schedule in report.schedules:
        if schedule.sib_type == SIB1_TYPE:
            report.sib1 = collect_sib(decodes, alignment, schedule)
        elif schedule.sib_type == SIB3_TYPE:
            report.sib3 = collect_sib(decodes, alignment, schedule)

    if not any(s.sib_type == SIB1_TYPE for s in report.schedules):
        report.notes.append("SIB1 is not scheduled in this cell's MIB")
    if not any(s.sib_type == SIB3_TYPE for s in report.schedules):
        report.notes.append("SIB3 is not scheduled in this cell's MIB")

    lacs = {
        value
        for value in (lac_from_occurrence(o) for o in report.sib1)
        if value is not None
    }
    if len(lacs) == 1:
        report.lac = lacs.pop()
        decoded = next(o.decoded for o in report.sib1 if o.decoded is not None)
        report.cn_domain = rrc_asn1.cn_domain_sys_info_from_sib1(decoded)
    elif lacs:
        report.notes.append(f"SIB1 occurrences disagree on LAC: {sorted(lacs)}")
    elif report.sib1:
        complete = sum(1 for o in report.sib1 if o.complete)
        report.notes.append(
            f"SIB1 scheduled, {len(report.sib1)} cycles seen, {complete} "
            f"reassembled, no LAC read from any of them"
        )

    ids = {
        value
        for value in (cell_identity_from_occurrence(o) for o in report.sib3)
        if value is not None
    }
    if len(ids) == 1:
        report.cell_identity = ids.pop()
    elif ids:
        report.notes.append(f"SIB3 occurrences disagree on Cell Identity: {sorted(ids)}")
    elif report.sib3:
        report.notes.append(
            f"SIB3 scheduled, {len(report.sib3)} cycles seen, none complete"
        )

    return report
