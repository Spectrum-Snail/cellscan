# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage E: collecting SIB segments across TTIs, and the identity set.

No hardware, no capture, no IQ. Every soft bit here comes from Stage A's
encoder oracle wrapped around Stage B's ASN.1: a synthetic base station that
broadcasts a MIB every 8 frames and its SIB1 and SIB3 where its own
scheduling table says it will, exactly as a real one does. The live results
are in `docs/WCDMA_DECODER.md` §11 and were produced by
`tools/wcdma_stage_e.py`, which does not run here because 2.1 GB of IQ does
not belong in a test suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma import rrc_asn1, sib_collect, nas_system_info
from cellscan.decoders.wcdma.bch_codec import bits_to_soft, encode_bch
from cellscan.decoders.wcdma.sib_collect import (
    SIB1_TYPE,
    SIB3_TYPE,
    collect_sib,
    decode_tti,
    identity_from_decodes,
    off_schedule_segments,
    sfn_alignment,
    tti_decodes,
)
from cellscan.decoders.wcdma.sib_schedule import schedules_from_mib
from cellscan.model.wcdma_constants import (
    BCH_TRANSPORT_BLOCK_BITS,
    PCCPCH_BITS_PER_FRAME,
)

MCC = "001"
MNC = "05"
LAC = 258
CELL_IDENTITY = 0x0000102
SIB1_REP, SIB1_POS = 32, 4
SIB3_REP, SIB3_POS = 16, 2


# ---------------------------------------------------------------------------
# A synthetic base station
# ---------------------------------------------------------------------------


def _mib(sib1_seg_count: int = 1) -> dict:
    return {
        "mib-ValueTag": 3,
        "plmn-Type": (
            "gsm-MAP",
            {
                "plmn-Identity": {
                    "mcc": [int(c) for c in MCC],
                    "mnc": [int(c) for c in MNC],
                }
            },
        ),
        "sibSb-ReferenceList": [
            {
                "sibSb-Type": ("sysInfoType1", 14),
                "scheduling": {
                    "scheduling": {
                        "segCount": sib1_seg_count,
                        "sib-Pos": (f"rep{SIB1_REP}", SIB1_POS // 2),
                    }
                },
            },
            {
                "sibSb-Type": ("sysInfoType3", 2),
                "scheduling": {
                    "scheduling": {
                        "segCount": 1,
                        "sib-Pos": (f"rep{SIB3_REP}", SIB3_POS // 2),
                    }
                },
            },
        ],
    }


def _sib1() -> dict:
    return {
        "cn-CommonGSM-MAP-NAS-SysInfo": (
            nas_system_info.build_common_gsm_map_nas_system_info(LAC)
        ),
        "cn-DomainSysInfoList": [
            {
                "cn-DomainIdentity": "cs-domain",
                "cn-Type": ("gsm-MAP", b"\x14\x01"),
                "cn-DRX-CycleLengthCoeff": 6,
            }
        ],
    }


def _sib3() -> dict:
    return {
        "sib4indicator": False,
        # A 28-bit BIT STRING is left-justified in its 4 bytes: the first
        # (most significant) bit of the string is bit 8 of octet 1, so the
        # value shifts up by the 4 unused bits.
        "cellIdentity": ((CELL_IDENTITY << 4).to_bytes(4, "big"), 28),
        "cellSelectReselectInfo": {
            "cellSelectQualityMeasure": ("cpich-RSCP", None),
            "modeSpecificInfo": ("fdd", {"q-QualMin": -18, "q-RxlevMin": -58}),
            "q-Hyst-l-S": 2,
            "t-Reselection-S": 1,
            "maxAllowedUL-TX-Power": 24,
        },
        "cellAccessRestriction": {
            "cellBarred": ("notBarred", None),
            "cellReservedForOperatorUse": "notReserved",
            "cellReservationExtension": "notReserved",
        },
    }


def _bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _tti_soft(payload: tuple, sfn: int) -> np.ndarray:
    """One TTI of noiseless soft bits carrying `payload` at `sfn`.

    The SFN goes on the wire in the field the spec puts it in --
    `sfn-Prime`, halved (TS 25.331 §10.2.48) -- so the collector has to read
    it back rather than infer it from where the TTI sits.
    """
    assert sfn % 2 == 0, "a TTI starts on an even SFN"
    message = {"message": {"sfn-Prime": sfn // 2, "payload": payload}}
    encoded = rrc_asn1.encode_bcch_bch_message(message)
    bits = _bits(encoded)
    # A full 222-bit first segment fills the transport block exactly (11 bits
    # of sfn-Prime + 4 of payload CHOICE + 5 of sib-Type + 4 of seg-Count +
    # 222 = 246), and the UPER codec pads its output to a byte boundary, so the
    # tail past 246 bits is padding and must be zero.
    assert not bits[BCH_TRANSPORT_BLOCK_BITS:].any(), "message overruns one TTI"
    block = np.zeros(BCH_TRANSPORT_BLOCK_BITS, dtype=np.uint8)
    keep = min(bits.size, BCH_TRANSPORT_BLOCK_BITS)
    block[:keep] = bits[:keep]
    return bits_to_soft(encode_bch(block)).reshape(2, PCCPCH_BITS_PER_FRAME)


def _complete(sib_type: str, data: bytes) -> tuple:
    return (
        "completeSIB-List",
        [{"sib-Type": sib_type, "sib-Data-variable": (data, len(data) * 8)}],
    )


def _payload_at(sfn: int, mib: dict, sib1_segments: list[tuple] | None = None) -> tuple:
    """What the synthetic cell broadcasts in the TTI starting at `sfn`."""
    if sfn % 8 == 0:
        return _complete("masterInformationBlock", rrc_asn1.encode_mib(mib))
    if sib1_segments is not None and sfn % SIB1_REP in _sib1_positions(len(sib1_segments)):
        index = _sib1_positions(len(sib1_segments)).index(sfn % SIB1_REP)
        return sib1_segments[index]
    if sib1_segments is None and sfn % SIB1_REP == SIB1_POS:
        return _complete(SIB1_TYPE, rrc_asn1.encode_sib1(_sib1()))
    if sfn % SIB3_REP == SIB3_POS:
        return _complete(SIB3_TYPE, rrc_asn1.encode_sib3(_sib3()))
    return ("noSegment", None)


def _sib1_positions(seg_count: int) -> list[int]:
    from cellscan.decoders.wcdma.sib_schedule import segment_positions

    return list(segment_positions(SIB1_POS, seg_count, ()))


def _two_sib1_segments() -> list[tuple]:
    """SIB1 split across two TTIs: a 222-bit first segment, then the rest.

    The payload is the real encoded SIB1 zero-padded past one segment, which
    is what forces a second segment; UPER ignores the trailing padding on
    reassembly (TS 25.331 §12.1), so the decoded SIB1 is unchanged.
    """
    data = rrc_asn1.encode_sib1(_sib1())
    bits = np.zeros(320, dtype=np.uint8)
    source = _bits(data)
    bits[: source.size] = source
    first = np.packbits(bits[:222].reshape(-1))
    rest = bits[222:]
    last = np.packbits(rest)
    return [
        (
            "firstSegment",
            {
                "sib-Type": SIB1_TYPE,
                "seg-Count": 2,
                "sib-Data-fixed": (first.tobytes(), 222),
            },
        ),
        (
            "lastSegmentShort",
            {
                "sib-Type": SIB1_TYPE,
                "segmentIndex": 1,
                "sib-Data-variable": (last.tobytes(), rest.size),
            },
        ),
    ]


def _frames(
    n_frames: int,
    first_sfn: int = 0,
    sib1_segments: list[tuple] | None = None,
    drop_sfns: tuple[int, ...] = (),
    mib: dict | None = None,
) -> np.ndarray:
    """A whole window of soft bits, frame by frame, as Stage C would emit it.

    `drop_sfns` replaces a TTI's soft bits with noise, which is what a block
    the Viterbi decoder loses looks like: the CRC fails and the TTI carries
    nothing.
    """
    mib = mib or _mib(1 if sib1_segments is None else len(sib1_segments))
    rng = np.random.default_rng(4)
    out = np.zeros((n_frames, PCCPCH_BITS_PER_FRAME))
    for k in range(n_frames // 2):
        sfn = first_sfn + 2 * k
        if sfn in drop_sfns:
            out[2 * k : 2 * k + 2] = rng.standard_normal((2, PCCPCH_BITS_PER_FRAME))
            continue
        out[2 * k : 2 * k + 2] = _tti_soft(_payload_at(sfn, mib, sib1_segments), sfn)
    return out


# ---------------------------------------------------------------------------
# SFN recovery
# ---------------------------------------------------------------------------


def test_sfn_comes_from_the_wire_and_doubles_out_of_sfn_prime():
    decode = decode_tti(_tti_soft(("noSegment", None), 1234))
    assert decode.crc_ok
    assert decode.sfn_prime == 617
    assert decode.sfn == 1234


def test_alignment_agrees_with_every_crc_passing_tti():
    decodes = tti_decodes(_frames(64, first_sfn=100), 0)
    alignment = sfn_alignment(decodes)
    assert alignment.sfn_at_tti_zero == 100
    assert alignment.n_disagree == 0
    assert alignment.n_agree == 32
    assert alignment.sfn_at(5) == 110
    assert alignment.tti_of_sfn(110) == 5


def test_alignment_is_not_inferred_from_segment_ordering():
    # A window whose first TTI is a lost block still lands on the right SFN,
    # because the answer comes from the surviving TTIs' own sfn-Prime and
    # never from counting arrivals.
    decodes = tti_decodes(_frames(32, first_sfn=200, drop_sfns=(200, 202)), 0)
    alignment = sfn_alignment(decodes)
    assert alignment.sfn_at_tti_zero == 200
    assert alignment.n_disagree == 0


def test_alignment_reports_a_dissenter_rather_than_averaging_it_away():
    frames = _frames(32, first_sfn=0)
    frames[8:10] = _tti_soft(("noSegment", None), 900)  # a TTI from elsewhere
    alignment = sfn_alignment(tti_decodes(frames, 0))
    assert alignment.sfn_at_tti_zero == 0
    assert alignment.n_disagree == 1


def test_no_sfn_anywhere_reports_none_rather_than_a_default():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((16, PCCPCH_BITS_PER_FRAME))
    assert sfn_alignment(tti_decodes(noise, 0)) is None


# ---------------------------------------------------------------------------
# Collection against the schedule
# ---------------------------------------------------------------------------


def _collected(frames: np.ndarray, sib_type: str):
    decodes = tti_decodes(frames, 0)
    alignment = sfn_alignment(decodes)
    mib = next(d.mib for d in decodes if d.mib is not None)
    schedule = next(
        s for s in schedules_from_mib(mib) if s.sib_type == sib_type
    )
    return decodes, alignment, collect_sib(decodes, alignment, schedule)


def test_a_single_segment_sib_is_collected_at_its_scheduled_position():
    _d, _a, occurrences = _collected(_frames(128), SIB3_TYPE)
    complete = [o for o in occurrences if o.complete]
    assert complete, "SIB3 should be complete in at least one cycle"
    for occurrence in complete:
        assert all(sfn % SIB3_REP == SIB3_POS for sfn in occurrence.found_sfns)


def test_lac_and_cell_identity_come_back_at_the_values_broadcast():
    decodes = tti_decodes(_frames(160), 0)
    identity = identity_from_decodes(decodes)
    assert identity.plmn == (MCC, MNC)
    assert identity.lac == LAC
    assert identity.cell_identity == CELL_IDENTITY
    assert identity.complete
    assert identity.notes == []


def test_a_segmented_sib_is_reassembled_across_two_ttis():
    frames = _frames(160, sib1_segments=_two_sib1_segments())
    decodes = tti_decodes(frames, 0)
    identity = identity_from_decodes(decodes)
    assert [s.seg_count for s in identity.schedules if s.sib_type == SIB1_TYPE] == [2]
    complete = [o for o in identity.sib1 if o.complete]
    assert complete and len(complete[0].found_sfns) == 2
    assert identity.lac == LAC


def test_a_missing_segment_yields_a_null_result_not_a_partial():
    segments = _two_sib1_segments()
    positions = _sib1_positions(2)
    # Lose every TTI carrying the second segment of SIB1.
    drop = tuple(
        sfn
        for sfn in range(0, 160, 2)
        if sfn % SIB1_REP == positions[1]
    )
    frames = _frames(160, sib1_segments=segments, drop_sfns=drop)
    decodes = tti_decodes(frames, 0)
    identity = identity_from_decodes(decodes)
    assert identity.lac is None
    assert all(not o.complete for o in identity.sib1)
    assert all(o.payload is None for o in identity.sib1)
    assert any("missing" in (o.error or "") for o in identity.sib1)
    assert identity.cell_identity == CELL_IDENTITY, "SIB3 is unaffected"
    assert not identity.complete


def test_a_cycle_whose_scheduled_tti_failed_crc_is_null_and_says_so():
    frames = _frames(160, drop_sfns=(SIB1_POS + SIB1_REP,))
    _d, _a, occurrences = _collected(frames, SIB1_TYPE)
    lost = [o for o in occurrences if o.cycle == 1]
    assert lost and not lost[0].complete
    assert lost[0].missing_sfns == (SIB1_POS + SIB1_REP,)
    assert any(o.complete for o in occurrences), "other cycles still decode"


def test_segments_arriving_where_the_schedule_predicts_is_checkable():
    decodes, alignment, _o = _collected(_frames(160), SIB1_TYPE)
    mib = next(d.mib for d in decodes if d.mib is not None)
    assert off_schedule_segments(decodes, alignment, schedules_from_mib(mib)) == {}


def test_a_segment_off_its_scheduled_position_is_reported_not_ignored():
    frames = _frames(160)
    # Put a SIB3 segment in a TTI the schedule says carries nothing.
    frames[12:14] = _tti_soft(
        _complete(SIB3_TYPE, rrc_asn1.encode_sib3(_sib3())), 12
    )
    decodes, alignment, _o = _collected(frames, SIB3_TYPE)
    mib = next(d.mib for d in decodes if d.mib is not None)
    off = off_schedule_segments(decodes, alignment, schedules_from_mib(mib))
    assert off.get(SIB3_TYPE) == [12]


def test_an_off_schedule_segment_is_not_used_to_fill_a_gap():
    # The stray copy above sits at SFN 12, in cycle 0 of SIB3, whose real
    # position (SFN 2) was lost. The occurrence stays null.
    frames = _frames(160, drop_sfns=(2,))
    frames[12:14] = _tti_soft(
        _complete(SIB3_TYPE, rrc_asn1.encode_sib3(_sib3())), 12
    )
    _d, _a, occurrences = _collected(frames, SIB3_TYPE)
    cycle0 = [o for o in occurrences if o.cycle == 0]
    assert cycle0 and not cycle0[0].complete


def test_a_sib_the_mib_does_not_schedule_is_reported_as_such():
    mib = _mib()
    mib["sibSb-ReferenceList"] = [mib["sibSb-ReferenceList"][1]]  # SIB3 only
    identity = identity_from_decodes(tti_decodes(_frames(160, mib=mib), 0))
    assert identity.lac is None
    assert identity.cell_identity == CELL_IDENTITY
    assert any("SIB1 is not scheduled" in note for note in identity.notes)


def test_collect_refuses_a_schedule_it_has_no_sib_type_for():
    decodes = tti_decodes(_frames(32), 0)
    alignment = sfn_alignment(decodes)
    schedule = next(
        s for s in schedules_from_mib(next(d.mib for d in decodes if d.mib))
        if s.sib_type == SIB1_TYPE
    )
    unmapped = type(schedule)(
        scheduling_tag="sysInfoType11", sib_type=None, value_tag=1,
        seg_count=1, sib_rep=128, sib_pos=20, sib_off=(),
    )
    with pytest.raises(ValueError, match="no SIB-Type mapping"):
        collect_sib(decodes, alignment, unmapped)


def test_the_cn_domain_elements_read_back_at_their_own_clause():
    identity = identity_from_decodes(tti_decodes(_frames(160), 0))
    assert identity.cn_domain["cs"].t3212_decihours == 20
    assert identity.cn_domain["cs"].attach_detach_allowed is True


def test_a_window_with_no_mib_reports_no_identity_at_all():
    rng = np.random.default_rng(7)
    identity = identity_from_decodes(
        tti_decodes(rng.standard_normal((32, PCCPCH_BITS_PER_FRAME)), 0)
    )
    assert (identity.plmn, identity.lac, identity.cell_identity) == (None, None, None)
    assert identity.notes == ["no MIB decoded in this window"]
