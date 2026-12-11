# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage E: the MIB's SIB scheduling table, turned into SFN positions.

Pure arithmetic over TS 25.331 §8.1.1.1.5 and §10.3.8.16 -- no signal, no
capture, no IQ. The live confirmation that these positions are where segments
actually arrive is in `docs/WCDMA_DECODER.md` §11.
"""

from __future__ import annotations

import pytest

from cellscan.decoders.wcdma.sib_schedule import (
    DEFAULT_SIB_OFF,
    DEFAULT_SIB_OFF_ACROSS_MIB,
    MIB_SIB_POS,
    MIB_SIB_REP,
    schedule_for,
    schedules_from_mib,
    segment_positions,
)


def _entry(tag: str, value_tag, rep: str, pos: int, seg_count: int = 1, offsets=None):
    scheduling: dict = {"segCount": seg_count, "sib-Pos": (rep, pos)}
    if offsets is not None:
        scheduling["sib-PosOffsetInfo"] = list(offsets)
    return {"sibSb-Type": (tag, value_tag), "scheduling": {"scheduling": scheduling}}


# ---------------------------------------------------------------------------
# The three encodings that have to be undone
# ---------------------------------------------------------------------------


def test_sib_rep_comes_from_the_choice_tag():
    schedule = schedule_for(_entry("sysInfoType3", 2, "rep16", 1))
    assert schedule.sib_rep == 16


def test_sib_pos_is_twice_the_encoded_value():
    # The spec's own ASN.1 comment: "the value (multiplied by two) indicates
    # the position of the first segment".
    schedule = schedule_for(_entry("sysInfoType1", 14, "rep32", 2))
    assert schedule.sib_pos == 4
    assert schedule.positions == (4,)


def test_sib_off_enumeration_label_is_the_value_in_frames():
    schedule = schedule_for(
        _entry("sysInfoType5", 1, "rep64", 3, seg_count=3, offsets=["so6", "so8"])
    )
    assert schedule.sib_off == (6, 8)
    assert schedule.positions == (6, 12, 20)


def test_the_scheduling_tag_maps_to_the_segmentation_header_sib_type():
    assert schedule_for(_entry("sysInfoType1", 1, "rep8", 0)).sib_type == (
        "systemInformationBlockType1"
    )
    assert schedule_for(_entry("sysInfoType3", 1, "rep8", 1)).sib_type == (
        "systemInformationBlockType3"
    )


def test_a_sib_this_module_has_no_mapping_for_reports_none_rather_than_guessing():
    # sysInfoType15-2 carries an occurrence identity rather than a plain
    # value tag and is outside anything M13 reads; it must come back None,
    # not be guessed at from the tag's spelling.
    assert schedule_for(
        _entry("sysInfoType15-2", {"sibOccurIdentity": 1, "sibOccurValueTag": 1},
               "rep256", 10)
    ).sib_type is None


def test_seg_count_defaults_to_one_when_the_decoder_omitted_it():
    entry = {
        "sibSb-Type": ("sysInfoType3", 2),
        "scheduling": {"scheduling": {"sib-Pos": ("rep16", 1)}},
    }
    assert schedule_for(entry).seg_count == 1


# ---------------------------------------------------------------------------
# §8.1.1.1.5's recurrence and §10.3.8.16's defaults
# ---------------------------------------------------------------------------


def test_consecutive_segments_default_to_offset_two():
    assert segment_positions(2, 3, ()) == (2, 4, 6)


def test_the_default_offset_steps_over_a_mib_position():
    # §10.3.8.16: "SIB_OFF=4 in between segments which are scheduled to be
    # transmitted at SFNprime = 8*n-2 and 8*n+2". The MIB owns SFN mod 8 = 0.
    assert segment_positions(6, 3, ()) == (6, 10, 12)
    assert DEFAULT_SIB_OFF_ACROSS_MIB == 4
    assert DEFAULT_SIB_OFF == 2


def test_no_default_position_ever_collides_with_the_mib():
    for start in (2, 4, 6):
        for count in range(1, 9):
            positions = segment_positions(start, count, ())
            assert all(p % MIB_SIB_REP != MIB_SIB_POS for p in positions)


def test_an_explicit_offset_list_overrides_the_default_even_across_the_mib():
    # The default only applies where no list was signalled; a signalled list
    # is what UTRAN said and is not second-guessed.
    assert segment_positions(6, 2, (2,)) == (6, 8)


def test_a_partial_offset_list_is_completed_with_defaults():
    assert segment_positions(2, 4, (6,)) == (2, 8, 10, 12)


def test_an_over_long_offset_list_is_refused_rather_than_truncated():
    with pytest.raises(ValueError, match="at most"):
        segment_positions(2, 2, (2, 2, 2))


def test_seg_count_below_one_is_refused():
    with pytest.raises(ValueError, match="SEG_COUNT"):
        segment_positions(2, 0, ())


def test_a_position_at_or_beyond_sib_rep_is_refused():
    # §8.1.1.1.5: "the value of SIB_POS(i) [...] must be less than SIB_REP
    # for all segments".
    with pytest.raises(ValueError, match="not all below SIB_REP"):
        schedule_for(_entry("sysInfoType5", 1, "rep8", 3, seg_count=2))


# ---------------------------------------------------------------------------
# SFN positions
# ---------------------------------------------------------------------------


def test_segment_sfns_satisfy_the_spec_relation():
    schedule = schedule_for(
        _entry("sysInfoType5", 1, "rep32", 3, seg_count=3)
    )
    for cycle in range(5):
        for position, sfn in zip(schedule.positions, schedule.segment_sfns(cycle)):
            assert sfn % schedule.sib_rep == position  # SFN mod SIB_REP = SIB_POS(i)
            assert schedule.cycle_of(sfn) == cycle


def test_every_scheduled_position_is_an_even_frame():
    # SIB_POS is "Integer (0..Rep-2 by step of 2)" and every offset is even,
    # so a segment always starts on the first frame of a 20 ms TTI. Stage E's
    # collector relies on that to look segments up by TTI.
    schedule = schedule_for(
        _entry("sysInfoType5", 1, "rep64", 7, seg_count=4, offsets=["so4"])
    )
    assert all(sfn % 2 == 0 for sfn in schedule.segment_sfns(3))


def test_schedules_from_mib_reads_the_whole_table_in_order():
    mib = {
        "sibSb-ReferenceList": [
            _entry("sysInfoType1", 14, "rep32", 2),
            _entry("sysInfoType3", 2, "rep16", 1),
            _entry("sysInfoType7", None, "rep16", 1),
        ]
    }
    schedules = schedules_from_mib(mib)
    assert [s.scheduling_tag for s in schedules] == [
        "sysInfoType1", "sysInfoType3", "sysInfoType7",
    ]
    assert [s.sib_pos for s in schedules] == [4, 2, 2]
    assert schedules[0].value_tag == 14


def test_the_mib_schedules_itself_at_the_position_table_8_1_1_fixes():
    assert (MIB_SIB_POS, MIB_SIB_REP) == (0, 8)
