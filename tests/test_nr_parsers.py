# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/nr/parsers.py.

No hardware: every input is a committed fixture under tests/data/nr/, and
the synthetic `ssb_file_test` transcripts are documented in
tests/data/nr/README_ssb_file_test_fixtures.md.

The three cases docs/M11_NR5G_PLAN.md Stage D asks for:
  - a successful decode          -- ssb_file_test_mib_decode_{a,b}.log
  - a no-cell-found case         -- ssb_file_test_crc_ko_no_cell.log
                                    and ssb_file_test_crc_ko_after_measure.log
  - a cell-found-but-no-MIB case -- ssb_file_test_synthetic_no_mib.log
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from cellscan.decoders.nr.parsers import (
    ParsedNrMib,
    first_decoded,
    parse_measurement,
    parse_mib,
    parse_search,
    parse_ssb_file_test,
    type0_pdcch_fields,
    type0_pdcch_status,
)

_DATA = Path(__file__).parent / "data" / "nr"

# Invented PCI written into the positive transcripts.
SYNTHETIC_PCI = 201


def _fixture(name: str) -> str:
    return (_DATA / name).read_text()


# --------------------------------------------------------------------------
# A successful decode
# --------------------------------------------------------------------------


def test_parses_a_successful_decode_end_to_end():
    run = parse_ssb_file_test(_fixture("ssb_file_test_mib_decode_a.log"))

    assert run.decoded
    assert run.search is not None and run.search.crc_ok
    assert run.search.pci == SYNTHETIC_PCI
    assert run.search.t_offset == 15360
    assert run.search.payload_hex == "33 f4 ac"
    assert run.search.sfn_lsb == 4
    assert run.search.k_ssb_msb == 1
    assert run.search.hrf is False

    mib = run.mib
    assert mib is not None
    assert mib.sfn == 404
    assert mib.subcarrier_spacing_common_khz == 30
    assert mib.dmrs_type_a_position == 2
    assert mib.cell_barred is False
    assert mib.intra_freq_reselection_allowed is True
    assert mib.spare == 0


def test_same_pci_is_decoded_from_two_transcripts():
    """The two synthetic transcripts model separate decodes of the same cell."""
    runs = [
        parse_ssb_file_test(_fixture(name))
        for name in (
            "ssb_file_test_mib_decode_a.log",
            "ssb_file_test_mib_decode_b.log",
        )
    ]
    assert all(run.decoded for run in runs)
    assert {run.search.pci for run in runs} == {SYNTHETIC_PCI}


def test_static_mib_fields_are_identical_across_captures_but_sfn_moves():
    """The synthetic MIBs vary only their system frame number."""
    r1 = parse_ssb_file_test(_fixture("ssb_file_test_mib_decode_a.log")).mib
    r2 = parse_ssb_file_test(_fixture("ssb_file_test_mib_decode_b.log")).mib
    r4 = parse_ssb_file_test(_fixture("ssb_file_test_mib_decode_c.log")).mib
    assert r1 is not None and r2 is not None and r4 is not None

    static = lambda m: (  # noqa: E731
        m.subcarrier_spacing_common_khz,
        m.ssb_subcarrier_offset,
        m.k_ssb,
        m.dmrs_type_a_position,
        m.pdcch_config_sib1,
        m.cell_barred,
        m.intra_freq_reselection_allowed,
    )
    assert static(r1) == static(r2) == static(r4)
    assert len({r1.sfn, r2.sfn, r4.sfn}) == 3


def test_ssb_subcarrier_offset_and_k_ssb_are_kept_apart():
    """srsRAN prints the assembled 5-bit FR1 k_SSB under the name
    `ssb_offset`; the TS 38.331 IE of that name is only its 4 LSBs. Reporting
    31 as `ssb-SubcarrierOffset` would be wrong by a whole bit."""
    mib = parse_ssb_file_test(_fixture("ssb_file_test_mib_decode_a.log")).mib
    assert mib is not None
    assert mib.k_ssb == 31
    assert mib.ssb_subcarrier_offset == 15
    # And it is exactly the search line's k_ssb_msb that makes up the difference.
    search = parse_search(_fixture("ssb_file_test_mib_decode_a.log"))
    assert search is not None
    assert mib.k_ssb == (search.k_ssb_msb << 4) | mib.ssb_subcarrier_offset


def test_pdcch_config_sib1_is_assembled_from_both_halves_but_k_ssb_31_means_no_sib1():
    """Corrected 2026-10-11 (D82). coreset0=9, ss0=5 -> 0x95 is assembled
    correctly, but k_SSB=31 means no SS/PBCH block with a Type0-PDCCH CSS set
    exists in GSCN range [N_ref - 9, N_ref + 5], so no SIB1 on this SSB. The
    old assertion (sib1_present True because the field is non-zero) was wrong."""
    mib = parse_ssb_file_test(_fixture("ssb_file_test_mib_decode_a.log")).mib
    assert mib is not None
    assert mib.coreset_zero_index == 9
    assert mib.search_space_zero_index == 5
    assert mib.pdcch_config_sib1 == 0x95 == 149
    assert mib.k_ssb == 31
    assert mib.sib1_present is False
    assert mib.type0_pdcch == "none_in_gscn_range"
    fields = type0_pdcch_fields(mib.k_ssb, mib.coreset_zero_index, mib.search_space_zero_index)
    assert fields == {
        "type0_pdcch": "none_in_gscn_range",
        "type0_pdcch_gscn_n_start": 9,
        "type0_pdcch_gscn_n_end": 5,
    }


@pytest.mark.parametrize(
    "k_ssb, present, status",
    [
        (0, True, "present"),
        (23, True, "present"),
        (24, False, "other_ssb_offset"),
        (29, False, "other_ssb_offset"),
        (30, False, "reserved"),
        (31, False, "none_in_gscn_range"),
    ],
)
def test_sib1_present_is_decided_by_k_ssb_not_pdcch_config_sib1(k_ssb, present, status):
    """FR1 rule: Type0-PDCCH CSS set exists iff k_SSB <= 23, whatever
    pdcch-ConfigSIB1 holds (including 0 and non-zero)."""
    for coreset0, ss0 in ((0, 0), (11, 4)):
        mib = ParsedNrMib(
            sfn=0, ssb_idx=0, hrf=False, subcarrier_spacing_common_khz=30,
            ssb_subcarrier_offset=k_ssb & 15, k_ssb=k_ssb, dmrs_type_a_position=2,
            coreset_zero_index=coreset0, search_space_zero_index=ss0,
            pdcch_config_sib1=(coreset0 << 4) | ss0,
            cell_barred=False, intra_freq_reselection_allowed=True, spare=0,
        )
        assert mib.sib1_present is present
        assert mib.type0_pdcch == status
        assert ("type0_pdcch_gscn_n_start" in type0_pdcch_fields(k_ssb, coreset0, ss0)) is (k_ssb == 31)


def test_type0_pdcch_status_rejects_out_of_range_k_ssb():
    with pytest.raises(ValueError):
        type0_pdcch_status(32)


# --------------------------------------------------------------------------
# No cell found
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name",
    [
        "ssb_file_test_crc_ko_no_cell.log",
        "ssb_file_test_crc_ko_after_measure.log",
        "ssb_file_test_crc_ko_whole_file.log",
    ],
)
def test_crc_ko_is_never_reported_as_a_cell(fixture_name):
    run = parse_ssb_file_test(_fixture(fixture_name))
    assert run.search is not None
    assert run.search.crc_ok is False
    assert run.decoded is False
    # The trap: ssb_file_test prints a PBCH-MIB line anyway, describing a
    # zeroed struct. It must not survive the gate.
    assert run.mib is None
    assert parse_mib(_fixture(fixture_name)) is not None


def test_the_measure_line_pci_is_never_mistaken_for_an_identity():
    """The synthetic negative control names a PCI in measurement only."""
    text = _fixture("ssb_file_test_crc_ko_no_cell.log")
    measurement = parse_measurement(text)
    assert measurement is not None
    assert measurement.argmax_pci == 203
    assert measurement.snr_db == -25.0

    run = parse_ssb_file_test(text)
    assert run.decoded is False
    assert run.search is not None and run.search.pci == 0
    # And the field is not called `pci`, so no caller can reach for it blind.
    assert not hasattr(measurement, "pci")


def test_measurement_diagnostics_are_parsed_from_a_decoding_run():
    measurement = parse_measurement(_fixture("ssb_file_test_mib_decode_a.log"))
    assert measurement is not None
    assert measurement.argmax_pci == SYNTHETIC_PCI
    assert measurement.rsrp_dbfs == -68.0
    assert measurement.epre_dbfs == -64.0
    assert measurement.n0_dbfs == -66.0
    assert measurement.snr_db == -2.0
    assert measurement.cfo_hz == 80.0
    assert measurement.cfo_max_hz == 13900.0
    assert measurement.delay_us == 1000.0


# --------------------------------------------------------------------------
# Cell found, no MIB
# --------------------------------------------------------------------------


def test_cell_found_but_no_mib_keeps_the_cell_and_nulls_the_mib(caplog):
    """CLAUDE.md rule 8. crc=OK is a cell; the absent PBCH-MIB line must come
    back as null, loudly, and must not take the cell down with it."""
    with caplog.at_level(logging.WARNING, logger="cellscan.decoders.nr.parsers"):
        run = parse_ssb_file_test(_fixture("ssb_file_test_synthetic_no_mib.log"))

    assert run.search is not None
    assert run.search.crc_ok is True
    assert run.search.pci == SYNTHETIC_PCI
    assert run.mib is None
    assert run.decoded is False
    assert "not a" in caplog.text and "MIB" in caplog.text


def test_a_mib_line_with_no_search_line_is_discarded(caplog):
    """There is no CRC to check it against, so it is not evidence."""
    mib_only = (
        "[INFO]: PBCH-MIB: sfn=404 ssb_idx=0 hrf=n scs=30 ssb_offset=31 "
        "dmrs_typeA_pos=pos2 coreset0=9 ss0=5 barred=n "
        "intra_freq_reselection=y spare=0\n"
    )
    with caplog.at_level(logging.WARNING, logger="cellscan.decoders.nr.parsers"):
        run = parse_ssb_file_test(mib_only)
    assert run.search is None
    assert run.mib is None
    assert "discarding" in caplog.text


# --------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------


def test_empty_output_is_a_result_not_an_exception():
    """`-v` omitted, or a run that printed nothing. D6: still a record."""
    run = parse_ssb_file_test("")
    assert run.measurement is None and run.search is None and run.mib is None
    assert run.decoded is False


def test_first_decoded_picks_the_first_crc_ok_window():
    runs = [
        parse_ssb_file_test(_fixture("ssb_file_test_crc_ko_after_measure.log")),
        parse_ssb_file_test(_fixture("ssb_file_test_mib_decode_c.log")),
    ]
    winner = first_decoded(runs)
    assert winner is not None
    assert winner.search is not None and winner.search.pci == SYNTHETIC_PCI
    assert winner.mib is not None and winner.mib.sfn == 516

    assert first_decoded(runs[:1]) is None
    assert first_decoded([]) is None


def test_the_stage_c_curated_log_still_parses():
    """tests/data/nr/ssb_file_test_annotated_session.log carries `#` and `$` annotation
    lines around the INFO lines. The parser finds the first synthetic run,
    whose expected PCI is 500."""
    run = parse_ssb_file_test(_fixture("ssb_file_test_annotated_session.log"))
    assert run.decoded
    assert run.search is not None and run.search.pci == 500
    assert run.mib is not None
    assert run.mib.subcarrier_spacing_common_khz == 15
    # The first synthetic cell is barred with k_SSB 31, coreset0 0, ss0 0
    # (ssb_offset=31). Under
    # the k_SSB rule that is "no Type0-PDCCH CSS set in GSCN range
    # [N_ref - 0, N_ref + 0]", so sib1_present is False -- right answer, new
    # reason (the old reason was the all-zero pdcch-ConfigSIB1). Note the
    # crc=KO zeroed struct in this log has ssb_offset=0 (k_SSB 0), which the
    # k_SSB rule would call "present": it is never reported, because the parser
    # gates the MIB behind crc=OK.
    assert run.mib.cell_barred is True
    assert run.mib.k_ssb == 31
    assert run.mib.pdcch_config_sib1 == 0
    assert run.mib.sib1_present is False
    assert run.mib.type0_pdcch == "none_in_gscn_range"


def test_table_13_4_and_13_4a_lookup():
    from cellscan.model.nr_constants import coreset0_30_30

    row = coreset0_30_30(11)
    assert (row.multiplexing_pattern, row.n_rb, row.n_symb, row.offset_rb) == (1, 48, 1, 14)
    assert coreset0_30_30(5).n_symb == 3
    assert coreset0_30_30(7, shared_spectrum=True).offset_rb == 3
    assert coreset0_30_30(8, shared_spectrum=True) is None
    with pytest.raises(ValueError):
        coreset0_30_30(16)
