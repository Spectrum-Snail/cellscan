# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/nr/sib1.py — M11 Stage E.

No hardware: every input is a committed fixture under tests/data/nr/, and
every JSON fixture is verbatim `tools/nr_sib1_asn1` output. Provenance is in
tests/data/nr/README_sib1_fixtures.md.

The expected values below are **srsRAN's**, not this project's:
MCC 001 MNC 01, TAC 100 and cellIdentity 0x001234501 are the test-network identity
baked into srsRAN's own `ue_dl_nr_pci500_rb52_si_coreset0_idx6` reference
vector. They are spelled as named constants here rather than read out of the
same fixture the parser is being tested against — the discipline
`tests/test_nr_parsers.py::STAGE_B_PCI` established in Stage D.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from cellscan.decoders.nr.sib1 import (
    NrPlmnIdentityInfo,
    Sib1Identity,
    parse_sib1_json,
)
from cellscan.model.cell_report import Plmn
from cellscan.model.nr_constants import (
    NR_CELL_IDENTITY_BITS,
    NR_CELL_IDENTITY_HEX_DIGITS,
    NR_GNB_ID_MAX_BITS,
    NR_GNB_ID_MIN_BITS,
    NR_TRACKING_AREA_CODE_BITS,
    NR_TRACKING_AREA_CODE_MAX,
)

_DATA = Path(__file__).parent / "data" / "nr"

# srsRAN's reference-vector cell, from lib/src/phy/ue/test/CMakeLists.txt:70's
# asserted test and srsRAN's default test PLMN.
REF_MCC = "001"
REF_MNC = "01"  # with REF_MCC 001: the 3GPP test network
REF_TAC = 100
REF_NCI = 0x001234501
REF_NCI_HEX = "0x001234501"


def _fixture(name: str) -> str:
    return (_DATA / name).read_text()


# --------------------------------------------------------------------------
# The positive control: real SIB1 bytes with an answer nobody here chose
# --------------------------------------------------------------------------


def test_reference_vector_yields_the_full_identity_set():
    result = parse_sib1_json(_fixture("sib1_srsran_refvector_pci500.json"))

    assert result is not None
    assert result.plmn == Plmn(mcc=REF_MCC, mnc=REF_MNC)
    assert result.tac == REF_TAC
    assert result.cell_id_hex == REF_NCI_HEX
    assert result.warnings == ()

    assert len(result.entries) == 1
    entry = result.entries[0]
    assert entry.cell_identity == REF_NCI
    assert len(entry.cell_identity_bits) == NR_CELL_IDENTITY_BITS
    assert entry.cell_reserved_for_operator_use is False


def test_cell_id_hex_is_nine_digits_for_thirty_six_bits():
    """docs/PLUGIN_CONTRACT.md §3: the NR row is a 36-bit NCI as hex.

    LTE renders 28 bits as seven digits; NR must render 36 as nine, zero
    padded, or a low-numbered cell identity would be indistinguishable from an
    LTE one by width alone.
    """
    result = parse_sib1_json(_fixture("sib1_srsran_refvector_pci500.json"))
    assert result is not None
    assert result.cell_id_hex is not None
    digits = result.cell_id_hex.removeprefix("0x")
    assert len(digits) == NR_CELL_IDENTITY_HEX_DIGITS == 9
    assert int(digits, 16) == REF_NCI


def test_the_bit_string_and_the_integer_agree():
    """The tool hands over bits, not a ready-made integer, so this can be checked."""
    result = parse_sib1_json(_fixture("sib1_srsran_refvector_pci500.json"))
    assert result is not None
    entry = result.entries[0]
    assert int(entry.cell_identity_bits, 2) == entry.cell_identity


# --------------------------------------------------------------------------
# Trap 2: a misaligned UPER decode that succeeds and is wrong
# --------------------------------------------------------------------------


def test_the_misaligned_decoy_yields_no_plmn():
    """UPER has no framing: the wrong byte offset decodes cleanly into a cell.

    tests/data/nr/README_sib1_fixtures.md — three bytes dropped from the
    reference vector still unpack, into a SIB1 with a plausible NR cell
    identity and MNC 80. The one thing wrong with it is that its PLMN carries
    no MCC, which TS 38.331 allows only for an entry inheriting one from a
    predecessor it does not have.
    """
    result = parse_sib1_json(_fixture("sib1_misaligned_offset3_decoy.json"))

    assert result is not None
    # It *is* structurally a SIB1 and it does carry a cell identity...
    assert result.cell_id_hex == "0x003200091"
    # ...but no operator is reported from it, and the reason is recorded.
    assert result.plmn is None
    assert result.entries[0].plmns == ()
    assert any("no mcc" in w for w in result.warnings)


def test_the_decoy_has_no_tac_and_that_is_none_not_zero():
    """CLAUDE.md rule 8: an absent OPTIONAL field is null, never a default."""
    result = parse_sib1_json(_fixture("sib1_misaligned_offset3_decoy.json"))
    assert result is not None
    assert result.tac is None


def test_the_decoy_warns_rather_than_failing_silently():
    result = parse_sib1_json(_fixture("sib1_misaligned_offset3_decoy.json"))
    assert result is not None
    assert result.warnings != ()


def test_warnings_reach_the_log(caplog):
    with caplog.at_level(logging.WARNING, logger="cellscan.decoders.nr.sib1"):
        parse_sib1_json(_fixture("sib1_misaligned_offset3_decoy.json"))
    assert any("mcc" in record.message.lower() for record in caplog.records)


# --------------------------------------------------------------------------
# Trap 1: things that are not a SIB1
# --------------------------------------------------------------------------


def test_message_class_extension_is_not_a_sib1():
    assert parse_sib1_json(_fixture("sib1_not_sib1_message_class_extension.json")) is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json at all",
        "{}",
        '{"message": "systemInformation"}',
        '{"message": "messageClassExtension"}',
        "[]",
        "null",
        "12",
    ],
    ids=[
        "empty", "garbage", "empty-object", "system-information",
        "message-class-extension", "empty-list", "json-null", "json-number",
    ],
)
def test_non_sib1_inputs_return_none_rather_than_an_empty_record(text):
    """None and an empty record are different claims.

    None means nothing was learned about a cell. An empty record would mean a
    cell was seen that broadcast no identity, which is a statement this parser
    must not make by accident.
    """
    assert parse_sib1_json(text) is None


def test_a_sib1_with_no_identity_list_is_an_empty_record_not_none():
    """The complement of the test above: this *is* a SIB1, it just carries none."""
    result = parse_sib1_json('{"message": "systemInformationBlockType1"}')
    assert result is not None
    assert result.entries == ()
    assert result.plmn is None
    assert result.tac is None
    assert result.cell_id_hex is None
    assert result.warnings != ()


# --------------------------------------------------------------------------
# Trap 3: field widths, and the LTE identity that must not be accepted
# --------------------------------------------------------------------------


def _synthetic(cell_id_bits: str, tac_bits: str | None = None) -> str:
    entry: dict = {
        "plmn-IdentityList": [{"mcc": [0, 0, 1], "mnc": [0, 1]}],
        "cellIdentity": cell_id_bits,
        "cellReservedForOperatorUse": "notReserved",
    }
    if tac_bits is not None:
        entry["trackingAreaCode"] = tac_bits
    return json.dumps(
        {"message": "systemInformationBlockType1", "plmn-IdentityInfoList": [entry]}
    )


def test_a_twenty_eight_bit_cell_identity_is_rejected():
    """An LTE cellIdentity that reached the NR parser.

    Zero-extending it to 36 bits would produce a valid-looking NR identity for
    a cell that never broadcast one — and the two RATs' identities would then
    collide in the store's strong key.
    """
    result = parse_sib1_json(_synthetic("0" * 27 + "1"))
    assert result is not None
    assert result.entries == ()
    assert any("36" in w for w in result.warnings)


@pytest.mark.parametrize("bits", [35, 37, 0])
def test_any_wrong_cell_identity_width_is_rejected(bits):
    result = parse_sib1_json(_synthetic("1" * bits))
    assert result is not None
    assert result.entries == ()


def test_a_wrong_width_tac_is_dropped_but_the_cell_survives():
    """A bad TAC is not a reason to lose the cell identity.

    Rule 8 in both directions at once, the same balance Stage D struck for a
    crc=OK detection whose MIB failed to unpack (§5.8).
    """
    result = parse_sib1_json(_synthetic("0" * 35 + "1", tac_bits="0" * 16))
    assert result is not None
    assert len(result.entries) == 1
    assert result.tac is None
    assert result.cell_id_hex == "0x000000001"
    assert any("24" in w for w in result.warnings)


def test_a_full_width_nr_tac_survives():
    """NR's TAC is 24 bits, so a value above LTE's 65535 is legal and must pass."""
    result = parse_sib1_json(_synthetic("0" * 36, tac_bits="1" * NR_TRACKING_AREA_CODE_BITS))
    assert result is not None
    assert result.tac == NR_TRACKING_AREA_CODE_MAX
    assert result.tac > 0xFFFF


def test_a_non_binary_bit_string_is_rejected():
    result = parse_sib1_json(_synthetic("x" * 36))
    assert result is not None
    assert result.entries == ()


# --------------------------------------------------------------------------
# PLMN digit handling
# --------------------------------------------------------------------------


def test_mnc_leading_zero_is_preserved():
    """docs/PLUGIN_CONTRACT.md §2 rule 4: MNC "01" and MNC "1" are different networks (here under MCC 001)."""
    result = parse_sib1_json(_synthetic("0" * 36))
    assert result is not None
    assert result.plmn == Plmn(mcc="001", mnc="01")
    assert result.plmn.mnc == "01"


def test_a_three_digit_mnc_is_accepted():
    text = json.dumps(
        {
            "message": "systemInformationBlockType1",
            "plmn-IdentityInfoList": [
                {
                    "plmn-IdentityList": [{"mcc": [3, 1, 0], "mnc": [2, 6, 0]}],
                    "cellIdentity": "0" * 36,
                    "cellReservedForOperatorUse": "notReserved",
                }
            ],
        }
    )
    result = parse_sib1_json(text)
    assert result is not None
    assert result.plmn == Plmn(mcc="310", mnc="260")


@pytest.mark.parametrize("mnc", [[1], [1, 2, 3, 4]], ids=["one-digit", "four-digit"])
def test_an_illegal_mnc_width_is_dropped(mnc):
    text = json.dumps(
        {
            "message": "systemInformationBlockType1",
            "plmn-IdentityInfoList": [
                {
                    "plmn-IdentityList": [{"mcc": [0, 0, 1], "mnc": mnc}],
                    "cellIdentity": "0" * 36,
                    "cellReservedForOperatorUse": "notReserved",
                }
            ],
        }
    )
    result = parse_sib1_json(text)
    assert result is not None
    assert result.plmn is None
    assert result.warnings != ()


# --------------------------------------------------------------------------
# RAN sharing: the list really is a list, at both levels
# --------------------------------------------------------------------------


def test_a_shared_ran_keeps_every_plmn_and_every_identity_entry():
    """Two PLMN-IdentityInfo entries, the first sharing one cell across two PLMNs.

    `plmn`, `tac` and `cell_id_hex` report the first entry — what a UE would
    camp on — while `entries` keeps the whole broadcast, so nothing is lost
    for a caller that wants it.
    """
    text = json.dumps(
        {
            "message": "systemInformationBlockType1",
            "plmn-IdentityInfoList": [
                {
                    "plmn-IdentityList": [
                        {"mcc": [0, 0, 1], "mnc": [0, 1]},
                        {"mcc": [0, 0, 1], "mnc": [0, 2]},
                    ],
                    "trackingAreaCode": "0" * 23 + "1",
                    "cellIdentity": "0" * 35 + "1",
                    "cellReservedForOperatorUse": "notReserved",
                },
                {
                    "plmn-IdentityList": [{"mcc": [0, 0, 1], "mnc": [0, 3]}],
                    "trackingAreaCode": "0" * 22 + "10",
                    "cellIdentity": "0" * 34 + "10",
                    "cellReservedForOperatorUse": "reserved",
                },
            ],
        }
    )
    result = parse_sib1_json(text)
    assert result is not None
    assert len(result.entries) == 2
    assert result.entries[0].plmns == (Plmn("001", "01"), Plmn("001", "02"))
    assert result.entries[1].plmns == (Plmn("001", "03"),)
    assert result.entries[1].cell_reserved_for_operator_use is True
    # The reported triple is the first entry's, not a merge across entries.
    assert result.plmn == Plmn("001", "01")
    assert result.tac == 1
    assert result.cell_id_hex == "0x000000001"


# --------------------------------------------------------------------------
# The constants, and the split that is deliberately not performed
# --------------------------------------------------------------------------


def test_nr_cell_identity_is_wider_than_ltes():
    from cellscan.model.lte_constants import CELL_IDENTITY_BITS as LTE_BITS

    assert NR_CELL_IDENTITY_BITS == 36
    assert NR_CELL_IDENTITY_BITS > LTE_BITS


def test_the_gnb_id_length_range_is_recorded_but_never_applied():
    """TS 23.003 §19.6 allows 22..32 bits, and SIB1 never says which.

    Eleven possible splits and no way to choose is exactly why
    `cellscan/store.py::_split_cell_id()` returns (None, None) for NR.
    """
    assert (NR_GNB_ID_MIN_BITS, NR_GNB_ID_MAX_BITS) == (22, 32)
    assert NR_GNB_ID_MAX_BITS - NR_GNB_ID_MIN_BITS + 1 == 11
    assert NR_GNB_ID_MAX_BITS < NR_CELL_IDENTITY_BITS


def test_nr_tac_is_wider_than_ltes():
    assert NR_TRACKING_AREA_CODE_BITS == 24
    assert NR_TRACKING_AREA_CODE_MAX == 0xFFFFFF
    assert NR_TRACKING_AREA_CODE_MAX > 0xFFFF  # LTE's 16-bit ceiling
