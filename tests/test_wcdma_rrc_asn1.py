# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage B: TS 25.331 ASN.1 compile and MIB/SIB1/SIB3 round-trip.

No hardware, no capture, no IQ -- see docs/WCDMA_DECODER.md §8.
"""

from __future__ import annotations

import pytest

from cellscan.decoders.wcdma import nas_system_info, rrc_asn1
from cellscan.decoders.wcdma.sib_reassembler import Segment, extract_segments, reassemble


def _digits(s: str) -> list[int]:
    return [int(c) for c in s]


def _bits(data: bytes, n_bits: int) -> tuple[bytes, int]:
    return data, n_bits


# ---------------------------------------------------------------------------
# Load precompiled definitions on first codec use and reuse them.
# ---------------------------------------------------------------------------


def test_precompiled_pdu_types_are_loaded_once():
    rrc_asn1._pdu_types.cache_clear()
    first = rrc_asn1._pdu_types()
    assert first["BCCH-BCH-Message"] is not None
    assert rrc_asn1._pdu_types() is first


# ---------------------------------------------------------------------------
# MIB round-trip, with a known PLMN reachable by name
# ---------------------------------------------------------------------------


def _sample_mib() -> dict:
    return {
        "mib-ValueTag": 3,
        "plmn-Type": ("gsm-MAP", {"plmn-Identity": {"mcc": _digits("001"), "mnc": _digits("05")}}),
        "sibSb-ReferenceList": [
            {
                "sibSb-Type": ("sysInfoType1", 5),
                "scheduling": {"scheduling": {"segCount": 1, "sib-Pos": ("rep8", 0)}},
            },
            {
                "sibSb-Type": ("sysInfoType3", 2),
                "scheduling": {"scheduling": {"segCount": 1, "sib-Pos": ("rep8", 1)}},
            },
        ],
    }


def test_mib_round_trips_exactly():
    mib = _sample_mib()
    encoded = rrc_asn1.encode_mib(mib)
    decoded = rrc_asn1.decode_mib(encoded)
    assert decoded == mib


def test_mib_plmn_reachable_by_name():
    mib = _sample_mib()
    assert rrc_asn1.plmn_from_mib(mib) == ("001", "05")


def test_mib_scheduling_table_reachable_by_name():
    mib = _sample_mib()
    entry = mib["sibSb-ReferenceList"][1]
    sib_name, cell_value_tag = entry["sibSb-Type"]
    assert sib_name == "sysInfoType3"
    assert cell_value_tag == 2
    assert entry["scheduling"]["scheduling"]["sib-Pos"] == ("rep8", 1)


def test_mib_ansi41_only_plmn_reports_absent_not_a_guess():
    mib = _sample_mib()
    mib["plmn-Type"] = (
        "ansi-41",
        {"p-REV": (b"\x00", 8), "min-P-REV": (b"\x00", 8), "sid": (b"\x00\x00", 15), "nid": (b"\x00\x00", 16)},
    )
    assert rrc_asn1.plmn_from_mib(mib) is None


# ---------------------------------------------------------------------------
# SIB1 round-trip, with a known LAC reachable through the NAS codec
# ---------------------------------------------------------------------------


def _sample_sib1(lac: int = 33025) -> dict:
    # TS 24.008 §10.5.1.12.1/.2/.3: three separate two-octet elements, one
    # per container. Stage B used a single five-octet Location Area
    # Identification in all three, which a live SIB1 showed to be the wrong
    # clause entirely -- see nas_system_info.py's module docstring and
    # docs/WCDMA_DECODER.md §11.3.
    return {
        "cn-CommonGSM-MAP-NAS-SysInfo": nas_system_info.build_common_gsm_map_nas_system_info(lac),
        "cn-DomainSysInfoList": [
            {
                "cn-DomainIdentity": "cs-domain",
                "cn-Type": ("gsm-MAP", b"\x14\x01"),  # T3212 = 20 decihours, ATT = 1
                "cn-DRX-CycleLengthCoeff": 6,
            },
            {
                "cn-DomainIdentity": "ps-domain",
                "cn-Type": ("gsm-MAP", b"\x03\x01"),  # RAC = 3, NMO bit = 1
                "cn-DRX-CycleLengthCoeff": 7,
            },
        ],
    }


def test_sib1_round_trips_exactly():
    sib1 = _sample_sib1()
    encoded = rrc_asn1.encode_sib1(sib1)
    decoded = rrc_asn1.decode_sib1(encoded)
    assert decoded == sib1


def test_sib1_lac_reachable_by_name():
    sib1 = _sample_sib1(lac=33025)
    assert rrc_asn1.lac_from_sib1(sib1) == 33025


def test_sib1_lac_survives_a_round_trip():
    sib1 = rrc_asn1.decode_sib1(rrc_asn1.encode_sib1(_sample_sib1(lac=258)))
    assert rrc_asn1.lac_from_sib1(sib1) == 258


def test_nas_common_system_info_lac_codec_round_trips():
    for lac in (0, 1, 258, 33025, 65535):
        packed = nas_system_info.build_common_gsm_map_nas_system_info(lac)
        assert len(packed) == 2
        assert nas_system_info.parse_common_gsm_map_nas_system_info(packed) == lac


def test_nas_common_system_info_is_big_endian():
    # TS 24.008 §10.5.1.12.1: "Bit 8 in octet 1 is the most significant bit
    # and bit 1 in octet 2 is the least significant bit."
    assert nas_system_info.build_common_gsm_map_nas_system_info(0x2C9E) == b"\x2c\x9e"
    assert nas_system_info.parse_common_gsm_map_nas_system_info(b"\x2c\x9e") == 0x2C9E


def test_nas_common_system_info_rejects_a_short_element():
    with pytest.raises(ValueError):
        nas_system_info.parse_common_gsm_map_nas_system_info(b"\x01")


def test_nas_common_system_info_ignores_additional_octets():
    # §10.5.1.12.1: "The MS shall ignore any additional octets received."
    assert nas_system_info.parse_common_gsm_map_nas_system_info(b"\x2c\x9e\xff") == 0x2C9E


def test_lac_from_sib1_reports_absent_rather_than_guessing():
    sib1 = _sample_sib1()
    sib1["cn-CommonGSM-MAP-NAS-SysInfo"] = b"\x01"
    assert rrc_asn1.lac_from_sib1(sib1) is None


def test_cn_domain_sys_info_decodes_both_domains():
    sib1 = _sample_sib1()
    domains = rrc_asn1.cn_domain_sys_info_from_sib1(sib1)
    assert domains["cs"].t3212_decihours == 20
    assert domains["cs"].attach_detach_allowed is True
    assert domains["ps"].routing_area_code == 3
    assert domains["ps"].network_mode_of_operation == 1
    assert domains["ps"].nmo_i_for_configured_ms is False


# ---------------------------------------------------------------------------
# SIB3 round-trip, with a known Cell Identity reachable by name
# ---------------------------------------------------------------------------


def _sample_sib3(cell_identity: int = 0x0000102) -> dict:
    raw = (cell_identity << 4).to_bytes(4, "big")  # left-justify 28 bits in 4 bytes
    return {
        "sib4indicator": False,
        "cellIdentity": (raw, 28),
        "cellSelectReselectInfo": {
            "cellSelectQualityMeasure": ("cpich-RSCP", None),
            "modeSpecificInfo": ("fdd", {"q-QualMin": -18, "q-RxlevMin": -50}),
            "q-Hyst-l-S": 4,
            "t-Reselection-S": 2,
            "maxAllowedUL-TX-Power": 21,
        },
        "cellAccessRestriction": {
            "cellBarred": ("notBarred", None),
            "cellReservedForOperatorUse": "notReserved",
            "cellReservationExtension": "notReserved",
        },
    }


def test_sib3_round_trips_exactly():
    sib3 = _sample_sib3()
    encoded = rrc_asn1.encode_sib3(sib3)
    decoded = rrc_asn1.decode_sib3(encoded)
    assert decoded == sib3


def test_sib3_cell_identity_reachable_by_name():
    sib3 = _sample_sib3(cell_identity=0x0000102)
    assert rrc_asn1.cell_identity_from_sib3(sib3) == 0x0000102


def test_sib3_cell_identity_rejects_wrong_width():
    sib3 = _sample_sib3()
    sib3["cellIdentity"] = (b"\x01\x02\x03", 24)
    with pytest.raises(ValueError):
        rrc_asn1.cell_identity_from_sib3(sib3)


# ---------------------------------------------------------------------------
# End-to-end: BCCH-BCH-Message envelope carrying a complete MIB
# ---------------------------------------------------------------------------


def test_bcch_bch_message_round_trips_a_complete_mib():
    mib = _sample_mib()
    mib_bits = rrc_asn1.encode_mib(mib)
    n_bits = len(mib_bits) * 8
    message = {
        "message": {
            "sfn-Prime": 17,
            "payload": ("completeSIB-List", [{"sib-Type": "masterInformationBlock", "sib-Data-variable": (mib_bits, n_bits)}]),
        }
    }
    encoded = rrc_asn1.encode_bcch_bch_message(message)
    decoded = rrc_asn1.decode_bcch_bch_message(encoded)
    assert decoded == message

    segments = extract_segments(decoded["message"]["payload"])
    assert len(segments) == 1
    result = reassemble(segments)
    assert result is not None
    sib_type, data = result
    assert sib_type == "masterInformationBlock"
    recovered = rrc_asn1.decode_sib_payload(sib_type, data)
    assert recovered == mib


def test_decode_sib_payload_rejects_unknown_sib_type():
    with pytest.raises(KeyError):
        rrc_asn1.decode_sib_payload("systemInformationBlockType7", b"\x00")
