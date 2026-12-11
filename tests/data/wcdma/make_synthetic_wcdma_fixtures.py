# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate the synthetic WCDMA BCH/SIB fixtures in this directory.

Run from the repository root:  PYTHONPATH=. python tests/data/wcdma/make_synthetic_wcdma_fixtures.py

Writes ``mib_stage_d.json`` and ``identity_stage_e.json`` with the same shape
as the tools' live output, but every payload is produced here by the project's
own ASN.1 encoders (``rrc_asn1``) and BCH transport-block packing, for the
invented network PLMN 001/05, 07, 99, invented location areas and cell identities.
Nothing is edited as text.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cellscan.decoders.wcdma import bch_system_info, nas_system_info, rrc_asn1
from cellscan.model.wcdma_constants import BCH_TRANSPORT_BLOCK_BITS

HERE = Path(__file__).parent

# (carrier label, PLMN (mcc, mnc), LAC, [(psc, cell identity), ...])
NETWORKS = [
    ("carrier_a", ("001", "05"), 0x0101, [(101, 0x0000101), (102, 0x0000102)]),
    ("carrier_b", ("001", "07"), 0x0102, [(103, 0x0000201), (104, 0x0000202)]),
    ("carrier_c", ("001", "99"), 0x0103, [(105, 0x0000301), (106, 0x0000302)]),
]
ROUNDS = ("r1", "r2")


def _digits(s: str) -> list[int]:
    return [int(c) for c in s]


def _mib(mcc: str, mnc: str) -> dict:
    return {
        "mib-ValueTag": 3,
        "plmn-Type": ("gsm-MAP", {"plmn-Identity": {"mcc": _digits(mcc), "mnc": _digits(mnc)}}),
        "sibSb-ReferenceList": [
            {"sibSb-Type": ("sysInfoType1", 5),
             "scheduling": {"scheduling": {"segCount": 1, "sib-Pos": ("rep8", 0)}}},
            {"sibSb-Type": ("sysInfoType3", 2),
             "scheduling": {"scheduling": {"segCount": 1, "sib-Pos": ("rep8", 1)}}},
        ],
    }


def _block_hex(payload: tuple, sfn_prime: int) -> str:
    encoded = rrc_asn1.encode_bcch_bch_message({"message": {"sfn-Prime": sfn_prime, "payload": payload}})
    bits = np.unpackbits(np.frombuffer(encoded, dtype=np.uint8))
    assert bits.size <= BCH_TRANSPORT_BLOCK_BITS
    block = np.zeros(BCH_TRANSPORT_BLOCK_BITS, dtype=np.uint8)
    block[: bits.size] = bits
    return bch_system_info.transport_block_to_bytes(block).hex()


def _mib_passes(mcc: str, mnc: str, first_sfn_prime: int) -> list[dict]:
    mib_bytes = rrc_asn1.encode_mib(_mib(mcc, mnc))
    plmn = f"{mcc}{mnc}"
    passes = []
    for i in range(8):
        sfn_prime = first_sfn_prime + i
        if sfn_prime % 4 == 0:
            payload = ("completeSIB-List",
                       [{"sib-Type": "masterInformationBlock",
                         "sib-Data-variable": (mib_bytes, len(mib_bytes) * 8)}])
            record = {"plmn": plmn, "asn1_error": None, "payload_branch": "completeSIB-List"}
        else:
            payload = ("noSegment", None)
            record = {"plmn": None, "asn1_error": "no masterInformationBlock segment in this payload",
                      "payload_branch": "noSegment"}
        passes.append({"tti_hypothesis": 1, "tti_index": i, "sfn_prime": sfn_prime,
                       "payload_branch": record["payload_branch"], "plmn": record["plmn"],
                       "asn1_error": record["asn1_error"], "transport_block_hex": _block_hex(payload, sfn_prime)})
    return passes


def build_mib_fixture() -> dict:
    captures = []
    for round_no, rnd in enumerate(ROUNDS):
        for label, (mcc, mnc), _lac, cells in NETWORKS:
            sightings = []
            for k, (psc, _ci) in enumerate(cells):
                passes = _mib_passes(mcc, mnc, 400 + 8 * k + 16 * round_no)
                n_mib = sum(1 for p in passes if p["plmn"])
                sightings.append({
                    "psc": psc, "group": psc // 8, "forced": False, "n_attempts": len(passes),
                    "n_crc_pass": len(passes), "n_mib": n_mib, "tti_hypothesis_selected": 1,
                    "plmn_consensus": f"{mcc}{mnc}", "plmns_seen": [f"{mcc}{mnc}"], "passes": passes,
                })
            captures.append({"capture": f"synthetic_{rnd}_{label}", "control": False, "sightings": sightings})
    live_mib = sum(s["n_mib"] for c in captures for s in c["sightings"])
    live_n = sum(len(c["sightings"]) for c in captures)
    for rnd in ROUNDS:
        captures.append({"capture": f"synthetic_{rnd}_noise_control", "control": True,
                         "sightings": [{"psc": 111, "group": 13, "forced": True, "n_attempts": 19,
                                        "n_crc_pass": 0, "n_mib": 0, "tti_hypothesis_selected": None,
                                        "plmn_consensus": None, "plmns_seen": [], "passes": []}]})
    return {
        "generated_by": "tests/data/wcdma/make_synthetic_wcdma_fixtures.py",
        "note": "Synthetic: every transport block is encoded by rrc_asn1 for invented PLMN 001/05, 07, 99.",
        "live_totals_20_frames": {"sightings": live_n, "mib": live_mib},
        "control_totals": {"sightings": 2, "attempts": 38, "crc": 0, "mib": 0},
        "captures": captures,
    }


def _sib1(lac: int, t3212: int) -> dict:
    return {
        "cn-CommonGSM-MAP-NAS-SysInfo": nas_system_info.build_common_gsm_map_nas_system_info(lac),
        "cn-DomainSysInfoList": [
            {"cn-DomainIdentity": "cs-domain", "cn-Type": ("gsm-MAP", bytes([t3212, 1])),
             "cn-DRX-CycleLengthCoeff": 6},
            {"cn-DomainIdentity": "ps-domain", "cn-Type": ("gsm-MAP", b"\x03\x01"),
             "cn-DRX-CycleLengthCoeff": 7},
        ],
    }


def _sib3(cell_identity: int) -> dict:
    raw = (cell_identity << 4).to_bytes(4, "big")
    return {
        "sib4indicator": False,
        "cellIdentity": (raw, 28),
        "cellSelectReselectInfo": {
            "cellSelectQualityMeasure": ("cpich-RSCP", None),
            "modeSpecificInfo": ("fdd", {"q-QualMin": -18, "q-RxlevMin": -50}),
            "q-Hyst-l-S": 4, "t-Reselection-S": 2, "maxAllowedUL-TX-Power": 21,
        },
        "cellAccessRestriction": {
            "cellBarred": ("notBarred", None),
            "cellReservedForOperatorUse": "notReserved",
            "cellReservationExtension": "notReserved",
        },
    }


def build_identity_fixture() -> dict:
    captures = []
    t3212s = {"carrier_a": 10, "carrier_b": 20, "carrier_c": 60}
    for rnd in ROUNDS:
        for label, (mcc, mnc), lac, cells in NETWORKS:
            out_cells = []
            for psc, ci in cells:
                out_cells.append({
                    "psc": psc,
                    "identity": {
                        "complete": True, "notes": [], "plmn": f"{mcc}{mnc}", "lac": lac, "cell_identity": ci,
                        "cn_domain": {"cs": {"t3212_decihours": t3212s[label]}},
                    },
                    "sib1_payloads_distinct": [rrc_asn1.encode_sib1(_sib1(lac, t3212s[label])).hex()],
                    "sib3_payloads_distinct": [rrc_asn1.encode_sib3(_sib3(ci)).hex()],
                    "sfn": {"n_agree": 12, "n_disagree": 0},
                })
            captures.append({"capture": f"synthetic_{rnd}_{label}", "control": False, "cells": out_cells})
    captures.append({"capture": "synthetic_r1_noise_control", "control": True,
                     "cells": [{"psc": 111, "identity": None, "sib1_payloads_distinct": [],
                                "sib3_payloads_distinct": []}]})
    return {
        "produced_by": "tests/data/wcdma/make_synthetic_wcdma_fixtures.py",
        "note": "Synthetic: every payload is encoded by rrc_asn1 for invented PLMN 001/05, 07, 99.",
        "captures": captures,
    }


if __name__ == "__main__":
    (HERE / "mib_stage_d.json").write_text(json.dumps(build_mib_fixture(), indent=1) + "\n")
    (HERE / "identity_stage_e.json").write_text(json.dumps(build_identity_fixture(), indent=1) + "\n")
