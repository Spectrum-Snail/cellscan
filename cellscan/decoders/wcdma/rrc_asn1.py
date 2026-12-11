# SPDX-License-Identifier: AGPL-3.0-or-later
"""WCDMA broadcast-message UPER codec using pycrate's RRC3G definitions."""
from __future__ import annotations

from functools import lru_cache
from threading import Lock
from typing import Any

# Pycrate's module-level PDU objects hold the most recently processed value.
_codec_lock = Lock()


@lru_cache(maxsize=1)
def _pdu_types():
    from pycrate_asn1dir import RRC3G

    return {
        "BCCH-BCH-Message": RRC3G.Class_definitions.BCCH_BCH_Message,
        "MasterInformationBlock": RRC3G.InformationElements.MasterInformationBlock,
        "SysInfoType1": RRC3G.InformationElements.SysInfoType1,
        "SysInfoType3": RRC3G.InformationElements.SysInfoType3,
    }


def _convert(schema, value, *, encoding):
    """Preserve cellscan's left-aligned BIT STRING bytes and None for NULL."""
    kind = schema.TYPE
    if kind == "BIT STRING":
        bits, length = value
        padding = -length % 8
        if encoding:
            return int.from_bytes(bits, "big") >> padding, length
        return (bits << padding).to_bytes((length + 7) // 8, "big"), length
    if kind == "NULL":
        return 0 if encoding else None
    if kind == "SEQUENCE":
        return {key: _convert(schema._cont[key], item, encoding=encoding)
                for key, item in value.items()}
    if kind == "SEQUENCE OF":
        return [_convert(schema._cont, item, encoding=encoding) for item in value]
    if kind == "CHOICE":
        key, item = value
        return key, _convert(schema._cont[key], item, encoding=encoding)
    return value


def _encode(name, value):
    with _codec_lock:
        pdu = _pdu_types()[name]
        return pdu.to_uper(_convert(pdu, value, encoding=True))


def _decode(name, data):
    with _codec_lock:
        pdu = _pdu_types()[name]
        pdu.from_uper(data)
        return _convert(pdu, pdu.get_val(), encoding=False)


# The three PDU type names, as they appear in the ASN.1, mapped to the
# ``SIB-Type`` enumeration value the segmentation envelope tags them with
# (TS 25.331 §11.2). Used by the reassembler to pick a decoder.
PDU_TYPE_BY_SIB_TYPE = {
    "masterInformationBlock": "MasterInformationBlock",
    "systemInformationBlockType1": "SysInfoType1",
    "systemInformationBlockType3": "SysInfoType3",
}


def encode_mib(mib: dict[str, Any]) -> bytes:
    """UPER-encode a ``MasterInformationBlock`` dict to bytes."""
    return _encode("MasterInformationBlock", mib)


def decode_mib(data: bytes) -> dict[str, Any]:
    """UPER-decode bytes to a ``MasterInformationBlock`` dict."""
    return _decode("MasterInformationBlock", data)


def encode_sib1(sib1: dict[str, Any]) -> bytes:
    """UPER-encode a ``SysInfoType1`` dict to bytes."""
    return _encode("SysInfoType1", sib1)


def decode_sib1(data: bytes) -> dict[str, Any]:
    """UPER-decode bytes to a ``SysInfoType1`` dict."""
    return _decode("SysInfoType1", data)


def encode_sib3(sib3: dict[str, Any]) -> bytes:
    """UPER-encode a ``SysInfoType3`` dict to bytes."""
    return _encode("SysInfoType3", sib3)


def decode_sib3(data: bytes) -> dict[str, Any]:
    """UPER-decode bytes to a ``SysInfoType3`` dict."""
    return _decode("SysInfoType3", data)


def decode_sib_payload(sib_type: str, data: bytes) -> dict[str, Any]:
    """Decode reassembled SIB bits, choosing the PDU type from ``sib_type``.

    ``sib_type`` is a ``SIB-Type`` enumeration value (e.g.
    ``"masterInformationBlock"``), as carried on every segmentation header.
    Raises :class:`KeyError` for a SIB type this module does not carry a
    decoder for -- M13's scope is MIB, SIB1 and SIB3 only.
    """
    pdu_type = PDU_TYPE_BY_SIB_TYPE[sib_type]
    return _decode(pdu_type, data)


def encode_bcch_bch_message(message: dict[str, Any]) -> bytes:
    """UPER-encode a ``BCCH-BCH-Message`` (the segmentation envelope)."""
    return _encode("BCCH-BCH-Message", message)


def decode_bcch_bch_message(data: bytes) -> dict[str, Any]:
    """UPER-decode bytes to a ``BCCH-BCH-Message`` dict."""
    return _decode("BCCH-BCH-Message", data)


def plmn_from_mib(mib: dict[str, Any]) -> tuple[str, str] | None:
    """Extract ``(mcc, mnc)`` decimal-digit strings from a decoded MIB.

    Returns ``None`` for the ``ansi-41``-only branch of ``PLMN-Type``, which
    carries no GSM-MAP PLMN identity at all -- per CLAUDE.md rule 8, this
    module reports "not present," never a guess.
    """
    branch, value = mib["plmn-Type"]
    if branch not in ("gsm-MAP", "gsm-MAP-and-ANSI-41"):
        return None
    identity = value["plmn-Identity"]
    mcc = "".join(str(d) for d in identity["mcc"])
    mnc = "".join(str(d) for d in identity["mnc"])
    return mcc, mnc


def cell_identity_from_sib3(sib3: dict[str, Any]) -> int:
    """Extract the 28-bit Cell Identity from a decoded SIB3 as an integer.

    TS 25.331 §10.3.2.2: ``CellIdentity ::= BIT STRING (SIZE (28))``, "the
    first/leftmost bit... contains the most significant bit" -- i.e.
    big-endian, which is how this adapter returns BIT STRING bytes.
    """
    raw_bytes, n_bits = sib3["cellIdentity"]
    if n_bits != 28:
        raise ValueError(f"CellIdentity must be 28 bits, got {n_bits}")
    return int.from_bytes(raw_bytes, "big") >> (len(raw_bytes) * 8 - 28)


def lac_from_sib1(sib1: dict[str, Any]) -> int | None:
    """The Location Area Code from SIB1, or ``None``.

    The LAC is **not** an ASN.1 field: TS 25.331 §10.3.1.9 declares
    ``cn-CommonGSM-MAP-NAS-SysInfo`` an ``OCTET STRING`` whose content is
    "transparent to RRC". Those octets are TS 24.008 §10.5.1.12.1's CN
    common GSM-MAP NAS system information element -- two octets, big-endian,
    the LAC and nothing else -- parsed by
    :mod:`cellscan.decoders.wcdma.nas_system_info`. See
    ``docs/WCDMA_DECODER.md`` §11.3 for the live evidence that corrected
    Stage B's clause reference here.

    Returns ``None`` -- never a guess -- when the octet string is too short
    to be that element.
    """
    from cellscan.decoders.wcdma import nas_system_info

    data = sib1.get("cn-CommonGSM-MAP-NAS-SysInfo")
    if not isinstance(data, (bytes, bytearray)):
        return None
    try:
        return nas_system_info.parse_common_gsm_map_nas_system_info(bytes(data))
    except ValueError:
        return None


def cn_domain_sys_info_from_sib1(sib1: dict[str, Any]) -> dict[str, Any]:
    """The CS and PS domain NAS system information elements, decoded.

    Corroboration rather than identity: TS 24.008 §10.5.1.12.2 and
    §10.5.1.12.3 give both as two octets with narrow plausible ranges, so
    reading them back sane is evidence that SIB1's opaque octet strings are
    being read at the right clause. Domains this module cannot parse are
    omitted rather than reported as empty.
    """
    from cellscan.decoders.wcdma import nas_system_info

    out: dict[str, Any] = {}
    for entry in sib1.get("cn-DomainSysInfoList", ()):
        branch, data = entry.get("cn-Type", (None, None))
        if branch != "gsm-MAP" or not isinstance(data, (bytes, bytearray)):
            continue
        try:
            if entry["cn-DomainIdentity"] == "cs-domain":
                out["cs"] = nas_system_info.parse_cs_domain_gsm_map_nas_system_info(
                    bytes(data)
                )
            elif entry["cn-DomainIdentity"] == "ps-domain":
                out["ps"] = nas_system_info.parse_ps_domain_gsm_map_nas_system_info(
                    bytes(data)
                )
        except ValueError:
            continue
    return out
