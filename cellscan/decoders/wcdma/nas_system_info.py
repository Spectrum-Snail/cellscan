# SPDX-License-Identifier: AGPL-3.0-or-later
"""LAC codec for SIB1's opaque NAS system information (M13 Stages B and E).

TS 25.331 §10.3.1.9 "NAS system information (GSM-MAP)" is explicit that its
content is "transparent to RRC" -- the RRC ASN.1 (``NAS-SystemInformationGSM-
MAP ::= OCTET STRING (SIZE (1..8))`` in TS 25.331)
carries these octets opaquely, so **the LAC is not reachable as a named ASN.1
field**. It is reachable by name through this module instead.

**Stage E corrected this module's clause reference, on live evidence.**
Stage B implemented the octet string as TS 24.008 §10.5.1.3 "Location Area
Identification" -- 3 octets of BCD MCC/MNC followed by 2 octets of LAC -- and
flagged a TODO(spec) about whether a leading IEI octet was included
(``docs/WCDMA_DECODER.md`` §8.4). Neither reading of that clause was right,
because §10.5.1.3 was the wrong clause. The governing one is **TS 24.008
§10.5.1.12.1 "CN Common GSM-MAP NAS system information"**:

    The content of the CN common GSM-MAP NAS system information element is
    coded as shown in figure 10.5.1.12.1 [...] **The length of this element
    content is two octets.** The MS shall ignore any additional octets
    received.

    LAC, Location Area Code (2 octet field). This field is the binary
    representation of the Location Area Code [...] Bit 8 in octet 1 is the
    most significant bit and bit 1 in octet 2 is the least significant bit.

That is the whole element: **two octets, the LAC, big-endian, and no PLMN
identity at all.** §10.5.1.3's five-octet Location Area Identification is a
different IE used by NAS messages on a dedicated channel, not by this
broadcast container. The sibling clauses confirm the reading rather than
leaving it resting on one figure: §10.5.1.12.2 gives the CS domain's own
element as two octets of T3212 and ATT, and §10.5.1.12.3 gives the PS
domain's as two octets of RAC and NMO -- and a live SIB1 carries all three,
at those lengths, with plausible values (docs/WCDMA_DECODER.md §11.3).

The PLMN identity that Stage B expected to find beside the LAC is not
missing from the cell, only from this element: it is in the MIB, where
Stage D read it (``rrc_asn1.plmn_from_mib``).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CS_DOMAIN_SYS_INFO_OCTETS",
    "COMMON_SYS_INFO_OCTETS",
    "CsDomainSysInfo",
    "PS_DOMAIN_SYS_INFO_OCTETS",
    "PsDomainSysInfo",
    "build_common_gsm_map_nas_system_info",
    "parse_common_gsm_map_nas_system_info",
    "parse_cs_domain_gsm_map_nas_system_info",
    "parse_ps_domain_gsm_map_nas_system_info",
]

COMMON_SYS_INFO_OCTETS = 2
"""TS 24.008 §10.5.1.12.1: "The length of this element content is two octets"."""

CS_DOMAIN_SYS_INFO_OCTETS = 2
"""TS 24.008 §10.5.1.12.2, same sentence for the CS domain element."""

PS_DOMAIN_SYS_INFO_OCTETS = 2
"""TS 24.008 §10.5.1.12.3, same sentence for the PS domain element."""


def build_common_gsm_map_nas_system_info(lac: int) -> bytes:
    """Pack a LAC into the two-octet common NAS system information element.

    Big-endian, per §10.5.1.12.1: "Bit 8 in octet 1 is the most significant
    bit and bit 1 in octet 2 is the least significant bit."
    """
    if not 0 <= lac <= 0xFFFF:
        raise ValueError(f"LAC must fit 16 bits, got {lac}")
    return lac.to_bytes(COMMON_SYS_INFO_OCTETS, "big")


def parse_common_gsm_map_nas_system_info(data: bytes) -> int:
    """Inverse of :func:`build_common_gsm_map_nas_system_info`: bytes -> LAC.

    §10.5.1.12.1's "The MS shall ignore any additional octets received" is
    honoured for a *longer* element -- a future release may extend it -- but
    a *shorter* one is refused rather than zero-extended, because a
    one-octet element is not a LAC with a byte missing, it is something this
    module was not built to read (CLAUDE.md rule 8).
    """
    if len(data) < COMMON_SYS_INFO_OCTETS:
        raise ValueError(
            f"CN common GSM-MAP NAS system information is "
            f"{COMMON_SYS_INFO_OCTETS} octets (TS 24.008 §10.5.1.12.1), "
            f"got {len(data)}"
        )
    return int.from_bytes(data[:COMMON_SYS_INFO_OCTETS], "big")


@dataclass(frozen=True)
class CsDomainSysInfo:
    """TS 24.008 §10.5.1.12.2's two octets, decoded."""

    t3212_decihours: int
    """"the binary representation of the timeout value for periodic updating
    in decihours [...] The value 0 is used for infinite timeout value"."""
    attach_detach_allowed: bool
    """ATT: "1  MSs shall apply IMSI attach and detach procedure"."""


def parse_cs_domain_gsm_map_nas_system_info(data: bytes) -> CsDomainSysInfo:
    """The CS domain's own NAS system information element.

    Not needed for the LAC, and read anyway: it is the cheapest available
    corroboration that the octet strings in a live SIB1 are being read at
    the right clause, because its two fields have narrow plausible ranges
    and this module cannot manufacture them.
    """
    if len(data) < CS_DOMAIN_SYS_INFO_OCTETS:
        raise ValueError(
            f"CS domain NAS system information is {CS_DOMAIN_SYS_INFO_OCTETS} "
            f"octets (TS 24.008 §10.5.1.12.2), got {len(data)}"
        )
    return CsDomainSysInfo(
        t3212_decihours=data[0],
        attach_detach_allowed=bool(data[1] & 0x01),
    )


@dataclass(frozen=True)
class PsDomainSysInfo:
    """TS 24.008 §10.5.1.12.3's two octets, decoded."""

    routing_area_code: int
    network_mode_of_operation: int
    """NMO, bit 1: 0 means "Network Mode of Operation I", 1 means II. Reported
    as the raw bit rather than as a roman numeral."""
    nmo_i_for_configured_ms: bool
    """NMO I, bit 2."""


def parse_ps_domain_gsm_map_nas_system_info(data: bytes) -> PsDomainSysInfo:
    """The PS domain's own NAS system information element. See above."""
    if len(data) < PS_DOMAIN_SYS_INFO_OCTETS:
        raise ValueError(
            f"PS domain NAS system information is {PS_DOMAIN_SYS_INFO_OCTETS} "
            f"octets (TS 24.008 §10.5.1.12.3), got {len(data)}"
        )
    return PsDomainSysInfo(
        routing_area_code=data[0],
        network_mode_of_operation=data[1] & 0x01,
        nmo_i_for_configured_ms=bool(data[1] & 0x02),
    )
