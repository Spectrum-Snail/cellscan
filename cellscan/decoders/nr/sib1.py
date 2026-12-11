# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure functions: a decoded BCCH-DL-SCH-Message -> the NR cell identity set.

M11 Stage E. docs/ARCHITECTURE.md D5: parsers are pure functions over text,
testable without hardware. Nothing here touches a subprocess or a file --
`tools/nr_sib1_asn1/` produces the JSON this reads, and
`docs/NR_DECODER.md` §6 is the narrative account of why that tool exists.

**No ASN.1 is unpacked here.** CLAUDE.md §2 forbids writing our own ASN.1
unpackers and this module does not: the input is already-decoded JSON,
emitted by `tools/nr_sib1_asn1`, whose whole body is srsRAN_4G's own
TS 38.331 `asn1::rrc_nr::bcch_dl_sch_msg_s::unpack()` -- the same code path
srsue's `rrc_nr::decode_pdu_bcch_dlsch()` takes. This module's whole job is
JSON in, three identity fields out.

The three fields, and where they come from
-----------------------------------------------------------------------
TS 38.331 §6.3.2, `SIB1 -> cellAccessRelatedInfo -> plmn-IdentityList`, whose
entries are `PLMN-IdentityInfo`:

  PLMN     `plmn-IdentityInfoList[i]["plmn-IdentityList"][j]` -- mcc/mnc digits
  TAC      `plmn-IdentityInfoList[i]["trackingAreaCode"]`     -- 24 bits, OPTIONAL
  NCI      `plmn-IdentityInfoList[i]["cellIdentity"]`         -- 36 bits, mandatory

Both list levels are real and are not a transcription slip: a cell broadcasts
a list of `PLMN-IdentityInfo`, each of which carries its *own* cellIdentity
and TAC and a nested list of the PLMNs sharing them. That is how RAN sharing
is expressed, and it is why `Sib1Identity` keeps every entry rather than only
the first.

The bit strings arrive as '0'/'1' strings, exactly as TS 38.331 defines the
types, and this module re-derives the integers from them. Being handed a
ready-made integer would hide a width mismatch; being handed the bits does
not (trap 3 below).

Four ways this parser refuses to invent a cell
-----------------------------------------------------------------------
CLAUDE.md rule 8, and each one is a real failure mode with a fixture:

1. **Not a SIB1.** `BCCH-DL-SCH-Message` also carries `systemInformation`
   (SIB2 and up), and `message` may be `messageClassExtension`.
   `parse_sib1_json()` returns None rather than reaching into a structure
   that is not there.
   Fixture: `tests/data/nr/sib1_not_sib1_message_class_extension.json`.

2. **A misaligned payload that still unpacks.** UPER has no framing, so
   decoding the same bytes from the wrong offset frequently *succeeds* and
   yields a plausible-looking cell. Dropping three bytes from srsRAN's own
   reference vector produces a SIB1 with cellIdentity `0x003200091` and MNC
   80 -- and **no MCC at all**. TS 38.331 makes `mcc` OPTIONAL only so an
   entry can inherit the MCC of the preceding one, so an entry with no MCC
   and no predecessor is malformed. That is the discriminator: a PLMN
   without a resolvable MCC is dropped with a warning, never emitted with a
   guessed or inherited-from-nowhere MCC.
   Fixture: `tests/data/nr/sib1_misaligned_offset3_decoy.json`.

3. **Wrong field widths.** `cellIdentity` must be exactly 36 bits and
   `trackingAreaCode` exactly 24 (`cellscan/model/nr_constants.py`). A
   28-bit string is an LTE cellIdentity that reached the wrong parser, not
   an NR one to be zero-extended.

4. **An absent TAC is None, not 0.** `trackingAreaCode` is OPTIONAL in
   TS 38.331 and its absence is meaningful -- it is how a PLMN entry says
   the cell is not available for that PLMN in the normal way. Rule 8: emit
   null, never a default.

What this module deliberately does not do
-----------------------------------------------------------------------
It does not split the NCI. TS 23.003 §19.6 divides it into a gNB Identifier
of 22..32 bits and a Cell Identifier, but `gNB-ID-Length` is never broadcast
(see `nr_constants.NR_GNB_ID_MIN_BITS`), so any split would be an assumption.
`cellscan/store.py::_split_cell_id()` returns (None, None) for NR for exactly
this reason.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from cellscan.model.cell_report import Plmn
from cellscan.model.nr_constants import (
    NR_CELL_IDENTITY_BITS,
    NR_CELL_IDENTITY_HEX_DIGITS,
    NR_TRACKING_AREA_CODE_BITS,
    PLMN_MCC_DIGITS,
    PLMN_MNC_DIGITS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NrPlmnIdentityInfo:
    """One `PLMN-IdentityInfo` from SIB1: the PLMNs sharing one cell identity.

    `plmns` may be shorter than the broadcast list if an entry was dropped for
    having no resolvable MCC; `warnings` says so when that happens.
    """

    plmns: tuple[Plmn, ...]
    tac: int | None
    cell_identity: int
    cell_identity_bits: str
    cell_reserved_for_operator_use: bool | None

    @property
    def cell_id_hex(self) -> str:
        """`CellReport.cell_id` rendering -- docs/PLUGIN_CONTRACT.md §3's NR row.

        Nine hex digits for 36 bits, zero-padded, matching the LTE row's
        seven-for-28 convention.
        """
        return f"0x{self.cell_identity:0{NR_CELL_IDENTITY_HEX_DIGITS}X}"


@dataclass(frozen=True)
class Sib1Identity:
    """Everything M11 Stage E asks SIB1 for, plus what it took to be sure.

    `entries` is the whole `plmn-IdentityList`; `plmn`, `tac` and `cell_id_hex`
    are the first entry's, which is the serving PLMN a UE would use, and are
    None when nothing usable was found.
    """

    entries: tuple[NrPlmnIdentityInfo, ...]
    warnings: tuple[str, ...] = field(default=())

    @property
    def plmn(self) -> Plmn | None:
        for entry in self.entries:
            if entry.plmns:
                return entry.plmns[0]
        return None

    @property
    def tac(self) -> int | None:
        return self.entries[0].tac if self.entries else None

    @property
    def cell_id_hex(self) -> str | None:
        return self.entries[0].cell_id_hex if self.entries else None


def _digits(value: Any) -> str | None:
    """A TS 38.331 MCC/MNC is an ASN.1 SEQUENCE OF INTEGER (0..9)."""
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(d, int) and 0 <= d <= 9 for d in value):
        return None
    return "".join(str(d) for d in value)


def _parse_plmn(raw: Any, warnings: list[str]) -> Plmn | None:
    if not isinstance(raw, dict):
        warnings.append("plmn-Identity is not an object")
        return None

    mcc = _digits(raw.get("mcc"))
    mnc = _digits(raw.get("mnc"))

    # Trap 2. An absent MCC is legal ASN.1 but means "same as the previous
    # entry"; with nothing to inherit from there is no MCC to report, and
    # guessing one would be exactly the fabricated default rule 8 forbids.
    if mcc is None:
        warnings.append("plmn-Identity has no mcc -- dropped rather than guessed")
        return None
    if len(mcc) != PLMN_MCC_DIGITS:
        warnings.append(f"mcc has {len(mcc)} digits, expected {PLMN_MCC_DIGITS}")
        return None
    if mnc is None or len(mnc) not in PLMN_MNC_DIGITS:
        got = "absent" if mnc is None else f"{len(mnc)} digits"
        warnings.append(f"mnc is {got}, expected one of {PLMN_MNC_DIGITS}")
        return None

    # Rule 4 of the contract: mnc stays a string, so "01" and "1" stay
    # different networks.
    return Plmn(mcc=mcc, mnc=mnc)


def _parse_bitstring(raw: Any, expected_bits: int, name: str, warnings: list[str]) -> tuple[int, str] | None:
    if not isinstance(raw, str) or not raw:
        warnings.append(f"{name} is missing or not a bit string")
        return None
    if any(c not in "01" for c in raw):
        warnings.append(f"{name} is not binary")
        return None
    if len(raw) != expected_bits:
        # Trap 3: a 28-bit string here is an LTE cellIdentity in the wrong
        # parser. Zero-extending it would silently produce a valid-looking
        # NR identity for a cell that never broadcast one.
        warnings.append(f"{name} is {len(raw)} bits, expected {expected_bits}")
        return None
    return int(raw, 2), raw


def _parse_identity_info(raw: Any, warnings: list[str]) -> NrPlmnIdentityInfo | None:
    if not isinstance(raw, dict):
        warnings.append("PLMN-IdentityInfo is not an object")
        return None

    cell_identity = _parse_bitstring(
        raw.get("cellIdentity"), NR_CELL_IDENTITY_BITS, "cellIdentity", warnings
    )
    if cell_identity is None:
        return None

    # Trap 4: absent is None, never 0.
    tac: int | None = None
    if "trackingAreaCode" in raw:
        parsed_tac = _parse_bitstring(
            raw["trackingAreaCode"], NR_TRACKING_AREA_CODE_BITS, "trackingAreaCode", warnings
        )
        if parsed_tac is not None:
            tac = parsed_tac[0]

    plmns: list[Plmn] = []
    for entry in raw.get("plmn-IdentityList") or []:
        plmn = _parse_plmn(entry, warnings)
        if plmn is not None:
            plmns.append(plmn)

    reserved_raw = raw.get("cellReservedForOperatorUse")
    reserved: bool | None
    if reserved_raw == "reserved":
        reserved = True
    elif reserved_raw == "notReserved":
        reserved = False
    else:
        reserved = None

    return NrPlmnIdentityInfo(
        plmns=tuple(plmns),
        tac=tac,
        cell_identity=cell_identity[0],
        cell_identity_bits=cell_identity[1],
        cell_reserved_for_operator_use=reserved,
    )


def parse_sib1_json(text: str) -> Sib1Identity | None:
    """`tools/nr_sib1_asn1` stdout -> Sib1Identity, or None if not a SIB1.

    Returns None -- not an empty record -- when the input is not JSON, is not
    this tool's output, or carries something other than
    `systemInformationBlockType1`. A caller that gets None learned nothing
    about a cell, which is a different statement from "a cell with no fields".
    """
    try:
        parsed = json.loads(text)
    except ValueError:
        logger.debug("SIB1 JSON did not parse")
        return None

    if not isinstance(parsed, dict):
        return None

    # Trap 1. The tool names the CHOICE branch it took, so the two non-SIB1
    # ones are distinguishable from a malformed input rather than all
    # collapsing into "no fields found".
    message = parsed.get("message")
    if message != "systemInformationBlockType1":
        if message in ("messageClassExtension", "systemInformation"):
            logger.debug("BCCH-DL-SCH-Message is %s, not SIB1", message)
        return None

    warnings: list[str] = []
    raw_list = parsed.get("plmn-IdentityInfoList")
    if not isinstance(raw_list, list):
        warnings.append("SIB1 has no plmn-IdentityInfoList")
        return Sib1Identity(entries=(), warnings=tuple(warnings))

    entries: list[NrPlmnIdentityInfo] = []
    for raw in raw_list:
        info = _parse_identity_info(raw, warnings)
        if info is not None:
            entries.append(info)

    for warning in warnings:
        logger.warning("SIB1: %s", warning)

    return Sib1Identity(entries=tuple(entries), warnings=tuple(warnings))
