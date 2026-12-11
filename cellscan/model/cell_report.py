# SPDX-License-Identifier: AGPL-3.0-or-later
"""CellReport and Plmn dataclasses — the frozen schema from docs/PLUGIN_CONTRACT.md.

This is the single record type every decoder plugin emits. Do not modify the
field set without an explicit decision and a schema_version bump.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SCHEMA_VERSION = "1.0"  # docs/PLUGIN_CONTRACT.md §1


@dataclass(frozen=True)
class Plmn:
    """Mobile network identity. mnc is a string: "01" and "1" are different networks."""

    mcc: str          # 3 digits, e.g. "302"
    mnc: str          # 2 or 3 digits, preserved as a string — leading zeros matter

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Plmn:
        return cls(mcc=data["mcc"], mnc=data["mnc"])


@dataclass(frozen=True)
class CellReport:
    """One detected cell from one capture. docs/PLUGIN_CONTRACT.md §1.

    Every optional field (typed `| None`) may be null: a plugin that cannot
    determine a value emits None, never a default and never a guess
    (docs/PLUGIN_CONTRACT.md §2 rule 1).
    """

    schema_version: str          # "1.0"
    technology: str              # "lte" | "gsm" | "wcdma" | "nr"
    timestamp_utc: str           # ISO 8601, capture start
    centre_freq_hz: float        # tuned centre frequency
    bandwidth_hz: float | None   # occupied channel bandwidth, decoded where possible
    arfcn: int | None            # EARFCN | ARFCN | UARFCN | NR-ARFCN
    band: int | None             # operating band number
    cell_id: str | None          # RAT-specific, see PLUGIN_CONTRACT.md §3
    pci: int | None              # physical-layer cell identity; range is
                                 # RAT-dependent: LTE 0-503 (TS 36.211
                                 # §6.11), NR 0-1007 (TS 38.211 §7.4.2.1),
                                 # and for WCDMA this carries the primary
                                 # scrambling code 0-511 under
                                 # extra.identifier_kind. NOT range-checked
                                 # anywhere -- see docs/NR_DECODER.md §3.4.
    plmn: Plmn | None            # null when the RAT or capture cannot yield it
    tac_lac: int | None          # TAC (LTE/NR) or LAC (GSM/WCDMA)
    rssi_dbm: float | None
    rsrp_dbm: float | None
    rsrq_db: float | None
    snr_db: float | None
    decoder: str                 # "srsran_4g@<commit>"
    source: str                  # "sigmf:<basename>", or "file:<basename>" for a recording — the capture this came from
    confidence: str              # "decoded" | "partial" | "unverified"
    extra: dict[str, Any]        # RAT-specific fields, see PLUGIN_CONTRACT.md §4

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["plmn"] = self.plmn.to_dict() if self.plmn is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CellReport:
        plmn_data = data.get("plmn")
        return cls(
            schema_version=data["schema_version"],
            technology=data["technology"],
            timestamp_utc=data["timestamp_utc"],
            centre_freq_hz=data["centre_freq_hz"],
            bandwidth_hz=data["bandwidth_hz"],
            arfcn=data["arfcn"],
            band=data["band"],
            cell_id=data["cell_id"],
            pci=data["pci"],
            plmn=Plmn.from_dict(plmn_data) if plmn_data is not None else None,
            tac_lac=data["tac_lac"],
            rssi_dbm=data["rssi_dbm"],
            rsrp_dbm=data["rsrp_dbm"],
            rsrq_db=data["rsrq_db"],
            snr_db=data["snr_db"],
            decoder=data["decoder"],
            source=data["source"],
            confidence=data["confidence"],
            extra=data["extra"],
        )
